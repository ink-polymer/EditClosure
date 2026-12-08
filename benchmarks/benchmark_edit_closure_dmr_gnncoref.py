"""Fit and compare GNNCoref at the frozen DMR one-read, one-decoder interface."""

from argparse import ArgumentParser
from math import isfinite
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import joblib
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiments.io import atomic_json, sha
from . import audit_edit_closure_dmr_read_signal as original
from . import audit_edit_closure_dmr_matching as exact
from . import edit_closure_dmr_gnncoref as gnn


BENCH = original.bench
POLICY = BENCH.policy
METHODS = ('candidate', 'gnncoref')
AUTHOR_REVISION = 'f3d4247b175b89dfec304f189f9397bbe28626a4'
FAMILY = original.FAMILY+2*len(BENCH.CHANNELS)*len(BENCH.METRICS)
TRAIN = {'seed': 737, 'epochs': 20, 'batch_size': 10, 'adam_lr': .001, 'torch_threads': 2}


def setup(args):
    panels = {name: original.panel(args, name == 'test') for name in ('dev', 'test')}
    lock = {'stage': 'locked_dmr_same_read_matching_gnncoref', 'runner': sha(__file__),
            'graph_ranker': sha(gnn.__file__), 'same_decoder': sha(exact.__file__),
            'original_panels': {name: p[-1] for name, p in panels.items()},
            'heads': sha(args.heads), 'fit': sha(args.fit), 'train': sha(args.train),
            'author_revision': AUTHOR_REVISION, 'training': TRAIN,
            'gnn': {'hidden': gnn.HIDDEN, 'layers': gnn.LAYERS, 'dropout': gnn.DROPOUT,
                    'max_lag': gnn.MAX_LAG, 'lexical_history': False, 'gold_historical_reference_edges': False},
            'read_budget': 1, 'replacement_rate': POLICY.NOISE, 'source_margin': POLICY.SOURCE_MARGIN,
            'state_margin': POLICY.STATE_GAIN, 'read_support': POLICY.ROUTE_SUPPORT,
            'channels': list(BENCH.CHANNELS), 'metrics': list(BENCH.METRICS),
            'draws': BENCH.DRAWS, 'family': FAMILY, 'train_selection': 'fixed final epoch, official training only',
            'device': 'CPU', 'torch': str(torch.__version__)}
    return panels, lock


def fit(args, panel, lock):
    paths, train, source, _, _, _ = panel
    embeddings = BENCH.task.features(paths.cache, train, source, args.weights)
    items = [(case, sources) for case, _, sources in BENCH.task.examples(train)]
    receipt = BENCH.read(args.fit)
    if (len(items) != receipt['training_frames']
            or sum(len(gold) for _, gold in items) != receipt['training_links']):
        raise ValueError('GNNCoref did not receive the original training supervision')
    vocab = gnn.vocabulary(case for case, _ in items)
    # Collect the vocabulary for the shared graph on training only.
    graphs = [gnn.graph(case, embeddings, vocab) for case, _ in items]
    width = graphs[0].text.shape[1]
    labels = []
    for (case, gold), graph in zip(items, graphs, strict=True):
        target = torch.zeros((len(case.queries), graph.candidates))
        target[torch.arange(len(gold)), list(gold)] = 1.
        labels.append(target.reshape(-1))
    torch.set_num_threads(TRAIN['torch_threads'])
    torch.manual_seed(TRAIN['seed'])
    rng = np.random.default_rng(TRAIN['seed'])
    model = gnn.GNNCoref(vocab, width)
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN['adam_lr'])
    traces, start = [], perf_counter()
    for epoch in range(TRAIN['epochs']):
        order = rng.permutation(len(graphs))
        total_loss, examples = 0., 0
        for i in range(0, len(order), TRAIN['batch_size']):
            ids = order[i:i+TRAIN['batch_size']]
            actual = torch.cat([labels[j] for j in ids])
            scores = model(gnn.batch([graphs[j] for j in ids]))
            loss = F.binary_cross_entropy_with_logits(scores, actual)
            if not isfinite(loss.item()):
                raise ValueError('Nonfinite training loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(actual)
            examples += len(actual)
        trace = {'epoch': epoch+1, 'binary_cross_entropy': total_loss/examples, 'pairs': examples,
                 'elapsed_seconds': perf_counter()-start}
        traces.append(trace)
        print(f"Epoch {epoch+1:02d}/{TRAIN['epochs']}: BCE={trace['binary_cross_entropy']:.5f} at {trace['elapsed_seconds']:.1f} s",
              flush=True)
    target = args.output/'gnncoref.pt'
    with target.open('xb') as stream:
        torch.save({'parameters': model.state_dict(), 'vocabulary': vocab, 'width': width}, stream)
    atomic_json(args.output/'fit.json', {'lock': sha(lock), 'head': sha(target), 'frames': len(items),
                                       'links': receipt['training_links'], 'parameters': sum(p.numel() for p in model.parameters()),
                                       'traces': traces}, replace=False)


def panel_rows(panel, args, model, vocab, heads):
    paths, train, source, heldout, archived, _ = panel
    embeddings = BENCH.task.features(paths.cache, train, source, args.weights)
    rows, traces = [], []
    archived_rows = {tuple(row['key']): row for row in archived}
    examples = list(BENCH.task.examples(heldout))
    logits = []
    with torch.inference_mode():
        for i in range(0, len(examples), 16):
            graphs = [gnn.graph(c, embeddings, vocab) for c, _, _ in examples[i:i+16]]
            sizes = [g.candidates*g.queries for g in graphs]
            logits.extend(matrix.numpy().reshape(g.queries,g.candidates).astype(float)
                          for matrix,g in zip(model(gnn.batch(graphs)).split(sizes), graphs, strict=True))
    for (case, values, gold), log_odds in zip(examples, logits, strict=True):
        ref = archived_rows.pop((case.dialogue, case.turn))
        baseline = POLICY.Context(case, embeddings, heads)
        paid = baseline.select()['terminal']
        q = case.fields[paid]
        if ref['reads']['terminal'] != [q.turn, q.node] or not np.isfinite(log_odds).all():
            raise ValueError('The frozen paid address changed or GNN logits are invalid')

        def prior(public_case, _features, _head, use_rules):
            if public_case is not case:
                raise ValueError('GNN logits are scoped to a single public frame')
            logits_with_rules = log_odds+POLICY.rules(case) if use_rules else log_odds
            p = np.exp(logits_with_rules-logits_with_rules.max(axis=1, keepdims=True))
            return p/p.sum(axis=1, keepdims=True)

        with patch.object(POLICY, 'source_prior', prior):
            alternate = POLICY.Context(case, embeddings, heads)
        if (baseline.groups != alternate.groups or baseline.values != alternate.values
                or not np.array_equal(baseline.conditional, alternate.conditional)):
            raise ValueError('The candidate graph or shared value model changed')
        truth = values[paid]
        alphabet = [baseline.values[i][1] for i in baseline.support[q.kind]]
        factual, uniform = {}, {name: np.zeros(len(BENCH.METRICS)) for name in METHODS}
        branches = []
        for response in dict.fromkeys((truth, *alphabet)):
            plans = [POLICY.decode(ctx, paid, response, selector_only=True)['candidate'] for ctx in (baseline, alternate)]
            for name, plan in zip(METHODS, plans, strict=True):
                used = BENCH.plan_hits(case, values, gold, plan)
                if used[-1] != 1.:
                    raise ValueError('Matched decoding yielded an infeasible plan')
                if response == truth:
                    factual[name] = used
                if response in alphabet:
                    uniform[name] += used/len(alphabet)
            branches.append([response, *plans])
        hits = {k: [factual[k].tolist(), ((1-POLICY.NOISE)*factual[k]+POLICY.NOISE*uniform[k]).tolist()]
                for k in METHODS}
        np.testing.assert_allclose(hits['candidate'], ref['scores']['candidate'], atol=1e-12, rtol=0.)
        rows.append({**ref, 'scores': hits})
        traces.append({'key': ref['key'], 'paid': ref['reads']['terminal'], 'factual': truth,
                       'alphabet': alphabet, 'branches': branches})
        if len(rows)%200 == 0:
            print(f'Checked {len(rows)}/{len(archived)} locked frames', flush=True)
    if archived_rows or [p['key'] for p in rows] != [p['key'] for p in archived]:
        raise ValueError('The original holdout set or ordering changed')
    return rows, traces


def score(args, panels, lock):
    trained = BENCH.read(args.output/'fit.json')
    head = args.output/'gnncoref.pt'
    if trained['lock'] != sha(lock) or trained['head'] != sha(head):
        raise ValueError('Expected the training-only GNNCoref checkpoint')
    checkpoint = torch.load(head, map_location='cpu', weights_only=True)
    vocab = checkpoint['vocabulary']
    model = gnn.GNNCoref(vocab, checkpoint['width']).eval()
    model.load_state_dict(checkpoint['parameters'])
    heads = joblib.load(args.heads)
    data, traces, scores = {}, {}, {}
    with (threadpool_limits(1), patch.object(POLICY, 'closed_decode', exact.matching),
          patch.object(BENCH, 'METHODS', METHODS), patch.object(BENCH, 'FAMILY', FAMILY),
          patch.object(BENCH, 'CONTRASTS', {'gnncoref': {'candidate': 1, 'gnncoref': -1}})):
        for name, panel in panels.items():
            data[name], traces[name] = panel_rows(panel, args, model, vocab, heads)
            scores[name] = BENCH.paired(data[name])
            print(f"Scored {name}: {len(data[name])} frames, {sum(len(r['branches']) for r in traces[name])} paired responses",
                  flush=True)
    pairs = args.output/'paired-scores.json'
    branches = args.output/'response-plans.json'
    atomic_json(pairs, {'lock': sha(lock), 'arms': list(METHODS), 'panels': data}, replace=False)
    atomic_json(branches, {'lock': sha(lock), 'arms': list(METHODS), 'panels': traces}, replace=False)
    atomic_json(args.output/'scores.json', {'lock': sha(lock), 'pairs': sha(pairs), 'branches': sha(branches),
                                           'family': FAMILY, 'draws': BENCH.DRAWS, 'panels': scores}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('fit', 'score'))
    for name in ('train', 'dev', 'test', 'heads', 'fit', 'dev-cache', 'test-cache', 'weights', 'archive', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    panels, protocol = setup(args)
    lock = args.output/'lock.json'
    if args.phase == 'fit':
        args.output.mkdir(parents=True, exist_ok=True)
        atomic_json(lock, protocol, replace=False)
        fit(args, panels['dev'], lock)
    else:
        if BENCH.read(lock) != protocol:
            raise ValueError('The one-read protocol or implementation changed after freezing')
        score(args, panels, lock)
