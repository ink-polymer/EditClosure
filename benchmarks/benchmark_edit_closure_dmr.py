"""Lock, replay and score clean/IID-25 one-read native DMR references."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix

from experiments.io import atomic_json, sha
from . import edit_closure_dmr_native as task
from . import edit_closure_dmr_policy as policy
from . import edit_closure_fresh_dialogue_gate as gate


CHANNELS = ('truthful', 'iid25')
SLICES = ('all', 'same_literal_and_type', 'later_same_type_other_value')
METRICS = ('joint_copy_state', 'source_type', 'exact_address', 'feasible')
METHODS = (*policy.DECODERS, *policy.SELECTORS[1:])
CONTRASTS = {**{m: {'candidate': 1, m: -1} for m in METHODS[1:]},
             'rules_at_independent': {'rules_on_independent': 1, 'rules_off_independent': -1},
             'rules_at_closed': {'candidate': 1, 'rules_off_closed': -1},
             'closure_without_rules': {'rules_off_closed': 1, 'rules_off_independent': -1},
             'closure_with_rules': {'candidate': 1, 'rules_on_independent': -1},
             'interaction': {'candidate': 1, 'rules_on_independent': -1,
                             'rules_off_closed': -1, 'rules_off_independent': 1}}
FAMILY = 372 + len(CONTRASTS)*len(CHANNELS)*len(SLICES)*len(METRICS)
DRAWS = 500_000


def read(path):
    return json.loads(path.read_bytes())


def sequence(turns):
    words = tuple(task.words(t['content']) for t in turns)
    trail = [task.transcript({'turns': turns})]
    for i in range(6, len(words)+1):
        if sum(len(w.split()) for w in words[:i]) >= 25:
            trail.append(sha256(('public transcript prefix\n'+'\n'.join(words[:i])).encode()).hexdigest())
    return trail


def eligible(training, development, earlier):
    prior_ids, prior_prefixes = set(), set()
    for dialogue in (*training, *earlier):
        prior_ids.add(dialogue['conversationId'])
        prior_prefixes.update(sequence(dialogue['turns']))
    retained, exclusions = [], Counter()
    used = set()
    for dialogue in development:
        prefixes = set(sequence(dialogue['turns']))
        if dialogue['conversationId'] in prior_ids:
            exclusions['prior_dialogue_id'] += 1
        elif prior_prefixes.intersection(prefixes):
            exclusions['prior_normalized_transcript_or_prefix'] += 1
        elif used.intersection(prefixes):
            exclusions['duplicate_within_dev'] += 1
        else:
            used.update(prefixes)
            retained.append(dialogue)
    return retained, dict(exclusions)


def roster_record(examples):
    return [{'key': [case.dialogue, case.turn], 'addresses': [[a.turn, a.node] for a in case.fields],
             'reference_placeholders': len(case.queries)} for case, _, _ in examples]


def train_heads(args):
    if args.heads.exists() or args.fit.exists():
        raise ValueError('Use new paths for the trained heads and training receipt')
    train, dev = task.load(args.train), task.load(args.dev)
    model = policy.fit(train, task.features(args.cache, train, dev, args.weights))
    joblib.dump(model, args.heads)
    atomic_json(args.fit, {'training_frames': model.training_frames, 'training_links': model.training_links,
                'train': sha(args.train), 'model': sha(args.heads), 'weights': task.snapshot.FILES,
                'implementation': sha(policy.__file__), 'adapter': sha(task.__file__),
                'mention_boost': model.mention_boost}, replace=False)


def lock(args):
    train, dev, test = (task.load(getattr(args, n)) for n in ('train', 'dev', 'test'))
    fit_receipt = read(args.fit)
    implementation = {'policy': sha(policy.__file__), 'adapter': sha(task.__file__), 'evaluation': sha(__file__)}
    head = sha(args.heads)
    if (fit_receipt['train'] != sha(args.train) or fit_receipt['model'] != head
            or fit_receipt['implementation'] != implementation['policy']
            or fit_receipt['adapter'] != implementation['adapter'] or fit_receipt['weights'] != task.snapshot.FILES):
        raise ValueError('Frozen native DMR training assets changed')
    retained, exclusions = eligible(train, dev, test)
    roster = roster_record(task.examples(retained))
    if len({r['key'][0] for r in roster}) < 2:
        raise ValueError('The untouched dialogue panel has fewer than two scorable clusters')
    report = {'stage': 'dmr_native_one_read_locked', 'implementation': implementation, 'head': head,
              'fit_receipt': sha(args.fit), 'embedding_cache': sha(args.cache),
              'inputs': {n: sha(getattr(args, n)) for n in ('train', 'dev', 'test')},
              'device': 'single local CPU host', 'read_budget': 1, 'replacement_rate': policy.NOISE,
              'source_margin': policy.SOURCE_MARGIN, 'state_probability_margin': policy.STATE_GAIN,
              'read_source_support': policy.ROUTE_SUPPORT, 'family': FAMILY, 'draws': DRAWS,
              'channels': CHANNELS, 'contrasts': CONTRASTS, 'methods': METHODS, 'slices': SLICES,
              'heldout_split': 'official dev; never used for model or policy selection',
              'train_dialogues': len(train), 'previously_audited_test_dialogues': len(test),
              'dev_dialogues': len(dev), 'eligible_dialogues': len(retained), 'exclusions': exclusions,
              'roster': roster}
    return report, train, dev, retained


def plan_hits(case, values, gold, plan):
    scores = [True, 0, 0]
    groups = defaultdict(list)
    for i, query in enumerate(case.queries):
        groups[query.group].append(i)
    for indices in groups.values():
        true = [(gold[i], case.fields[gold[i]].kind, values[gold[i]]) for i in indices]
        predicted = [plan[i] for i in indices]
        scores[0] &= Counter((k, v) for _, k, v in true) == Counter((k, v) for _, k, v in predicted)
        for j in (1, 0):
            expected, actual = (Counter(row[j] for row in v) for v in (true, predicted))
            scores[2-j] += (expected & actual).total()
    constraint = tuple(q.group if q.size > 1 else -1 for q in case.queries)
    return np.asarray((*scores, policy.valid(plan, constraint)), dtype=float)


def rescore(case, values, gold, ctx, q, all_decoders):
    alphabet = [ctx.values[i][1] for i in ctx.support[case.fields[q].kind]]
    clean = values[q]
    names = policy.DECODERS if all_decoders else ('candidate',)
    factual, uniform = {}, {m: np.zeros(len(METRICS)) for m in names}
    for response in dict.fromkeys((clean, *alphabet)):
        plans = policy.decode(ctx, q, response, selector_only=not all_decoders)
        for method, plan in plans.items():
            hits = plan_hits(case, values, gold, plan)
            if response == clean:
                factual[method] = hits
            if response in alphabet:
                uniform[method] += hits/len(alphabet)
    return {m: [factual[m].tolist(), ((1.-policy.NOISE)*factual[m]+policy.NOISE*uniform[m]).tolist()]
            for m in names}


def experiment(case, values, gold, embeddings, model):
    ctx = policy.Context(case, embeddings, model)
    addresses = ctx.select()
    paid = addresses['terminal']
    scores = rescore(case, values, gold, ctx, paid, all_decoders=True)
    tried = {paid: scores['candidate']}
    for selector in policy.SELECTORS[1:]:
        q = addresses[selector]
        if q not in tried:
            tried[q] = rescore(case, values, gold, ctx, q, all_decoders=False)['candidate']
        scores[selector] = tried[q]
    buckets = ['all']
    if any(a != g and f.kind == case.fields[g].kind and values[a] == values[g]
           for g in gold for a, f in enumerate(case.fields)):
        buckets.append('same_literal_and_type')
    if any(f.turn > case.fields[g].turn and f.kind == case.fields[g].kind and values[a] != values[g]
           for g in gold for a, f in enumerate(case.fields)):
        buckets.append('later_same_type_other_value')
    return {'key': [case.dialogue, case.turn], 'links': len(gold), 'slices': buckets,
            'reads': {m: [case.fields[q].turn, case.fields[q].node] for m, q in addresses.items()},
            'scores': scores}


def predict(args):
    check, train, dev, heldout = lock(args)
    expected = read(args.output/'lock.json')
    if json.loads(json.dumps(check)) != expected:
        raise ValueError('The pre-scoring freeze changed')
    embeddings = task.features(args.cache, train, dev, args.weights)
    model = joblib.load(args.heads)
    rows = []
    for case, values, expected in task.examples(heldout):
        rows.append(experiment(case, values, expected, embeddings, model))
        if len(rows) % 50 == 0:
            print(f'Replayed {len(rows)} of {len(check["roster"])} frozen frames', flush=True)
    atomic_json(args.output/'prediction-scores.json', {'lock': sha(args.output/'lock.json'), 'rows': rows}, replace=False)


def paired(rows):
    indices = {m: i for i, m in enumerate(METHODS)}
    scores = np.array([[r['scores'][m] for m in METHODS] for r in rows])
    diff = np.stack([sum(weight*scores[:, indices[m]] for m, weight in contrast.items())
                     for contrast in CONTRASTS.values()], axis=1)
    diff[np.abs(diff) < 1e-12] = 0.
    clusters = defaultdict(lambda: np.zeros((len(CONTRASTS), len(CHANNELS), len(METRICS))))
    sizes = defaultdict(lambda: np.zeros(2))
    for row, values in zip(rows, diff, strict=True):
        key = row['key'][0]
        clusters[key] += values
        sizes[key] += (1, row['links'])
    values = np.asarray(list(clusters.values()))
    values[np.abs(values) < 1e-12] = 0.
    counts = np.asarray(list(sizes.values()))
    denom = counts.sum(axis=0)[[0, 1, 1, 0]]
    if len(values) < 2:
        return {'frames': len(scores), 'links': int(denom[1]), 'dialogues': len(values), 'intervals': None}
    rng = np.random.default_rng(19532)
    units = np.column_stack((counts, values.reshape(len(values), -1)))
    draws = []
    for _ in range(DRAWS//2000):
        n = len(units)
        indices = rng.integers(n, size=2000*n)
        design = csr_matrix((np.ones(len(indices)), indices, np.arange(0, (2000+1)*n, n)), shape=(2000, n))
        totals = design @ units
        draws.append(100*totals[:, 2:].reshape(-1, len(CONTRASTS), len(CHANNELS), len(METRICS))
                     / totals[:, None, None, [0, 1, 1, 0]])
    interval = np.quantile(np.concatenate(draws), (.025/FAMILY, 1.-.025/FAMILY), axis=0)
    points = 100.*values.sum(axis=0)/denom
    band = np.concatenate((points[None], interval)).transpose(1, 2, 3, 0)
    band[np.abs(band) < 1e-10] = 0.
    # The existing tail guards apply in pairs with a common frame/link denominator.
    compact = [{'key': [r['key'][0]], 'endpoints': r['links']} for r in rows]
    for k, _ in enumerate(CHANNELS):
        for a, b in ((0, 1), (3, 2)):
            pair = band[:, k, [a, b]].copy()
            per_row, per_unit = diff[:, :, k, [a, b]], values[:, :, k, [a, b]]
            labels = counts[:, 1].astype(int)
            pair = gate.bootstrap_tail.guard_zero(compact, per_row, pair, FAMILY)
            pair = gate.guard_mixed_tail(per_unit, labels, pair, FAMILY)
            pair = gate.integer_tail.guard_integer_tail(per_unit, labels, pair, FAMILY)
            band[:, k, [a, b]] = pair
    return {'frames': len(scores), 'dialogues': len(values), 'links': int(denom[1]),
            'scores_pct': {m: dict(zip(CHANNELS, (100.*scores[:, i].sum(axis=0)/denom).tolist(), strict=True))
                           for i, m in enumerate(METHODS)},
            'intervals': {m: {c: dict(zip(METRICS, band[i, j].tolist(), strict=True)) for j, c in enumerate(CHANNELS)}
                          for i, m in enumerate(CONTRASTS)},
            'different_addresses': {m: sum(r['reads']['terminal'] != r['reads'][m] for r in rows)
                                    for m in policy.SELECTORS[1:]}}


def score(args):
    frozen = read(args.output/'lock.json')
    packet = read(args.output/'prediction-scores.json')
    if (packet['lock'] != sha(args.output/'lock.json') or frozen['family'] != FAMILY
            or frozen['implementation']['evaluation'] != sha(__file__)):
        raise ValueError('Scoring is restricted to the frozen predictions and contrast family')
    rows = packet['rows']
    if len(rows) != len(frozen['roster']):
        raise ValueError('One-read results omitted frozen test cases')
    for outcome, expected in zip(rows, frozen['roster'], strict=True):
        if (outcome['key'] != expected['key'] or outcome['links'] != expected['reference_placeholders']
                or outcome['scores'].keys() != set(METHODS) or outcome['reads'].keys() != set(policy.SELECTORS)
                or any(q not in expected['addresses'] or q[0] >= outcome['key'][1] for q in outcome['reads'].values())):
            raise ValueError('Invalid historical address, exposed state, or comparison arm')
    report = {}
    for group in SLICES:
        report[group] = paired([r for r in rows if group in r['slices']])
        print(f'Scored {group}', flush=True)
    atomic_json(args.output/'scores.json', {'lock': packet['lock'], 'prediction_scores': sha(args.output/'prediction-scores.json'),
                'metrics': METRICS, 'channels': CHANNELS, 'family': FAMILY, 'draws': DRAWS, 'subgroups': report}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('fit-model', 'lock', 'predict', 'score'))
    for name in ('train', 'dev', 'test', 'fit', 'heads', 'cache', 'weights', 'output'):
        cli.add_argument('--'+name, type=Path, required=name == 'output')
    args = cli.parse_args()
    if args.stage == 'fit-model':
        train_heads(args)
    elif args.stage == 'lock':
        args.output.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output/'lock.json', lock(args)[0], replace=False)
    elif args.stage == 'predict':
        predict(args)
    else:
        score(args)
