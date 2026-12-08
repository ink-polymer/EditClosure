"""Replay a named-venue retention rule after training the same edit policies."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_actions as actions
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize


study, reader, decision, guard, switch = actions.study, actions.reader, actions.decision, actions.guard, actions.switch


def retention_veto(before, candidate, evidence, q):
    """Detect a partial deletion of a previously named venue in the visible prefix."""
    return any(candidate) and any(old and not new and evidence.name_features(old, q)[3]
                                  for old, new in zip(before[:3], candidate[:3], strict=True))


def replay(frame, q, trust, prefix, legacy, models, activity, requests, local):
    view = decision.decision_view(frame, q, trust, prefix)
    values = (*view.read.names, frame.case.hidden[q])
    worlds = frame.case.worlds
    literals = {v for w in worlds for v in w.plan if isinstance(v, str)}
    keys = [switch.observation_key(view, v, requests, literals) for v in values]
    options = {k: actions.action_features(view, v, legacy, activity, requests, local)
               for k, v in dict(zip(keys, values, strict=True)).items()}
    features = np.concatenate([x for _, x, _ in options.values()])
    clear = np.concatenate([mask for _, _, mask in options.values()])
    scores = np.full(len(features), -np.inf)
    for mask, kind in ((clear, 'clear'), (~clear, 'rewrite')):
        if mask.any():
            scores[mask] = actions.utility(models[kind].predict_proba(features[mask]), kind)
    cuts = np.cumsum([len(x) for _, x, _ in options.values()])[:-1]
    choices = {}
    for (key, (pair, _, clear_mask)), gains in zip(options.items(), np.split(scores, cuts), strict=True):
        ordinary = switch.select_plan(pair, gains, switch.MARGIN)
        rewrite = switch.select_plan(pair, np.where(clear_mask, -np.inf, gains), switch.MARGIN)
        choices[key] = (pair.incumbent, ordinary, rewrite)
    ledger = []
    for value, key in zip(values, keys, strict=True):
        old, proposal, local_edit = choices[key]
        before = materialize(worlds[old], q, value)
        proposed = materialize(worlds[proposal], q, value)
        other = materialize(worlds[local_edit], q, value)
        indices = [old, proposal, local_edit,
                   old if retention_veto(before, proposed, prefix, q) else proposal,
                   old if retention_veto(before, other, prefix, q) else local_edit]
        ledger.append(indices)
    exact = np.asarray([[int(valid(materialize(worlds[i], q, v), frame.case.reference)) for i in row]
                        for v, row in zip(values, ledger, strict=True)])
    scores = np.column_stack(((1.-guard.NOISE)*exact[-1]+guard.NOISE*exact[:-1].mean(axis=0), exact[-1]))
    plans = [worlds[i].plan for i in ledger[-1]]
    return scores.tolist(), plans


def evaluate(raw, frozen, fitted, legacy, models, parser):
    frame, activity, requests, options, _ = study.prepare(raw, *fitted, parser)
    if [list(q) for q in frame.case.fields] != frozen['addresses']:
        raise ValueError('The protected policy changed its legal addresses')
    prefix = decision.public_evidence(raw, options)
    memo, scores, plans = {}, {}, {}
    for method, address in frozen['reads'].items():
        q = tuple(address)
        local = method in ('independent', 'same_read_independent')
        key = q, local
        if key not in memo:
            memo[key] = replay(frame, q, parser['trust'], prefix, legacy, models, activity, requests, local)
        replayed, cleaned = memo[key]
        np.testing.assert_allclose(replayed[1], frozen['scores'][method], rtol=0., atol=1e-12)
        scores[method], plans[method] = replayed[3], cleaned[3]
        if method == 'closed':
            np.testing.assert_allclose(replayed[2], frozen['scores']['rewrite_only'], rtol=0., atol=1e-12)
            scores['rewrite_only'], plans['rewrite_only'] = replayed[4], cleaned[4]
            plans['previous_closed'] = cleaned[0]
    for m in actions.ARMS:
        if m not in scores:
            scores[m] = frozen['scores'][m]
    return {**frozen, 'plans': plans, 'scores': scores, 'action_split': frozen['scores']['closed'],
            'action_split_rewrite_only': frozen['scores']['rewrite_only']}


def run(paths):
    parent = paths.prior/'freeze.json'
    lock = reader.read(parent)
    roster = paths.split/'roster.json'
    if (lock['source'] != sha(actions.__file__) or lock['split'] != sha(roster)
            or lock['parser'] != sha(reader.PARSER) or lock['read_budget'] != 1 or lock['noise'] != .25):
        raise ValueError('The original candidate, one-read budget or evaluation data changed')
    parser = joblib.load(reader.PARSER)
    examples = list(reader.corpus(paths.split, paths.cache, 'fit', reader.read(roster), parser))
    paths.output.mkdir()
    manifest = paths.output/'freeze.json'
    files = [paths.prior/f'fold-{j}.json' for j in range(1, len(lock['folds'])+1)]
    atomic_json(manifest, {'source': sha(__file__), 'action_source': sha(actions.__file__), 'parent': sha(parent),
                           'inputs': [sha(p) for p in files], 'stage': 'nested_grouped_development',
                           'split': sha(roster), 'folds': lock['folds'], 'read_budget': 1, 'noise': .25})
    records = []
    for j, (fold, path) in enumerate(zip(lock['folds'], files, strict=True), 1):
        baseline = reader.read(path)
        held, training = set(fold['held_out']), set(fold['fit'])
        reference = {tuple(r['key']): r for r in baseline['records']}
        train = [r for r in examples if r.key[0] in training]
        scored = [r for r in examples if r.key[0] in held]
        if held & training or baseline['freeze'] != sha(parent) or reference.keys() != {r.key for r in scored}:
            raise ValueError('The training or scored dialogues changed')
        models, inner = actions.fit_actions(train, parser)
        if inner != baseline['inner']:
            raise ValueError('The original supervision could not be reconstructed')
        fitted, legacy, _, _ = switch.fit_reader(train, parser)
        rows = [evaluate(raw, reference[raw.key], fitted, legacy, models, parser) for raw in scored]
        atomic_json(paths.output/f'fold-{j}.json', {'freeze': sha(manifest), 'records': rows})
        records.extend(rows)
        print('sealed retention fold', j, len(rows), flush=True)
    panels = actions.summarize(records)
    for group, screen in actions.lex.SLICES.items():
        rows = [r for r in records if screen(r['active'])]
        differences = np.column_stack([np.asarray([r['scores'][m] for r in rows])-np.asarray([r[source] for r in rows])
                                       for m, source in (('closed', 'action_split'), ('rewrite_only', 'action_split_rewrite_only'))])
        groups, totals = reader.previous.independent_units([r['key'] for r in rows], differences)
        panels[group]['guard_minus_unguarded_pp'] = reader.previous.intervals(groups, totals).tolist()
    atomic_json(paths.output/'results.json', {'freeze': sha(manifest), 'records': len(records), 'panels': panels})
    print({k: p['guard_minus_unguarded_pp'] for k, p in panels.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('split', 'cache', 'prior', 'output'):
        cli.add_argument('--'+key, type=Path, required=True)
    run(cli.parse_args())
