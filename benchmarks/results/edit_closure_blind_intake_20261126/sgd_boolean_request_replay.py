"""Screen public Boolean request closure against the pinned SGD decoder."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_boolean_requests as policy
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_itinerary_carrier_replay as study
from .sgd_missing_state_witnesses import legal_tables


BASE = study.BASE


def read_native(data, split):
    release, _, digest = study.AUDIT.RANK.read_split(data/split)
    frozen = study.AUDIT.read(study.AUDIT.INPUTS['reader_freeze'])
    if digest != frozen['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The SGD release changed')
    reader = joblib.load(study.AUDIT.RESULTS/study.AUDIT.INPUTS['reader'])
    calibration = study.AUDIT.read(study.AUDIT.INPUTS['calibration'])
    scoped = [d for d in release if policy.boolean.concepts(d)]
    return study.AUDIT.CAL.shared.previous.frame_rows(scoped, reader, calibration)


def inspect(data, part, rows, fixed, runtime, modes):
    split, _, (_, before, composed) = study.SCOPE.read_input(part)
    available = {tuple(r['key']): r for r in rows}
    touched, slots = {m: set() for m in modes}, {m: Counter() for m in modes}
    for row in rows:
        row['scores'].update(dict.fromkeys(modes, row['scores'][BASE]))
        row['unreachable'].update(dict.fromkeys(modes, row['unreachable'][BASE]))
        row['evidence'] = {m: {'claims': 0, 'conflicts': 0, 'changed_responses': 0} for m in modes}
    for dialogue, prefix in read_native(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = available.pop(key)
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        proposals = policy.proposals(visible, prefix.turn, prefix.posterior)
        proposals = {m: proposals[m] for m in modes}
        if not any(proposals.values()):
            continue
        known = policy.proposals(dialogue, prefix.turn, prefix.posterior)
        if any(known[m] != p for m, p in proposals.items()):
            raise ValueError(f'A Boolean request used a hidden request value: {key}')
        history = row['history']
        dims = tuple(map(len, dialogue.domains))
        grid = state_grid(dims)
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        all_states = {m: [] for m in (BASE, *modes)}
        for q, states in legal_tables(visible, prefix, fixed, runtime, history):
            current = np.ravel_multi_index(states.T, dims)
            initial = np.asarray(before[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR])
            paid = history[q][0]
            all_states[BASE].append(current)
            for m, edits in proposals.items():
                revised = apply(initial, current, grid, paid, protected, edits)
                delta = grid[revised] != states
                if (delta[:, paid].any() or ((grid[revised] != grid[initial]).sum(axis=1) > 2).any()
                        or not set(np.flatnonzero(delta.any(axis=0))) <= {e.slot for e in edits}):
                    raise ValueError(f'A Boolean correction changed an unsupported slot: {key}/{q}')
                all_states[m].append(revised)
                if delta.any():
                    touched[m].add(key)
                    slots[m].update(dialogue.slots[i] for i in np.flatnonzero(delta.any(axis=0)))
        target, observed = study.AUDIT.RANK.factual(dialogue, prefix)
        gold = np.ravel_multi_index(target, dims)
        scores = {m: [study.ORIG.score(t, gold, v-2) for t, v in zip(states, observed, strict=True)]
                  for m, states in all_states.items()}
        if scores[BASE] != row['scores'][BASE]:
            raise ValueError(f'Frozen response scores differ at {key}')
        chosen = row['chosen']
        row['scores'].update(scores)
        row['unreachable'].update({m: not any(gold in a for a in v) for m, v in all_states.items()})
        row['evidence'] = {
            m: {'claims': len(edits), 'conflicts': sum(target[e.slot] != e.value for e in edits),
                'changed_responses': int(np.count_nonzero(all_states[m][chosen] != all_states[BASE][chosen]))}
            for m, edits in proposals.items()
        }
    return {m: {'touched_frames': len(touched[m]), 'touched_dialogues': len({k[0] for k in touched[m]}),
                'changed_address_slots': dict(slots[m])} for m in modes}


def gain(rows, mode):
    s = study.summarize(rows, mode)
    delta = study.booking.values(rows, mode, 'clean') - study.booking.values(rows, BASE, 'clean')
    s['clean_repair_dialogues'] = len({r['key'][0] for r, d in zip(rows, delta, strict=True) if d > 0})
    return s


def compare(rows, mode, family):
    controls = [BASE, *study.ORIG.PEERS]
    rule = {'metrics': ['state'], 'controls': controls}
    results = {}
    for noise in study.SCOPE.SCENARIOS:
        points = np.column_stack([
            study.booking.values(rows, mode, noise),
            study.booking.values(rows, BASE, noise),
            *(study.booking.values(rows, mode, noise, m) for m in study.ORIG.PEERS),
        ])[:, :, None]
        results[noise] = gate.comparisons(rows, points, rule, family)['state']
    return results


def run(data, output):
    runtime = gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    old = study.ROOT/'freeze.json'
    trace = study.ROOT/'development.jsonl.gz'
    parent = study.AUDIT.read(old)
    archive = study.AUDIT.read(study.ROOT/'summary.json')
    if (sha(old) != runtime[BASE]['freeze'] or archive['freeze'] != sha(old) or archive['development'] != sha(trace)):
        raise ValueError('The pinned booking decoder changed')
    _, fixed, split, *_ = study.AUDIT.load_run(data)
    train = list(study.rows(data, 'training', runtime, ()))
    if len(train) != 5629 or any(abs(100*study.booking.values(train, BASE, noise).mean()
                                    -parent['training'][parent['selected']][noise+'_pct']) > study.SCOPE.EPS
                                 for noise in ('clean', 'iid25')):
        raise ValueError('The original SGD training roster or scores changed')
    access = inspect(data, 'training', train, fixed, runtime, policy.MODES)
    stats = {m: gain(train, m) for m in policy.MODES}
    folds = [{m: gain([r for r in train if r['key'][1] in f['services']], m) for m in policy.MODES} for f in split['folds']]
    admitted = [m for m, s in stats.items() if s['iid25_gain_pp'] > study.SCOPE.EPS
                and not s['all_address_clean_regressions']
                and all(f[m]['iid25_gain_pp'] >= -study.SCOPE.EPS for f in folds)]
    selection = max(admitted, key=lambda m: stats[m]['iid25_gain_pp'], default=BASE)
    print('training', selection, stats, access, flush=True)
    output.mkdir()
    lock = output/'freeze.json'
    atomic_json(lock, {'stage': 'scoped_boolean_training_screen', 'source': sha(__file__), 'policy': sha(policy.__file__),
                       'parent': sha(old), 'read_budget': 1, 'selected': selection, 'admitted': admitted,
                       'training': stats, 'address_replay': access, 'folds': folds})
    dev = study.SCOPE.parent.load(trace)
    for row in dev:
        row['scores'][BASE] = row['scores'][parent['selected']]
        row['unreachable'][BASE] = row['unreachable'][parent['selected']]
    address_audit = inspect(data, 'development', dev, fixed, runtime, policy.MODES)
    selected = (BASE, *policy.MODES)
    seen = set(split['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen],
             'unseen': [r for r in dev if r['key'][1] not in seen]}
    family = archive['family'] + len(selected)*len(views)*len(study.SCOPE.SCENARIOS)*len(study.CONTROLS)
    reports = {g: {m: {**gain(rows, m), 'comparisons': compare(rows, m, family)} for m in selected}
               for g, rows in views.items()}
    ledger = output/'development.jsonl.gz'
    study.ORIG.dump(ledger, dev)
    for g, rows in reports.items():
        print(g, {m: {k: v for k, v in a.items() if k != 'comparisons'} for m, a in rows.items()}, flush=True)
    atomic_json(output/'summary.json', {'stage': 'boolean_request_archived_development', 'freeze': sha(lock),
                                       'development': sha(ledger), 'family': family, 'views': reports,
                                       'address_replay': address_audit})


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    args = p.parse_args()
    run(args.data, args.output)
