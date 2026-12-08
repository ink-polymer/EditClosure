"""Test recorded price commitments against frozen concrete writes and read addresses."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np
import joblib

from benchmarks import edit_closure_sgd_public_receipt_route as route
from experiments.io import atomic_json, sha
from . import sgd_restaurant_price_replay as previous


study, gate, policy = previous.study, previous.gate, previous.policy
BASE = previous.BASE
MODES = ('core_override', 'extended_override', 'extended_override_route')


def panels_for_price(domains, claims, grid, history, before, current, protected, incumbent, margin):
    core = claims['logged_core']
    extended = claims['logged_with_affordability']
    panels = {BASE: current}
    for mode, evidence in zip(MODES[:2], (core, extended), strict=True):
        edits = tuple(replace(e, prior=tuple(range(len(domains[e.slot])))) for e in evidence)
        panels[mode] = [previous.apply(a, b, grid, slot, protected, edits)
                        for a, b, (slot, _) in zip(before, current, history, strict=True)]
    panels[MODES[-1]] = panels[MODES[-2]]
    address = incumbent
    if extended:
        edit, = extended
        if (history[incumbent][0] == edit.slot and protected.get(edit.slot, edit.value) == edit.value
                and edit.value >= 2):
            # A more recent price request may coexist with an older read address.
            receipts = {tuple(q): edit.value for q in history if q[0] == edit.slot and q[1] > edit.stamp}
            address = route.choose(panels[MODES[-1]], grid, history, incumbent, {edit.slot: edit.value}, receipts,
                                   margin)['uniform_and_rotation']
    return panels, address


def replay(data, part, rows, fixed, runtime, margin):
    split, _, (_, originals, composed) = study.SCOPE.read_input(part)
    release, _, digest = study.AUDIT.RANK.read_split(data/split)
    frozen = study.AUDIT.read(study.AUDIT.INPUTS['reader_freeze'])
    if digest != frozen['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The original SGD release changed')
    reader = joblib.load(study.AUDIT.RESULTS/study.AUDIT.INPUTS['reader'])
    calibration = study.AUDIT.read(study.AUDIT.INPUTS['calibration'])
    roster = {tuple(r['key']): r for r in rows if previous.price_scope(r)}
    services = {r[1] for r in roster}
    for row in rows:
        row['scores'].update(dict.fromkeys(MODES, row['scores'][BASE]))
        row['price_address'] = row['chosen']
    stream = study.AUDIT.CAL.shared.previous.frame_rows([d for d in release if d.service in services], reader, calibration)
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        row = roster.pop(key)
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        claims = policy.proposals(visible, prefix.turn, prefix.posterior)
        if not claims['logged_with_affordability']:
            continue
        if claims != policy.proposals(dialogue, prefix.turn, prefix.posterior):
            raise ValueError(f'A price nomination used hidden state: {key}')
        evidence, = claims['logged_with_affordability']
        history = row['history']
        dims = tuple(map(len, dialogue.domains))
        grid = previous.state_grid(dims)
        tables = list(previous.legal_tables(visible, prefix, fixed, runtime, history))
        current = [np.ravel_multi_index(a.T, dims) for _, a in tables]
        original = [np.asarray(originals[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR]) for q, _ in tables]
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        panels, address = panels_for_price(dialogue.domains, claims, grid, history, original, current,
                                           protected, row['chosen'], margin)
        for mode in MODES:
            for q, (before, base, out) in enumerate(zip(original, current, panels[mode], strict=True)):
                difference = grid[out] != grid[base]
                if (difference[:, history[q][0]].any() or ((grid[out] != grid[before]).sum(axis=1) > 2).any()
                        or not set(np.flatnonzero(difference.any(axis=0))) <= {evidence.slot}):
                    raise ValueError(f'A price override violated closure: {key}/{q}')
        truth, observed = study.AUDIT.RANK.factual(dialogue, prefix)
        target = np.ravel_multi_index(truth, dims)
        scores = {m: [study.ORIG.score(t, target, y-2) for t, y in zip(a, observed, strict=True)] for m, a in panels.items()}
        if scores[BASE] != row['scores'][BASE]:
            raise ValueError(f'The original price response changed: {key}')
        row['scores'].update(scores)
        row['price_address'] = address
    if roster:
        raise ValueError('Original restaurant frames were omitted')


def values(rows, mode, scenario):
    if mode != MODES[-1]:
        return study.booking.values(rows, mode, scenario)
    return study.ORIG.expect(np.asarray([r['scores'][mode][r['price_address']] for r in rows]), scenario)


def metrics(rows, mode):
    clean = values(rows, mode, 'clean')-values(rows, BASE, 'clean')
    noisy = values(rows, mode, 'iid25')-values(rows, BASE, 'iid25')
    gains = [np.asarray(r['scores'][mode])[:, 0]-np.asarray(r['scores'][BASE])[:, 0] for r in rows]
    return {'frames': len(rows), 'clean_repairs': int((clean > 0.).sum()), 'clean_regressions': int((clean < 0.).sum()),
            'clean_delta_pp': 100.*float(clean.mean()), 'iid25_delta_pp': 100.*float(noisy.mean()),
            'all_address_clean_regressions': sum(int((a < 0).sum()) for a in gains),
            'address_selective_frames': sum(int(np.ptp(a) > 0.) for a in gains),
            'different_read_addresses': sum(r['price_address'] != r['chosen'] for r in rows) if mode == MODES[-1] else 0,
            'positive_dialogues': len({r['key'][0] for r, a in zip(rows, clean, strict=True) if a > 0.}),
            'negative_dialogues': len({r['key'][0] for r, a in zip(rows, clean, strict=True) if a < 0.})}


def comparisons(rows, mode, family):
    controls = {'metrics': ['state'], 'controls': study.CONTROLS}
    return {noise: gate.comparisons(rows, np.column_stack([
        values(rows, mode, noise), values(rows, BASE, noise),
        *(study.booking.values(rows, mode, noise, peer) for peer in study.ORIG.PEERS),
    ])[:, :, None], controls, family)['state'] for noise in study.SCOPE.SCENARIOS}


def run(data, output):
    runtime = gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    parent, ledger = study.ROOT/'freeze.json', study.ROOT/'development.jsonl.gz'
    previous_price = study.ROOT.with_name('sgd-restaurant-price')
    frozen, baseline, earlier = (study.AUDIT.read(f) for f in (parent, study.ROOT/'summary.json', previous_price/'summary.json'))
    if sha(parent) != runtime[BASE]['freeze'] or baseline['freeze'] != sha(parent) or baseline['development'] != sha(ledger):
        raise ValueError('The frozen base changed')
    margin = runtime['booking_receipt_route']['margin']
    _, fixed, cuts, *_ = study.AUDIT.load_run(data)
    train = list(study.rows(data, 'training', runtime, ()))
    original = frozen['training'][frozen['selected']]
    if len(train) != 5629 or any(abs(100.*study.booking.values(train, BASE, c).mean()-original[c+'_pct']) > study.SCOPE.EPS
                                  for c in ('clean', 'iid25')):
        raise ValueError('The original SGD training roster changed')
    replay(data, 'training', train, fixed, runtime, margin)
    stats = {m: metrics(train, m) for m in MODES}
    folds = [{m: metrics([r for r in train if r['key'][1] in f['services']], m) for m in MODES} for f in cuts['folds']]
    admitted = [m for m, s in stats.items() if s['iid25_delta_pp'] > study.SCOPE.EPS and not s['clean_regressions']
                and not s['all_address_clean_regressions'] and all(f[m]['iid25_delta_pp'] >= -study.SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: stats[m]['iid25_delta_pp'], default=BASE)
    print('training', selected, stats, flush=True)
    output.mkdir()
    trace = output/'restaurant-training.jsonl.gz'
    study.ORIG.dump(trace, [r for r in train if previous.price_scope(r)])
    lock = output/'freeze.json'
    atomic_json(lock, {'stage': 'restaurant_price_override_training', 'source': sha(__file__),
                       'policy': sha(policy.__file__), 'route': sha(route.__file__),
                       'parent': sha(parent), 'read_budget': 1, 'margin': margin, 'selected': selected,
                       'admitted': admitted, 'training': stats, 'folds': folds, 'training_trace': sha(trace)})
    dev = study.SCOPE.parent.load(ledger)
    for r in dev:
        r['scores'][BASE] = r['scores'][frozen['selected']]
    replay(data, 'development', dev, fixed, runtime, margin)
    seen = set(cuts['seen_services'])
    groups = {'all': dev, 'restaurant': [r for r in dev if previous.price_scope(r)],
              'unseen': [r for r in dev if r['key'][1] not in seen]}
    family = earlier['family']+len(groups)*len(MODES)*len(study.SCOPE.SCENARIOS)*len(study.CONTROLS)
    result = {g: {m: {**metrics(rows, m), 'comparisons': comparisons(rows, m, family)} for m in MODES}
              for g, rows in groups.items()}
    trace = output/'development.jsonl.gz'
    study.ORIG.dump(trace, dev)
    atomic_json(output/'summary.json', {'stage': 'restaurant_price_override_development', 'freeze': sha(lock),
                                        'trace': sha(trace), 'family': family, 'views': result})
    print('development', {g: {m: (s['clean_delta_pp'], s['iid25_delta_pp'], s['different_read_addresses']) for m, s in a.items()}
                          for g, a in result.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
