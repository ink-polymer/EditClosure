"""Evaluate new public flight-count writes and their effect on the one-read choice."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_bank_phase_routes as route
from benchmarks import edit_closure_sgd_flight_counts as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_itinerary_carrier_replay as study
from .sgd_missing_state_witnesses import legal_tables


BASE = study.BASE
MODES = (BASE, *policy.MODES)
FIXED, ROUTED = 'fixed', 'closed_route'


def stream(data, split):
    raw, _, manifest = study.AUDIT.RANK.read_split(data/split)
    if manifest != study.AUDIT.read(study.AUDIT.INPUTS['reader_freeze'])['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The frozen SGD release changed')
    reader = joblib.load(study.AUDIT.RESULTS/study.AUDIT.INPUTS['reader'])
    calibration = study.AUDIT.read(study.AUDIT.INPUTS['calibration'])
    flights = [d for d in raw if d.service.startswith('Flights_')]
    fields = sorted({name for dialogue in flights for name in dialogue.slots})
    return fields, study.AUDIT.CAL.shared.previous.frame_rows(flights, reader, calibration)


def inspect(data, part, rows, runtime, fitted):
    split, _, (_, original, composed) = study.SCOPE.read_input(part)
    flights = {tuple(r['key']): r for r in rows if r['key'][1].startswith('Flights_')}
    fields, frames = stream(data, split)
    for row in rows:
        row['scores'].update(dict.fromkeys(policy.MODES, row['scores'][BASE]))
        row['unreachable'].update(dict.fromkeys(policy.MODES, row['unreachable'][BASE]))
        row['routes'] = dict.fromkeys(MODES, row['chosen'])
        row['evidence'] = {m: {'claims': 0, 'conflicts': 0, 'changed_responses': 0} for m in policy.MODES}
    margin = runtime['quantity_receipt_route']['margin']
    for dialogue, prefix in frames:
        key = prefix.cluster, prefix.service, prefix.turn
        row = flights.pop(key)
        d = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        claims = policy.proposals(d, prefix.turn, prefix.posterior)
        if not any(claims.values()):
            continue
        if claims != policy.proposals(dialogue, prefix.turn, prefix.posterior):
            raise ValueError(f'A public flight count used hidden values at {key}')
        history = row['history']
        dims = tuple(map(len, d.domains))
        grid = state_grid(dims)
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        panels = {m: [] for m in MODES}
        for q, states in legal_tables(d, prefix, fitted, runtime, history):
            current = np.ravel_multi_index(states.T, dims)
            before = np.asarray(original[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR])
            paid = history[q][0]
            panels[BASE].append(current)
            for mode, proposed in claims.items():
                updated = policy.apply(before, current, grid, paid, protected, proposed)
                changed = grid[updated] != states
                if changed[:, paid].any() or ((grid[updated] != grid[before]).sum(axis=1) > 2).any():
                    raise ValueError(f'The flight closure exceeded its edit budget at {key}/{q}')
                if changed.any() and set(np.flatnonzero(changed.any(axis=0))) != {proposed[0].slot}:
                    raise ValueError(f'The flight closure wrote an unsupported slot at {key}/{q}')
                panels[mode].append(updated)
        if len(panels[BASE]) != len(history):
            raise ValueError(f'The flight replay omitted an address at {key}')
        _, receipts = policy.quantity.evidence(d, prefix.turn, history)[runtime['quantity_receipt_route']['selected']]
        for mode, proposed in claims.items():
            if proposed:
                choices = route.choose(panels[BASE], panels[mode], grid, history, row['chosen'], proposed[0], receipts, margin)
                row['routes'][mode] = choices['after_closure_exact']
        # The reference labels and receipts are consulted only after the reads have been fixed.
        target, factual = study.AUDIT.RANK.factual(dialogue, prefix)
        gold = np.ravel_multi_index(target, dims)
        scored = {m: [study.ORIG.score(t, gold, y-2) for t, y in zip(table, factual, strict=True)]
                  for m, table in panels.items()}
        if scored[BASE] != row['scores'][BASE]:
            raise ValueError(f'The pinned native response scores changed at {key}')
        row['scores'] = scored
        row['unreachable'] = {m: not any(gold in panel for panel in table) for m, table in panels.items()}
        row['evidence'] = {m: {'claims': len(e), 'conflicts': sum(int(target[c.slot] != c.value) for c in e),
                               'changed_responses': int(np.count_nonzero(panels[m][row['chosen']] != panels[BASE][row['chosen']]))}
                           for m, e in claims.items()}
    if flights:
        raise ValueError('A frozen flight frame disappeared')
    return fields


def values(rows, mode, method, condition):
    if method == ROUTED:
        points = np.asarray([r['scores'][mode][r['routes'][mode]] for r in rows])
        return study.ORIG.expect(points, condition)
    return study.booking.values(rows, mode, condition, None if method == FIXED else method)


def effects(rows, mode):
    result = study.summarize(rows, mode)
    route_gains = {s: values(rows, mode, ROUTED, s)-values(rows, mode, FIXED, s) for s in study.SCOPE.SCENARIOS}
    result['route'] = {'switches': sum(r['routes'][mode] != r['chosen'] for r in rows),
                       'gain_pp': {s: 100*float(v.mean()) for s, v in route_gains.items()},
                       'clean_repairs': int((route_gains['clean'] > 0).sum()),
                       'clean_regressions': int((route_gains['clean'] < 0).sum())}
    return result


def contrasts(rows, family):
    out = {}
    controls = (BASE, FIXED, *study.ORIG.PEERS)
    rule = {'metrics': ['state'], 'controls': controls}
    compared = {}
    for mode in MODES:
        effect = effects(rows, mode)
        effect['scenarios'] = {}
        for noise in study.SCOPE.SCENARIOS:
            orig = values(rows, BASE, FIXED, noise)
            fixed = values(rows, mode, FIXED, noise)
            routed = values(rows, mode, ROUTED, noise)
            peers = [values(rows, mode, m, noise) for m in study.ORIG.PEERS]
            scores = {}
            for method, candidate in ((FIXED, fixed), (ROUTED, routed)):
                points = np.column_stack([candidate, orig, fixed, *peers])
                key = points.tobytes()
                if key not in compared:
                    compared[key] = gate.comparisons(rows, points[:, :, None], rule, family)['state']
                scores[method] = compared[key]
            effect['scenarios'][noise] = scores
        out[mode] = effect
    return out


def run(data, output):
    runtime = gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    parent, ledger = (study.ROOT/name for name in ('freeze.json', 'development.jsonl.gz'))
    pinned, archived = study.AUDIT.read(parent), study.AUDIT.read(study.ROOT/'summary.json')
    if (sha(parent) != runtime[BASE]['freeze'] or sha(parent) != archived['freeze']
            or sha(ledger) != archived['development']):
        raise ValueError('The frozen booking decoder or archive changed')
    _, fitted, cut, *_ = study.AUDIT.load_run(data)
    training = list(study.rows(data, 'training', runtime, ()))
    for noise in ('clean', 'iid25'):
        expected = pinned['training'][pinned['selected']][noise+'_pct']
        np.testing.assert_allclose(100*values(training, BASE, FIXED, noise).mean(), expected, rtol=0., atol=study.SCOPE.EPS)
    if len(training) != 5629:
        raise ValueError('The training roster changed')
    available = inspect(data, 'training', training, runtime, fitted)
    train_scores = {m: effects(training, m) for m in MODES}
    folds = [{m: effects([r for r in training if r['key'][1] in f['services']], m)
              for m in MODES} for f in cut['folds']]
    eps = study.SCOPE.EPS
    admitted = [m for m in policy.MODES if train_scores[m]['iid25_gain_pp'] > eps
                and not train_scores[m]['all_address_clean_regressions']
                and all(f[m]['iid25_gain_pp'] >= -eps for f in folds)]
    selected = max(admitted, key=lambda m: train_scores[m]['iid25_gain_pp'], default=BASE)
    hops = train_scores[selected]['route']
    routing = ROUTED if (hops['gain_pp']['iid25'] > eps and not hops['clean_regressions']
                        and all(g >= -eps for f in folds for g in f[selected]['route']['gain_pp'].values())) else FIXED
    print('training', selected, routing, train_scores, flush=True)
    output.mkdir()
    train_trace = output/'flight-training.jsonl.gz'
    study.ORIG.dump(train_trace, [r for r in training if r['key'][1].startswith('Flights_')])
    freeze = output/'freeze.json'
    atomic_json(freeze, {'stage': 'flight_count_training_screen', 'source': sha(__file__), 'policy': sha(policy.__file__),
                         'routing_source': sha(route.__file__), 'parent': sha(parent), 'read_budget': 1, 'selected': selected,
                         'route': routing, 'admitted': admitted, 'train': sha(train_trace), 'available_roles': available,
                         'training': train_scores, 'folds': folds})
    development = study.SCOPE.parent.load(ledger)
    for row in development:
        row.update(scores={BASE: row['scores'][pinned['selected']]},
                   unreachable={BASE: row['unreachable'][pinned['selected']]})
    dev_roles = inspect(data, 'development', development, runtime, fitted)
    if len(development) != 758:
        raise ValueError('The old development roster changed')
    seen = set(cut['seen_services'])
    groups = {'all': development, 'flight': [r for r in development if r['key'][1].startswith('Flights_')],
              'unseen': [r for r in development if r['key'][1] not in seen]}
    family = archived['family']+2*len(groups)*len(MODES)*len(study.SCOPE.SCENARIOS)*(2+len(study.ORIG.PEERS))
    report = {group: contrasts(rows, family) for group, rows in groups.items()}
    result = output/'development.jsonl.gz'
    study.ORIG.dump(result, development)
    atomic_json(output/'summary.json', {'stage': 'flight_count_archived_development', 'freeze': sha(freeze),
                                        'development': sha(result), 'family': family, 'available_roles': dev_roles,
                                        'read_budget': 1, 'views': report})
    print('flight development', {m: {k: v for k, v in r.items() if k != 'scenarios'}
                                 for m, r in report['flight'].items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
