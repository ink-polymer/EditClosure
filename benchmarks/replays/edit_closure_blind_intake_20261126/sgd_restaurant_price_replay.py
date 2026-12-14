"""Screen persistent restaurant budgets on the original SGD response tables."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_restaurant_price as policy
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_itinerary_carrier_replay as study
from .sgd_bank_phase_replay import training_address_effects
from .sgd_boolean_request_replay import compare, gain
from .sgd_missing_state_witnesses import legal_tables


BASE = study.BASE


def price_scope(row):
    return row['key'][1].startswith('Restaurants_')


def inspect(data, part, rows, fixed, runtime):
    split, _, (_, original, composed) = study.SCOPE.read_input(part)
    release, _, digest = study.AUDIT.RANK.read_split(data/split)
    frozen = study.AUDIT.read(study.AUDIT.INPUTS['reader_freeze'])
    if digest != frozen['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The original SGD release changed')
    reader = joblib.load(study.AUDIT.RESULTS/study.AUDIT.INPUTS['reader'])
    calibration = study.AUDIT.read(study.AUDIT.INPUTS['calibration'])
    scope = [d for d in release if d.service.startswith('Restaurants_') and 'price_range' in d.slots]
    services = {d.service for d in scope}
    available = {tuple(r['key']): r for r in rows if r['key'][1] in services}
    for row in rows:
        row['scores'].update(dict.fromkeys(policy.MODES, row['scores'][BASE]))
        row['unreachable'].update(dict.fromkeys(policy.MODES, row['unreachable'][BASE]))
        row['evidence'] = {m: {'claims': 0, 'conflicts': 0, 'changed_responses': 0} for m in policy.MODES}
    stream = study.AUDIT.CAL.shared.previous.frame_rows(scope, reader, calibration)
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        row = available.pop(key)
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        proposals = policy.proposals(visible, prefix.turn, prefix.posterior)
        if proposals != policy.proposals(dialogue, prefix.turn, prefix.posterior):
            raise ValueError(f'A price nomination used hidden state: {key}')
        if not any(proposals.values()):
            continue
        history = row['history']
        dims = tuple(map(len, dialogue.domains))
        grid = state_grid(dims)
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        panels = {m: [] for m in (BASE, *policy.MODES)}
        for q, states in legal_tables(visible, prefix, fixed, runtime, history):
            current = np.ravel_multi_index(states.T, dims)
            initial = np.asarray(original[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR])
            paid = history[q][0]
            panels[BASE].append(current)
            for m, edits in proposals.items():
                revised = apply(initial, current, grid, paid, protected, edits)
                changed = grid[revised] != states
                if (changed[:, paid].any() or ((grid[revised] != grid[initial]).sum(axis=1) > 2).any()
                        or not set(np.flatnonzero(changed.any(axis=0))) <= {e.slot for e in edits}):
                    raise ValueError(f'Price closure exceeded its edit or read budget: {key}/{q}')
                panels[m].append(revised)
        truth, observed = study.AUDIT.RANK.factual(dialogue, prefix)
        target = np.ravel_multi_index(truth, dims)
        scores = {m: [study.ORIG.score(output, target, obs-2) for output, obs in zip(outputs, observed, strict=True)]
                  for m, outputs in panels.items()}
        if scores[BASE] != row['scores'][BASE]:
            raise ValueError(f'Original response payoffs changed: {key}')
        chosen = row['chosen']
        row['scores'].update(scores)
        row['unreachable'].update({m: not any(target in a for a in tables) for m, tables in panels.items()})
        row['evidence'] = {
            m: {'claims': len(edits), 'conflicts': sum(truth[e.slot] != e.value for e in edits),
                'changed_responses': int(np.count_nonzero(panels[m][chosen] != panels[BASE][chosen]))}
            for m, edits in proposals.items()
        }
    if available:
        raise ValueError('Restaurant frames were omitted')


def run(data, output):
    runtime = gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    parent, ledger = study.ROOT/'freeze.json', study.ROOT/'development.jsonl.gz'
    frozen, archive = (study.AUDIT.read(f) for f in (parent, study.ROOT/'summary.json'))
    if sha(parent) != runtime[BASE]['freeze'] or archive['freeze'] != sha(parent) or archive['development'] != sha(ledger):
        raise ValueError('The frozen base decoder or paired ledger changed')
    _, fixed, cuts, *_ = study.AUDIT.load_run(data)
    train = list(study.rows(data, 'training', runtime, ()))
    original = frozen['training'][frozen['selected']]
    if len(train) != 5629 or any(abs(100.*study.booking.values(train, BASE, c).mean()-original[c+'_pct']) > study.SCOPE.EPS
                                  for c in ('clean', 'iid25')):
        raise ValueError('The original SGD training roster changed')
    inspect(data, 'training', train, fixed, runtime)
    stats = {m: gain(train, m) for m in policy.MODES}
    folds = [{m: gain([r for r in train if r['key'][1] in cut['services']], m) for m in policy.MODES}
             for cut in cuts['folds']]
    if any(next(iter(s.values()))['frames'] != cut['original_frames'] for s, cut in zip(folds, cuts['folds'], strict=True)):
        raise ValueError('A frozen fold changed')
    admitted = [m for m, s in stats.items() if s['iid25_gain_pp'] > study.SCOPE.EPS
                and not s['all_address_clean_regressions']
                and all(f[m]['iid25_gain_pp'] >= -study.SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: stats[m]['iid25_gain_pp'], default=BASE)
    print('training', selected, stats, flush=True)
    output.mkdir()
    training_trace = output/'restaurant-training.jsonl.gz'
    study.ORIG.dump(training_trace, [r for r in train if price_scope(r)])
    locked = output/'freeze.json'
    atomic_json(locked, {'stage': 'restaurant_price_training_screen', 'source': sha(__file__), 'policy': sha(policy.__file__),
                         'parent': sha(parent), 'read_budget': 1, 'selected': selected, 'admitted': admitted,
                         'training': stats, 'folds': folds, 'training_trace': sha(training_trace),
                         'address_effects': {m: training_address_effects(train, m) for m in policy.MODES}})

    dev = study.SCOPE.parent.load(ledger)
    if len(dev) != 758:
        raise ValueError('The original development roster changed')
    for row in dev:
        row['scores'][BASE] = row['scores'][frozen['selected']]
        row['unreachable'][BASE] = row['unreachable'][frozen['selected']]
    inspect(data, 'development', dev, fixed, runtime)
    seen = set(cuts['seen_services'])
    views = {'all': dev, 'restaurant': [r for r in dev if price_scope(r)],
             'unseen': [r for r in dev if r['key'][1] not in seen]}
    prior = study.AUDIT.read(study.ROOT.with_name('sgd-closed-rank')/'summary.json')
    family = max(archive['family'], prior['family'])+len(views)*len(policy.MODES)*len(study.SCOPE.SCENARIOS)*len(study.CONTROLS)
    summary = {g: {m: {**gain(rows, m), 'comparisons': compare(rows, m, family)} for m in policy.MODES}
               for g, rows in views.items()}
    trace = output/'development.jsonl.gz'
    study.ORIG.dump(trace, dev)
    atomic_json(output/'summary.json', {'stage': 'restaurant_price_archived_development', 'freeze': sha(locked),
                                        'development': sha(trace), 'family': family, 'views': summary})
    print('development', {g: {m: (s['clean_repairs'], s['clean_regressions'], s['iid25_gain_pp']) for m, s in a.items()}
                          for g, a in summary.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
