"""Train-screen typed counterexamples and replay them on the old development roster."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_sgd_argument_ownership as policy
from benchmarks import edit_closure_sgd_restaurant_property as combined
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_itinerary_carrier_replay as study
from .sgd_missing_state_witnesses import legal_tables


ROOT = artifact_path(__file__).parent
BASE = study.BASE
ARMS = (BASE, *policy.MODES)


def stream(data, split):
    release, _, digest = study.AUDIT.RANK.read_split(data/split)
    audit = study.AUDIT
    reader_stamp = audit.read(audit.INPUTS['reader_freeze'])
    if digest != reader_stamp['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The original SGD training or development data changed')
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibration = audit.read(audit.INPUTS['calibration'])
    return audit.CAL.shared.previous.frame_rows(release, reader, calibration)


def experiment(data, part, rows, runtime, fixed):
    split, _, (_, original, composed) = study.SCOPE.read_input(part)
    by_key = study.ORIG.indexed(rows)
    for row in rows:
        row['scores'].update(dict.fromkeys(policy.MODES, row['scores'][BASE]))
        row['unreachable'].update(dict.fromkeys(policy.MODES, row['unreachable'][BASE]))
        row['evidence'] = {m: dict.fromkeys(('claims', 'conflicts', 'changed_responses'), 0) for m in policy.MODES}
    for dialogue, prefix in stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = by_key.pop(key)
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        evidence = policy.proposals(visible, prefix.turn)
        if not any(evidence.values()):
            continue
        if evidence != policy.proposals(dialogue, prefix.turn):
            raise ValueError(f'Argument evidence used hidden history or labels at {key}')
        dims = tuple(map(len, visible.domains))
        grid = state_grid(dims)
        history = row['history']
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        panels = {m: [] for m in ARMS}
        for q, states in legal_tables(visible, prefix, fixed, runtime, history):
            paid = history[q][0]
            current = np.ravel_multi_index(states.T, dims)
            before = np.asarray(original[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR])
            panels[BASE].append(current)
            for mode, edits in evidence.items():
                updated = apply(before, current, grid, paid, protected, edits)
                changed = grid[updated] != states
                touched = set(np.flatnonzero(changed.any(axis=0)))
                if (changed[:, paid].any() or ((grid[updated] != grid[before]).sum(axis=1) > 2).any()
                        or not touched <= {e.slot for e in edits}):
                    raise ValueError(f'Argument ownership changed the closed-edit budget at {key}/{q}')
                panels[mode].append(updated)
        target, actual = study.AUDIT.RANK.factual(dialogue, prefix)
        gold = np.ravel_multi_index(target, dims)
        results = {m: [study.ORIG.score(t, gold, f-2) for t, f in zip(states, actual, strict=True)]
                   for m, states in panels.items()}
        if results[BASE] != row['scores'][BASE]:
            raise ValueError(f'The frozen response tables changed at {key}')
        row['scores'] = results
        row['unreachable'] = {m: not any(gold in t for t in states) for m, states in panels.items()}
        address = row['chosen']
        row['evidence'] = {m: {'claims': len(es), 'conflicts': sum(target[e.slot] != e.value for e in es),
                               'changed_responses': int(np.count_nonzero(panels[m][address] != panels[BASE][address]))}
                           for m, es in evidence.items()}
    if by_key:
        raise ValueError('The raw replay omitted frozen SGD frames')


def comparisons(rows, family):
    result = {m: {} for m in ARMS}
    rule = {'metrics': ['state'], 'controls': study.CONTROLS}
    values = study.booking.values
    cache = {}
    for scenario in study.SCOPE.SCENARIOS:
        base = values(rows, BASE, scenario)
        for mode in ARMS:
            scores = np.column_stack((values(rows, mode, scenario), base,
                                      *(values(rows, mode, scenario, p) for p in study.ORIG.PEERS)))[:, :, None]
            signature = scores.tobytes()
            if signature not in cache:
                cache[signature] = study.gate.comparisons(rows, scores, rule, family)['state']
            result[mode][scenario] = cache[signature]
    return result


def latest_composition(groups, family):
    """Apply the verified response changes to the later, disjoint development policy."""
    latest = ROOT/'sgd-restaurant-property'
    receipt = study.AUDIT.read(latest/'summary.json')
    trace = latest/'development.jsonl.gz'
    if sha(trace) != receipt['development_trace']:
        raise ValueError('The restaurant and property development scores changed')
    expected = study.ORIG.indexed(study.SCOPE.parent.load(trace))
    controls = (combined.MODE, *study.ORIG.PEERS)
    rules = {'metrics': ['state'], 'controls': controls}
    original_modes = ('candidate', *study.ORIG.PEERS)
    patched = {}
    for r in groups['all']:
        key = tuple(r['key'])
        old = expected.pop(key)
        initial = old['expectations']
        adjusted = dict(initial)
        if r['evidence']['both']['claims']:
            if (key[1].startswith(('Homes_', 'Restaurants_')) or old['address'] != r['chosen']
                    or old['history'] != r['history']):
                raise ValueError(f'The two development repairs do not have disjoint scopes at {key}')
            for name in original_modes:
                address = r['chosen'] if name == 'candidate' else r['peers'].get(name, r['chosen'])
                if initial[name] != r['scores'][BASE][address]:
                    raise ValueError(f'The later decoder does not reproduce the original response score at {key}/{name}')
                adjusted[name] = r['scores']['both'][address]
        patched[key] = adjusted['candidate'], initial['candidate'], *(adjusted[m] for m in study.ORIG.PEERS)
    if expected:
        raise ValueError('The later development archive has extra rows')
    family = max(family, receipt['family']) + len(groups)*len(study.SCOPE.SCENARIOS)*len(controls)
    views = {}
    for group, rows in groups.items():
        points = np.asarray([patched[tuple(r['key'])] for r in rows])
        views[group] = {noise: study.gate.comparisons(rows, study.ORIG.expect(points, noise)[:, :, None], rules, family)['state']
                        for noise in study.SCOPE.SCENARIOS}
    return {'parent': sha(trace), 'family': family, 'groups': views}


def run(data, output):
    lock, dev_trace = (study.ROOT/name for name in ('freeze.json', 'development.jsonl.gz'))
    baseline, dev_receipt = map(study.AUDIT.read, (lock, study.ROOT/'summary.json'))
    runtime = study.gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    if runtime[BASE]['freeze'] != sha(lock) or dev_receipt['freeze'] != sha(lock) or dev_receipt['development'] != sha(dev_trace):
        raise ValueError('The published booking decoder or development results changed')
    _, fixed, cuts, *_ = study.AUDIT.load_run(data)
    train = list(study.rows(data, 'training', runtime, ()))
    if len(train) != 5629:
        raise ValueError('The original supervised training roster changed')
    for noise in ('clean', 'iid25'):
        expected = baseline['training'][baseline['selected']][noise+'_pct']
        np.testing.assert_allclose(100*study.booking.values(train, BASE, noise).mean(), expected, rtol=0., atol=study.SCOPE.EPS)
    experiment(data, 'training', train, runtime, fixed)
    effects = {m: study.summarize(train, m) for m in ARMS}
    folds = []
    for cut in cuts['folds']:
        batch = [r for r in train if r['key'][1] in cut['services']]
        if len(batch) != cut['original_frames']:
            raise ValueError('The original service fold changed')
        folds.append({'services': cut['services'], 'effects': {m: study.summarize(batch, m) for m in ARMS}})
    eps = study.SCOPE.EPS
    admitted = [m for m in policy.MODES if effects[m]['iid25_gain_pp'] > eps and not effects[m]['all_address_clean_regressions']
                and all(f['effects'][m]['iid25_gain_pp'] >= -eps for f in folds)]
    selected = max(admitted, key=lambda m: effects[m]['iid25_gain_pp'], default=BASE)
    output.mkdir()
    freeze, training = output/'freeze.json', output/'training.jsonl.gz'
    study.ORIG.dump(training, train)
    atomic_json(freeze, {'stage': 'argument_ownership_training_only', 'source': sha(__file__), 'policy': sha(policy.__file__),
                         'parent': sha(lock), 'read_budget': 1, 'selected': selected, 'admitted': admitted,
                         'training': sha(training), 'effects': effects, 'folds': folds})
    print('training', selected, effects, flush=True)

    development = study.SCOPE.parent.load(dev_trace)
    for r in development:
        r.update(scores={BASE: r['scores'][baseline['selected']]}, unreachable={BASE: r['unreachable'][baseline['selected']]})
    if len(development) != 758:
        raise ValueError('The old development roster changed')
    experiment(data, 'development', development, runtime, fixed)
    seen = set(cuts['seen_services'])
    groups = {'all': development, 'unseen': [r for r in development if r['key'][1] not in seen]}
    previous = study.AUDIT.read(ROOT/'sgd-cabin-commitment'/'summary.json')['family']
    family = max(previous, dev_receipt['family']) + len(groups)*len(ARMS)*len(study.SCOPE.SCENARIOS)*len(study.CONTROLS)
    report = {name: {'effects': {m: study.summarize(rows, m) for m in ARMS}, 'comparisons': comparisons(rows, family)}
              for name, rows in groups.items()}
    trace = output/'development.jsonl.gz'
    study.ORIG.dump(trace, development)
    atomic_json(output/'summary.json', {'stage': 'argument_ownership_old_development', 'freeze': sha(freeze),
                                        'parent': sha(dev_trace), 'trace': sha(trace), 'family': family, 'views': report,
                                        'latest_composition_diagnostic': latest_composition(groups, family)})
    print('development', {name: r['effects'] for name, r in report.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
