"""Audit and screen single-read flight routing with the locked closed decoder."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.io import atomic_json, sha
from . import sgd_screened_flight_extension as flight
from .verify_sgd_room_ownership import branches
from .verify_sgd_stage_route import payoff


BASE = flight.base
SOURCE = flight.ROOT / 'sgd-flight-extension-20261202'
MODES = 'passenger_exact', 'passenger_optional', 'passenger_and_confirmation'
FIXED = 'fixed_read'
SCENARIOS = tuple(BASE.NOISE.SCENARIOS)
IID25 = SCENARIOS.index('iid25')
EPS = 1e-12


def evidence(facts, history):
    """Separate the active count constraint from the historical return witness."""
    slot, readings, _ = facts.passenger
    if not readings:
        return {}, {}
    receipts = {(slot, stamp): value for stamp, value in readings.items()}
    if len(set(receipts.values())) != 1 or not receipts.keys() <= set(map(tuple, history)):
        raise ValueError('The active passenger receipt is ambiguous or outside the menu')
    count = next(iter(receipts.values()))
    optional = {slot: (0, count)}
    confirmed = {edit.slot: tuple(sorted({0, edit.value})) for edit in facts.edits if edit.slot != slot}
    return dict(zip(MODES, ({slot: count}, optional, {**optional, **confirmed}), strict=True)), receipts


def nominate(facts, history, grid, codes, incumbent, margin):
    terminals, receipts = evidence(facts, history)
    choices = dict.fromkeys(MODES, incumbent)
    for mode, constraints in terminals.items():
        choices[mode] = BASE.policy.stage.dominance.choose(codes, grid, history, incumbent, constraints, receipts, margin)
    return choices, terminals, receipts


def expected(points):
    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        raise ValueError('Invalid one-read payoffs')
    return np.column_stack([BASE.STUDY.ORIG.expect(values, scenario) for scenario in SCENARIOS])


def ceiling(rows):
    """Use labels only for an upper bound, separately from any deployable selection."""
    base, upper, preserved = [], [], []
    categories, ties = Counter(), set()
    for row in rows:
        incumbent = row['incumbent']
        table = expected(row['payoffs'])
        anchor = table[incumbent]
        allowed = np.flatnonzero((table >= anchor - EPS).all(axis=1))
        choice = max(map(int, allowed), key=lambda q: (table[q, IID25], q == incumbent, -q))
        base.append(anchor)
        upper.append(table.max(axis=0))
        preserved.append(table[choice])
        if table[choice, IID25] > anchor[IID25] + EPS:
            ties.add(row['key'][0])
            categories['no_channel_regression_iid25_gain_frames'] += 1
        if not anchor[0]:
            categories['clean_errors'] += 1
            categories['clean_recoverable'] += int(table[:, 0].max() == 1)
            categories['no_correct_response'] += int(not table[:, IID25].any())
    reference = np.asarray(base)
    return {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}),
            'addresses': sum(len(r['history']) for r in rows),
            'no_channel_regression_iid25_gain_dialogues': len(ties), **categories,
            'fixed_read_pct': dict(zip(SCENARIOS, 100 * reference.mean(axis=0), strict=True)),
            'per_channel_oracle_delta_pp': dict(zip(SCENARIOS, 100 * (np.asarray(upper) - reference).mean(axis=0), strict=True)),
            'one_address_oracle_delta_pp': dict(zip(SCENARIOS, 100 * (np.asarray(preserved) - reference).mean(axis=0), strict=True))}


def checks(choices, terminals, receipts, history, target, returns, incumbent):
    results = {}
    values = dict(zip(map(tuple, history), returns, strict=True))
    for mode, choice in choices.items():
        if choice == incumbent:
            continue
        compatible = all(target[i] in (v if isinstance(v, tuple) else (v,)) for i, v in terminals[mode].items())
        assumptions = {q: receipts[q] for i in (incumbent, choice) if (q := tuple(history[i])) in receipts}
        results[mode] = (compatible, all(values[q] == v for q, v in assumptions.items()))
    return results


def effects(rows, mode):
    changes, invalid, switched = [], 0, 0
    for row in rows:
        incumbent, choice = row['incumbent'], row['choices'][mode]
        values = expected(row['payoffs'])
        changes.append(values[choice] - values[incumbent])
        switched += choice != incumbent
        invalid += mode in row['checks'] and not all(row['checks'][mode])
    delta = np.asarray(changes)
    return {'frames': len(rows), 'switched': switched, 'unsupported_switches': invalid,
            'clean_repairs': int((delta[:, 0] > EPS).sum()), 'clean_regressions': int((delta[:, 0] < -EPS).sum()),
            'channel_regression_frames': int((delta < -EPS).any(axis=1).sum()),
            'delta_pp': dict(zip(SCENARIOS, 100 * delta.mean(axis=0), strict=True))}


def training(data, configuration):
    runtime, selected, answer, defer, baseline = configuration
    _, fixed, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
    split, _, (_, anchors, composed) = BASE.STUDY.SCOPE.read_input('training')
    trace = SOURCE / 'training.jsonl.gz'
    freeze = flight.READ(SOURCE / 'freeze.json')
    if freeze['training']['trace'] != sha(trace):
        raise ValueError('The selected training payoff ledger changed')
    source = {tuple(row['key']): row for row in BASE.carrier.load(trace)}
    if len(source) != freeze['training']['frames']:
        raise ValueError('The pinned training roster changed')
    rows = []
    for dialogue, prefix in BASE.REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        archived = source.pop(key)
        history = archived['history']
        if history != [[i, a[0]] for i, a in prefix.anchors]:
            raise ValueError('The training read menu changed')
        incumbent, points = archived['choices'][baseline], archived['scores'][baseline]
        choices, proof = dict.fromkeys(MODES, incumbent), {}
        if key[1].startswith('Flights_'):
            visible = BASE.STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
            strict, answered, extended = flight.facts(dialogue, visible, prefix.turn, history, selected, answer, defer)
            facts = {flight.DIRECT: strict, flight.ANSWER: answered, flight.EXTENDED: extended}[baseline]
            if evidence(facts, history)[0]:
                public = replace(prefix, fields=(), reference=())
                q, panels = BASE.REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
                dims = tuple(map(len, dialogue.domains))
                grid = BASE.state_grid(dims)
                raw = [np.ravel_multi_index(panel.T, dims) for panel in panels]
                before = [np.asarray(anchors[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
                protected = (BASE.STUDY.ORIG.previous.cue(composed[key], 'carrier')
                             | BASE.STUDY.ORIG.previous.cue(composed[key], 'preference'))
                chosen, closed = BASE.policy.compose(visible, prefix.turn, history, grid, raw, before,
                                                      protected, q, selected, facts)
                choices, terminals, receipts = nominate(facts, history, grid, closed, chosen, selected.margin)
                target, returns = BASE.STUDY.AUDIT.RANK.factual(dialogue, prefix)
                gold = np.ravel_multi_index(target, dims)
                if chosen != incumbent or [BASE.STUDY.ORIG.score(t, gold, y-2) for t, y in zip(closed, returns, strict=True)] != points:
                    raise ValueError('The prior flight decoder did not reproduce')
                proof = checks(choices, terminals, receipts, history, target, returns, incumbent)
        rows.append({'key': key, 'history': history, 'payoffs': points, 'incumbent': incumbent,
                     'choices': choices, 'checks': proof})
    if source:
        raise ValueError('The screening did not reproduce all training frames')
    by_fold = []
    for cut in cuts['folds']:
        view = [r for r in rows if r['key'][1] in cut['services']]
        if len(view) != cut['original_frames']:
            raise ValueError('The original four training folds changed')
        by_fold.append({m: effects(view, m) for m in MODES})
    overall = {m: effects(rows, m) for m in MODES}
    admitted = [m for m, e in overall.items() if e['clean_repairs'] and not (
        e['clean_regressions'] or e['unsupported_switches'] or e['channel_regression_frames'])
        and e['delta_pp']['iid25'] > EPS and all(f[m]['delta_pp']['iid25'] >= -EPS for f in by_fold)]
    selected_route = max(admitted, key=lambda m: (overall[m]['delta_pp']['iid25'], -MODES.index(m)), default=None)
    frontier = {label: ceiling([r for r in rows if label == 'all' or r['key'][1].startswith(label)])
                for label in ('all', 'Flights', 'Flights_1', 'Flights_2')}
    return rows, {'overall': overall, 'folds': by_fold, 'selected_route': selected_route,
                  'admitted': admitted, 'frontier': frontier}


def load_configuration():
    freeze = flight.READ(SOURCE / 'freeze.json')
    runtime, selection = flight.original.locked_candidate(flight.STRICT_PATH / 'freeze.json')
    answer, defer, proof = flight.select_extension()
    if (freeze['source'] != sha(flight.__file__) or freeze['proof'] != proof
            or freeze['base'] != sha(flight.STRICT_PATH / 'freeze.json') or freeze['read_budget'] != 1):
        raise ValueError('The flight decoder training lock does not validate')
    return runtime, selection, answer, defer, freeze['selected']


def development(data, configuration):
    runtime, selected, answer, defer, baseline = configuration
    roster, dialogues, assets = BASE.carrier.native.menu(data)
    parent = flight.READ(BASE.carrier.PARENT / 'development.json')
    previous = flight.READ(SOURCE / 'development.json')
    native_path, update_path = BASE.carrier.PARENT / 'predictions.jsonl.gz', SOURCE / 'updated-predictions.jsonl.gz'
    if (parent['assets'] != assets or parent['predictions'] != sha(native_path)
            or previous['updated_predictions'] != sha(update_path) or previous['freeze'] != sha(SOURCE / 'freeze.json')
            or previous['paired'] != sha(SOURCE / 'paired.jsonl.gz')):
        raise ValueError('The original development release or report changed')
    natives = {tuple(r['key']): r['arms'] for r in BASE.carrier.load(native_path)}
    strict = {tuple(r['key']): r['arms'] for r in BASE.carrier.load(flight.STRICT_PATH / 'predictions.jsonl.gz')}
    updates = {tuple(r['key']): r['modes'] for r in BASE.carrier.load(update_path)}
    flights = [d for d in dialogues if d.service.startswith('Flights_')]
    keys = {(d.cluster, d.service) for d in flights}
    menu = {k: v['addresses'] for k, v in roster.items() if k[:2] in keys}
    pending = {k: {'history': v} for k, v in menu.items()}
    models = BASE.NATIVE.load_models(data)
    rows = []
    for f, _, _, prefix, _, _, d, _ in BASE.NATIVE.SCREEN.model_records(flights, pending, models.reader, models.calibration):
        key = f.key
        visible = BASE.NATIVE.witness.shared.previous.masked(d, prefix.turn)
        public = replace(prefix, fields=(), reference=())
        history = menu[key]
        facts = dict(zip((flight.DIRECT, *flight.MODES),
                         flight.facts(d, visible, prefix.turn, history, selected, answer, defer), strict=True))[baseline]
        arms, tables = BASE.native_frame(d, visible, public, history, models, runtime, natives[key], selected, facts)
        expected_arms = updates.get(key, {}).get(baseline, strict[key])
        if any(expected_arms[m] != arm for m, arm in arms.items()):
            raise ValueError('The original flight receipt did not reproduce')
        incumbent = history.index(arms[BASE.CANDIDATE]['reads'][0])
        dims = tuple(map(len, d.domains))
        grid = BASE.state_grid(dims)
        # Rebuild the same code vector for every possible observed return.
        states = [branches(arm, address, dims) for arm, address in zip(tables, history, strict=True)]
        codes = [np.ravel_multi_index(np.asarray([panel[i] for i in range(2, len(panel)+2)]).T, dims) for panel in states]
        choices, terminals, receipts = nominate(facts, history, grid, codes, incumbent, selected.margin)
        target = d.turns[prefix.turn].reference
        returns = [d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in history]
        native_points = [payoff(s, v, target) for s, v in zip(states, returns, strict=True)]
        payoffs = [(hit, correct/size, shift) for hit, correct, shift, size in native_points]
        rows.append({'key': key, 'history': history, 'incumbent': incumbent, 'choices': choices, 'payoffs': payoffs,
                     'checks': checks(choices, terminals, receipts, history, target, returns, incumbent)})
    if pending or {r['key'] for r in rows} != menu.keys():
        raise ValueError('The development replay missed a legal flight frame')
    return rows, previous


def report(rows, previous, route, baseline):
    by_key = {r['key']: r for r in rows}
    comparisons, controls_by_channel = {}, {}
    with_pairs = list(BASE.carrier.load(SOURCE / 'paired.jsonl.gz'))
    if tuple(row['channel'] for row in with_pairs) != SCENARIOS:
        raise ValueError('The prior release did not score all six channels')
    family = previous['family'] + 2*sum(len(row['methods']) for row in with_pairs)
    columns = {r['key']: expected(r['payoffs']) for r in rows}
    for i, record in enumerate(with_pairs):
        ch = record['channel']
        controls = (FIXED, *record['methods'][1:])
        variants = defaultdict(list)
        for frame in record['values']:
            key = tuple(frame['key'])
            original = frame['points'][baseline]
            previous_value = original[0]
            current = previous_value
            if key in by_key:
                row = by_key[key]
                table = columns[key]
                if abs(table[row['incumbent'], i] - previous_value) > EPS:
                    raise ValueError('The prior flight payoff did not reproduce')
                if route is not None:
                    current = table[row['choices'][route], i]
                variants['Flights'].append((key, [current, *original]))
            variants['all'].append((key, [current, *original]))
        comparisons[ch] = {group: BASE.carrier.native.contrast(*zip(*items), controls, family)
                           for group, items in variants.items()} if route else {}
        controls_by_channel[ch] = list(controls)
    return {'family_if_scored': family, 'controls_by_channel': controls_by_channel, 'selected_route': route,
            'flight_frontier': ceiling(rows), 'flight_effects': {route: effects(rows, route)} if route else {},
            'comparisons': comparisons}


def run(data, output, training_only):
    configuration = load_configuration()
    output.mkdir()
    rows, summary = training(data, configuration)
    trace = output / 'training.jsonl.gz'
    flight.DUMP(trace, rows)
    freeze = output / 'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'read_budget': 1, 'decoder': sha(SOURCE / 'freeze.json'),
                         'training': sha(trace), **summary})
    route = summary['selected_route']
    print('Training routing:', route, summary['overall'], flush=True)
    if not training_only:
        rows, previous = development(data, configuration)
        trace = output / 'development.jsonl.gz'
        flight.DUMP(trace, rows)
        result = report(rows, previous, route, configuration[-1])
        atomic_json(output / 'development.json', {'stage': 'archived_development', 'freeze': sha(freeze),
                                                  'trace': sha(trace), **result})
        print('Old flight headroom:', result['flight_frontier'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--training-only', action='store_true')
    args = parser.parse_args()
    run(args.data, args.output, args.training_only)
