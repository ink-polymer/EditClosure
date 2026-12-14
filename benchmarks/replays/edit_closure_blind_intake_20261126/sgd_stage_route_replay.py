"""Replay stage-aware one-read routing while keeping every response table fixed."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_stage_route as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_passenger_readout_replay as parent


ROOT, STUDY, GATE, NOISE = parent.ROOT, parent.STUDY, parent.GATE, parent.NOISE
NATIVE, UPDATES, previous = parent.NATIVE, parent.UPDATES, parent.previous
REPLAY, oracle = parent.REPLAY, parent.hotel.frontier
PARENT = ROOT / 'sgd-passenger-readout-20261201'
BASE, CANDIDATE, MODES = parent.BASE, parent.CANDIDATE, policy.MODES
REFERENCE = 'fixed_read'
CONTROLS = REFERENCE, *UPDATES.PEERS


def family(service):
    return service.rsplit('_', 1)[0]


def choices_and_proof(dialogue, visible, turn, menu, incumbent, tables, grid, runtime):
    facts, receipts = policy.evidence(visible, turn, menu)
    if (facts, receipts) != policy.evidence(dialogue, turn, menu):
        raise ValueError('A stage-aware route used a hidden API value or a future turn')
    routes = policy.routes(tables, grid, menu, incumbent, runtime['booking_receipt_route']['margin'], facts, receipts)
    return routes, facts, receipts


def check_labels(dialogue, turn, menu, actual, target, facts, receipts):
    read = dict(zip(map(tuple, menu), actual, strict=True))
    return {m: {'terminal': bool(facts.get(m)) and all(target[i] == v for i, v in facts[m].items()),
                'receipts': [[list(q), v, read[q] == v] for q, v in sorted(receipts.get(m, {}).items())]}
            for m in MODES}


def training_frame(dialogue, visible, prefix, fixed, runtime, old):
    history, incumbent = old['history'], old['choices'][BASE]
    public = replace(prefix, fields=(), reference=())
    chosen, raw = REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
    if chosen != incumbent:
        raise ValueError('The training read selector changed')
    dims = tuple(map(len, visible.domains))
    grid = state_grid(dims)
    tables = [np.ravel_multi_index(tab.T, dims) for tab in raw]
    choices, facts, receipts = choices_and_proof(dialogue, visible, prefix.turn, history, incumbent, tables, grid, runtime)
    target, values = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    truth = np.ravel_multi_index(target, dims)
    scores = [STUDY.ORIG.score(tab, truth, v-2) for tab, v in zip(tables, values, strict=True)]
    if scores != old['scores'][BASE]:
        raise ValueError('A frozen closed response table changed')
    checks = check_labels(dialogue, prefix.turn, history, values, target, facts, receipts)
    return choices, checks


def training(data, fixed, runtime, cuts, output, baseline):
    trace = PARENT / 'training.jsonl.gz'
    if baseline['trace'] != sha(trace):
        raise ValueError('The prior training roster changed')
    source = {tuple(row['key']): row for row in previous.load(trace)}
    split, _, _ = STUDY.SCOPE.read_input('training')
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old = source.pop(key)
        history, incumbent = old['history'], old['choices'][BASE]
        if history != [[i, a[0]] for i, a in prefix.anchors]:
            raise ValueError('The pinned training address menu changed')
        alternatives, checks = dict.fromkeys(MODES, incumbent), {}
        if family(dialogue.service) in policy.FAMILIES:
            visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
            facts, _ = policy.evidence(visible, prefix.turn, history)
            if any(facts.values()):
                alternatives, checks = training_frame(dialogue, visible, prefix, fixed, runtime, old)
        choices = {BASE: incumbent, **alternatives}
        scores = old['scores']['witnessed_read']
        rows.append({'key': key, 'history': history, 'choices': choices, 'scores': dict.fromkeys(choices, scores),
                     'peers': old['peers'], 'endpoints': 0, 'evidence_checks': checks})
    if source:
        raise ValueError('The original train roster was not fully assessed')

    def summary(group):
        return {m: REPLAY.parent.effects(group, m) for m in MODES}

    overall, folds = summary(rows), []
    for fold in cuts['folds']:
        view = [r for r in rows if r['key'][1] in fold['services']]
        if len(view) != fold['original_frames']:
            raise ValueError('The original training service fold changed')
        folds.append(summary(view))
    passing = [m for m, s in overall.items() if s['clean_repairs'] and not s['clean_regressions']
               and s['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    selected = max(passing, key=lambda m: (overall[m]['delta_pp']['iid25'], -MODES.index(m)), default=None)
    out = output / 'training.jsonl.gz'
    STUDY.ORIG.dump(out, rows)
    atomic_json(output / 'freeze.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'training_parent': sha(trace), 'trace': sha(out), 'summary': overall, 'folds': folds,
        'admitted': passing, 'selected': selected, 'margin': runtime['booking_receipt_route']['margin']})
    return selected


def parent_arms(row):
    return {**row['original'], **row['updates'].get('witnessed_read', {})}


def development(data, runtime, baseline):
    roster, dialogues, assets = previous.native.menu(data)
    native = GATE.intake.read(previous.PARENT / 'development.json')
    if native['assets'] != assets or native['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime:
        raise ValueError('The underlying raw release or frozen decoder changed')
    trace = PARENT / 'predictions.jsonl.gz'
    frozen = {tuple(row['key']): parent_arms(row) for row in previous.load(trace)}
    if baseline['predictions'] != sha(trace) or frozen.keys() != roster.keys():
        raise ValueError('The predecessor or its frame roster changed')
    touched, eligible = [], set()
    for dialogue in dialogues:
        if family(dialogue.service) not in policy.FAMILIES:
            continue
        visible = NATIVE.witness.shared.previous.masked(dialogue, len(dialogue.turns)-1)
        entries = set()
        for turn in range(len(dialogue.turns)):
            key = dialogue.cluster, dialogue.service, turn
            if key in roster and any(policy.evidence(visible, turn, roster[key]['addresses'])[0].values()):
                entries.add(key)
        if entries:
            touched.append(dialogue)
            eligible.update(entries)
    models = NATIVE.load_models(data)
    wanted = {(d.cluster, d.service) for d in touched}
    pending = {k: {'history': r['addresses']} for k, r in roster.items() if k[:2] in wanted}
    routed = {}
    for frame, _, _, prefix, _, _, dialogue, _ in NATIVE.SCREEN.model_records(touched, pending, models.reader, models.calibration):
        key = frame.key
        if key not in eligible:
            continue
        history, arms = roster[key]['addresses'], frozen[key]
        incumbent = history.index(arms[CANDIDATE]['reads'][0])
        visible, variants = oracle.all_addresses(dialogue, prefix, history, runtime, models)
        raw = [v[oracle.FROZEN] for v in variants]
        for m in (CANDIDATE, *UPDATES.PEERS):
            if raw[history.index(arms[m]['reads'][0])] != arms[m]:
                raise ValueError('A previously selected response table changed')
        dims = tuple(map(len, visible.domains))
        grid = state_grid(dims)
        tables = [parent.hotel.expand(arm, history, q, dims) for q, arm in enumerate(raw)]
        choices, facts, witnesses = choices_and_proof(dialogue, visible, prefix.turn, history, incumbent, tables, grid, runtime)
        target = dialogue.turns[prefix.turn].reference
        true = [dialogue.domains[i].index(dialogue.turns[t].earlier_call[dialogue.slots[i]]) for i, t in history]
        proof = check_labels(dialogue, prefix.turn, history, true, target, facts, witnesses)
        routed[key] = {'choices': choices, 'tables': raw, 'facts': facts, 'evidence_checks': proof}
    if pending or routed.keys() != eligible:
        raise ValueError('A native eligible frame was omitted')
    return roster, dialogues, [{'key': k, 'fixed': v, 'route': routed.get(k)} for k, v in frozen.items()]


def score(rows, roster, dialogues, correction):
    selection = {}
    for (identity, service, turn), row in roster.items():
        selection.setdefault(identity, {})[service, turn] = row['addresses']
    references = GATE.scoring.sgd_frames(dialogues, selection)
    if references.keys() != roster.keys():
        raise ValueError('The official scorer and original roster differ')
    methods = CANDIDATE, *CONTROLS
    groups = {'all': rows, **{f: [r for r in rows if family(r['key'][1]) == f] for f in policy.FAMILIES}}
    result = {g: {m: {} for m in MODES} for g in groups}
    ledger, changes = [], {m: Counter() for m in MODES}
    for mode in MODES:
        for channel, (rate, kind) in NOISE.SCENARIOS.items():
            points = {}
            for row in rows:
                key, old, route = tuple(row['key']), row['fixed'], row['route']
                selected = route['tables'][route['choices'][mode]] if route else old[CANDIDATE]
                arms = {**old, CANDIDATE: selected, REFERENCE: old[CANDIDATE]}
                points[key] = [NOISE.arm_score(references[key], key, arms[m], m, rate, kind)['expected'] for m in methods]
                if route and channel == 'clean':
                    changes[mode]['switched'] += int(selected['reads'] != old[CANDIDATE]['reads'])
                    changes[mode]['clean_repairs'] += int(points[key][0] > points[key][1])
                    changes[mode]['clean_regressions'] += int(points[key][0] < points[key][1])
            for group, subset in groups.items():
                keys = [tuple(r['key']) for r in subset]
                result[group][mode][channel] = previous.native.contrast(keys, [points[k] for k in keys], CONTROLS, correction)
            ledger.append({'mode': mode, 'channel': channel, 'methods': methods,
                           'values': [{'key': k, 'points': v} for k, v in points.items()]})
    return result, ledger, changes


def run(data, output, stage):
    runtime = GATE.pinned_protocol(sgd_candidate=UPDATES.OFFER_BINDING_MODE)['sgd_prediction']['quantity_revision']
    _, fixed, cuts, _, _, _ = STUDY.AUDIT.load_run(data)
    baseline = GATE.intake.read(PARENT / 'development.json')
    frozen = GATE.intake.read(PARENT / 'freeze.json')
    if baseline['freeze'] != sha(PARENT / 'freeze.json') or frozen['selected'] != 'witnessed_read':
        raise ValueError('The original train-admitted flight replay changed')
    output.mkdir()
    selected = training(data, fixed, runtime, cuts, output, frozen)
    print('Training screen selected', selected, flush=True)
    if stage == 'training':
        return
    roster, dialogues, rows = development(data, runtime, baseline)
    traces = output / 'predictions.jsonl.gz'
    STUDY.ORIG.dump(traces, rows)
    if stage == 'tables':
        return
    correction = baseline['family'] + (1+len(policy.FAMILIES))*len(MODES)*len(NOISE.SCENARIOS)*len(CONTROLS)
    results, ledger, changes = score(rows, roster, dialogues, correction)
    paid = output / 'paired.jsonl.gz'
    STUDY.ORIG.dump(paid, ledger)
    atomic_json(output / 'development.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'stage': 'archived_multi_service_development', 'freeze': sha(output / 'freeze.json'), 'selected': selected,
        'parent_predictions': baseline['predictions'], 'predictions': sha(traces), 'paired_trace': sha(paid),
        'family': correction, 'eligible': sum(row['route'] is not None for row in rows),
        'comparisons': results, 'route_changes': changes})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('training', 'tables', 'full'), default='full')
    args = parser.parse_args()
    run(args.data, args.output, args.stage)
