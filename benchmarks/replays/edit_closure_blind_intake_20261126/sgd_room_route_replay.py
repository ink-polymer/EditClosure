"""Screen one-read hotel routing and replay it on archived multi-service development."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_room_route as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_multiservice_address_oracle as frontier
from . import sgd_room_ownership_replay as room


ROOT, STUDY, GATE, NOISE = room.ROOT, room.STUDY, room.GATE, room.NOISE
NATIVE, UPDATES, previous = room.NATIVE, room.UPDATES, room.party.previous
PARENT = ROOT / 'sgd-room-ownership-20261201'
BASE, CANDIDATE, MODES = room.BASE, room.CANDIDATE, policy.MODES
REFERENCE = 'fixed_room_route'
CONTROLS = REFERENCE, *UPDATES.PEERS


def support(dialogue, visible, turn, history, incumbent):
    found = policy.evidence(visible, turn, history, incumbent)
    if found != policy.evidence(dialogue, turn, history, incumbent):
        raise ValueError('A route used a hidden payload, label or future turn')
    return found


def closed_tables(visible, turn, history, grid, old, anchors, protected):
    edits = policy.rooms.proposals(visible, turn, history)[policy.EDIT_MODE]
    return [previous.revise(a, grid, b, paid, protected, edits)
            for a, b, (paid, _) in zip(anchors, old, history, strict=True)]


def receipt_checks(receipts, claims, history, actual, gold):
    observed = dict(zip(map(tuple, history), actual, strict=True))
    return ([{'address': q, 'code': v, 'correct': observed[q] == v} for q, v in receipts.items()],
            {m: all(gold[i] == v for i, v in facts.items()) for m, facts in claims.items()})


def training(data, fixed, runtime, cuts, output, base_freeze):
    source, stamp = previous.archive.load(previous.TRAIN_SOURCE, 'training')
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input('training')
    old_rooms = {tuple(r['key']): r for r in previous.load(PARENT / 'training.jsonl.gz')}
    rows = []
    for dialogue, prefix in room.REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        source_row, old = source.pop(key), old_rooms.pop(key)
        history, incumbent = old['history'], old['choices'][BASE]
        if (history != source_row['history'] or incumbent != source_row['choices'][BASE]
                or history != [[i, a[0]] for i, a in prefix.anchors]):
            raise ValueError('The pinned training address menu changed')
        choices = dict.fromkeys((BASE, *MODES), incumbent)
        scores = old['scores'][policy.EDIT_MODE]
        row = {'key': key, 'history': history, 'choices': choices, 'scores': dict.fromkeys(choices, scores),
               'peers': source_row['peers'], 'endpoints': 0, 'receipts': [], 'terminal_checks': {}}
        if dialogue.service.startswith('Hotels_'):
            visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
            claims, receipts = support(dialogue, visible, prefix.turn, history, incumbent)
            if claims:
                public = replace(prefix, fields=(), reference=())
                q, states = room.REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
                if q != incumbent:
                    raise ValueError('The frozen training chooser changed')
                dims = tuple(map(len, visible.domains))
                grid = state_grid(dims)
                current = [np.ravel_multi_index(state.T, dims) for state in states]
                decoded = anchors[key]['decoded']
                anchor = [np.asarray(decoded[str(i)][STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
                protected = STUDY.ORIG.previous.cue(composed[key], 'carrier') | STUDY.ORIG.previous.cue(composed[key], 'preference')
                tables = closed_tables(visible, prefix.turn, history, grid, current, anchor, protected)
                choices.update(policy.routes(tables, grid, history, incumbent, runtime['booking_receipt_route']['margin'],
                                             claims, receipts))
                target, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
                gold = np.ravel_multi_index(target, dims)
                if [STUDY.ORIG.score(table, gold, y-2) for table, y in zip(tables, actual, strict=True)] != scores:
                    raise ValueError('A routed training table disagrees with the fixed room replay')
                row['receipts'], row['terminal_checks'] = receipt_checks(receipts, claims, history, actual, target)
        rows.append(row)
    if source or old_rooms:
        raise ValueError('The original training roster was not fully replayed')

    def summary(group):
        return {m: room.REPLAY.parent.effects(group, m) for m in MODES}

    overall, folds = summary(rows), []
    for fold in cuts['folds']:
        view = [r for r in rows if r['key'][1] in fold['services']]
        if len(view) != fold['original_frames']:
            raise ValueError('The original training service fold changed')
        folds.append(summary(view))
    passing = [m for m, s in overall.items() if s['clean_repairs'] and not s['clean_regressions']
               and s['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    selected = max(passing, key=lambda m: (overall[m]['delta_pp']['iid25'], -MODES.index(m)), default=None)
    trace = output / 'training.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    atomic_json(output / 'freeze.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'training_parent': stamp, 'fixed_room_freeze': base_freeze, 'trace': sha(trace), 'summary': overall,
        'folds': folds, 'admitted': passing, 'selected': selected, 'margin': runtime['booking_receipt_route']['margin']})
    return selected


def expand(arm, history, q, dims):
    if arm['reads'] != [history[q]]:
        raise ValueError('An alternate branch was built for a different address')
    states = {}
    for branch in arm['branches']:
        for y in branch['responses']:
            if y in states:
                raise ValueError('A read branch is duplicated')
            states[y] = np.ravel_multi_index(branch['state'], dims)
    if set(states) != set(range(2, dims[history[q][0]])):
        raise ValueError('The original response alphabet was not used')
    return np.asarray([states[y] for y in sorted(states)])


def native_frame(dialogue, prefix, history, incumbent, arms, runtime, models, claims, receipts):
    visible, variants = frontier.all_addresses(dialogue, prefix, history, runtime, models)
    dims = tuple(map(len, visible.domains))
    old = [expand(block[frontier.FROZEN], history, q, dims) for q, block in enumerate(variants)]
    plan, grid, *_ = UPDATES.COMPOSITION.public(visible, prefix, models.request, None)
    if plan['history'] != history:
        raise ValueError('The native room response menu changed')
    original, _ = UPDATES.unread.compile_tables(visible, {**plan, 'anchors': dict(enumerate(range(len(history))))}, prefix.turn)
    anchors = [np.asarray(original[q][runtime['unread_mode']]) for q in range(len(history))]
    tables = closed_tables(visible, prefix.turn, history, grid, old, anchors, plan['carrier'] | plan['preference'])
    packed = [NATIVE.pack(tuple(address), grid[table]) for address, table in zip(history, tables, strict=True)]
    for arm in (CANDIDATE, *UPDATES.PEERS):
        q = history.index(arms[arm]['reads'][0])
        if packed[q] != arms[arm]:
            raise ValueError('A routed native table disagrees with the fixed room replay')
    choices = policy.routes(tables, grid, history, incumbent, runtime['booking_receipt_route']['margin'], claims, receipts)
    gold = dialogue.turns[prefix.turn].reference
    actual = [dialogue.domains[i].index(dialogue.turns[t].earlier_call[dialogue.slots[i]]) for i, t in history]
    checked, terminal = receipt_checks(receipts, claims, history, actual, gold)
    return {'choices': choices, 'tables': packed, 'receipts': checked, 'terminal_checks': terminal}


def development(data, runtime, parent):
    roster, dialogues, assets = previous.native.menu(data)
    native = GATE.intake.read(previous.PARENT / 'development.json')
    if native['assets'] != assets or native['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime:
        raise ValueError('The original native decoder or raw release changed')
    trace = PARENT / 'predictions.jsonl.gz'
    frozen = {tuple(r['key']): {**r['original'], **r['updates'].get(policy.EDIT_MODE, {})} for r in previous.load(trace)}
    if parent['predictions'] != sha(trace) or frozen.keys() != roster.keys():
        raise ValueError('The fixed room replay or roster changed')
    touched, eligible = [], {}
    for dialogue in dialogues:
        if not dialogue.service.startswith('Hotels_'):
            continue
        visible = NATIVE.witness.shared.previous.masked(dialogue, len(dialogue.turns)-1)
        entries = {}
        for turn in range(len(dialogue.turns)):
            key = dialogue.cluster, dialogue.service, turn
            if key in roster:
                history = roster[key]['addresses']
                incumbent = history.index(frozen[key][CANDIDATE]['reads'][0])
                facts = support(dialogue, visible, turn, history, incumbent)
                if facts[0]:
                    entries[key] = (incumbent, *facts)
        if entries:
            eligible.update(entries)
            touched.append(dialogue)
    models = NATIVE.load_models(data)
    wanted = {(d.cluster, d.service) for d in touched}
    pending = {key: {'history': row['addresses']} for key, row in roster.items() if key[:2] in wanted}
    route = {}
    for frame, _, _, prefix, _, _, dialogue, _ in NATIVE.SCREEN.model_records(
            touched, pending, models.reader, models.calibration):
        key = frame.key
        if key in eligible:
            incumbent, claims, receipts = eligible[key]
            route[key] = native_frame(dialogue, prefix, roster[key]['addresses'], incumbent, frozen[key],
                                      runtime, models, claims, receipts)
    if pending or route.keys() != eligible.keys():
        raise ValueError('A native room routing frame was omitted')
    return roster, dialogues, [{'key': key, 'fixed': arms, 'route': route.get(key)} for key, arms in frozen.items()]


def score(rows, roster, dialogues, family):
    selection = {}
    for (identity, service, turn), row in roster.items():
        selection.setdefault(identity, {})[service, turn] = row['addresses']
    references = GATE.scoring.sgd_frames(dialogues, selection)
    if references.keys() != roster.keys():
        raise ValueError('The formal scorer and frozen routing menu disagree')
    methods = CANDIDATE, *CONTROLS
    groups = {'all': rows, 'hotels': [r for r in rows if r['key'][1].startswith('Hotels_')]}
    output = {group: {m: {} for m in MODES} for group in groups}
    ledger, changes = [], {m: Counter() for m in MODES}
    for mode in MODES:
        for channel, (rate, kind) in NOISE.SCENARIOS.items():
            values = {}
            for row in rows:
                key, old, route = tuple(row['key']), row['fixed'], row['route']
                selected = route['tables'][route['choices'][mode]] if route else old[CANDIDATE]
                arms = {**old, CANDIDATE: selected, REFERENCE: old[CANDIDATE]}
                values[key] = [NOISE.arm_score(references[key], key, arms[m], m, rate, kind)['expected'] for m in methods]
                if route and channel == 'clean':
                    changes[mode]['switched'] += int(selected['reads'] != old[CANDIDATE]['reads'])
                    changes[mode]['clean_repairs'] += int(values[key][0] > values[key][1])
                    changes[mode]['clean_regressions'] += int(values[key][0] < values[key][1])
            for group, subset in groups.items():
                keys = [tuple(row['key']) for row in subset]
                output[group][mode][channel] = previous.native.contrast(keys, [values[k] for k in keys], CONTROLS, family)
            ledger.append({'mode': mode, 'channel': channel, 'methods': methods,
                           'values': [{'key': k, 'points': v} for k, v in values.items()]})
    return output, ledger, changes


def run(data, output, *, tables_only=False):
    runtime = GATE.pinned_protocol(sgd_candidate=UPDATES.OFFER_BINDING_MODE)['sgd_prediction']['quantity_revision']
    _, fixed, cuts, _, _, _ = STUDY.AUDIT.load_run(data)
    parent = GATE.intake.read(PARENT / 'development.json')
    freeze = GATE.intake.read(PARENT / 'freeze.json')
    if parent['freeze'] != sha(PARENT / 'freeze.json') or freeze['trace'] != sha(PARENT / 'training.jsonl.gz'):
        raise ValueError('The fixed hotel experiment changed')
    output.mkdir()
    selected = training(data, fixed, runtime, cuts, output, parent['freeze'])
    print('Training screen selected', selected, flush=True)
    roster, dialogues, predictions = development(data, runtime, parent)
    trace = output / 'predictions.jsonl.gz'
    STUDY.ORIG.dump(trace, predictions)
    if tables_only:
        return
    family = parent['family'] + 2 * len(MODES) * len(NOISE.SCENARIOS) * len(CONTROLS)
    results, scores, changes = score(predictions, roster, dialogues, family)
    paired = output / 'paired.jsonl.gz'
    STUDY.ORIG.dump(paired, scores)
    atomic_json(output / 'development.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'stage': 'archived_multi_service_development', 'freeze': sha(output / 'freeze.json'), 'selected': selected,
        'parent_predictions': parent['predictions'], 'predictions': sha(trace), 'paired_trace': sha(paired),
        'family': family, 'eligible': sum(row['route'] is not None for row in predictions),
        'comparisons': results, 'route_changes': changes})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    run(args.data, args.output, tables_only=args.tables_only)
