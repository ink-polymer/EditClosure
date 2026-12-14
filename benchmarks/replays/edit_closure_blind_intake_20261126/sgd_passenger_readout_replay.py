"""Screen causal flight readout on train and replay the original multi-service development set."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_passenger_readout as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_room_route_replay as hotel


ROOT, STUDY, GATE, NOISE = hotel.ROOT, hotel.STUDY, hotel.GATE, hotel.NOISE
NATIVE, UPDATES, previous = hotel.NATIVE, hotel.UPDATES, hotel.previous
REPLAY = hotel.room.REPLAY
PARENT = ROOT / 'sgd-room-route-20261201'
BASE, CANDIDATE, MODES = hotel.BASE, hotel.CANDIDATE, policy.MODES
REFERENCE = 'fixed_passenger_readout'
CONTROLS = REFERENCE, *UPDATES.PEERS


def checked(dialogue, visible, turn, menu):
    evidence = policy.scope(visible, turn, menu)
    if evidence != policy.scope(dialogue, turn, menu):
        raise ValueError('A passenger readout used a label, hidden call or later turn')
    return evidence


def compile_tables(visible, turn, history, grid, original, anchors, protected, evidence):
    tables = policy.tables(visible, turn, history, grid, original, anchors, protected, evidence)
    slot, addresses, _ = evidence
    for mode, proposed in tables.items():
        for (paid, stamp), old, base, updated in zip(history, original, anchors, proposed, strict=True):
            difference = grid[old] != grid[updated]
            if not difference.any():
                continue
            if (np.count_nonzero(difference, axis=1).max() > 1 or not difference[:, slot].any()
                    or any(np.any(difference[:, i] & (grid[updated][:, i] != v)) for i, v in protected.items())):
                raise ValueError('Passenger readout changed unrelated coordinates')
            if paid == slot:
                if stamp not in addresses or paid in protected or not np.array_equal(
                        grid[updated][difference[:, paid], paid], np.arange(2, len(old)+2)[difference[:, paid]]):
                    raise ValueError('The paid coordinate did not come from its one actual response')
                # Under this readout, the anchor and response carry the same paid
                # interpretation. The original unread edit pattern stays intact.
                anchor = grid[base].copy()
                anchor[:, paid] = grid[updated][:, paid]
            else:
                if mode != MODES[-1] or difference[:, paid].any():
                    raise ValueError('An unpaid passenger change exceeded its edit budget')
                anchor = grid[base]
            if (np.count_nonzero(anchor != grid[updated], axis=1) > 2).any():
                raise ValueError('A passenger update exceeded the original closed state budget')
    return tables


def training(data, fixed, runtime, cuts, output):
    source, stamp = previous.archive.load(previous.TRAIN_SOURCE, 'training')
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input('training')
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old = source.pop(key)
        history, q = old['history'], old['choices'][BASE]
        if history != [[i, a[0]] for i, a in prefix.anchors]:
            raise ValueError('The training address menu changed')
        choices = dict.fromkeys((BASE, *MODES), q)
        scores = dict.fromkeys(choices, old['scores'][BASE])
        address_checks = []
        if dialogue.service.startswith('Flights_'):
            visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
            evidence = checked(dialogue, visible, prefix.turn, history)
            if evidence[1]:
                public = replace(prefix, fields=(), reference=())
                chosen, found = REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
                if chosen != q:
                    raise ValueError('An address changed on the frozen train roster')
                dims = tuple(map(len, visible.domains))
                grid = state_grid(dims)
                original = [np.ravel_multi_index(table.T, dims) for table in found]
                decoded = anchors[key]['decoded']
                before = [np.asarray(decoded[str(i)][STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
                protected = STUDY.ORIG.previous.cue(composed[key], 'carrier') | STUDY.ORIG.previous.cue(composed[key], 'preference')
                tables = compile_tables(visible, prefix.turn, history, grid, original, before, protected, evidence)
                gold, values = STUDY.AUDIT.RANK.factual(dialogue, prefix)
                truth = np.ravel_multi_index(gold, dims)
                for method, panels in {BASE: original, **tables}.items():
                    scores[method] = [STUDY.ORIG.score(table, truth, value-2) for table, value in zip(panels, values, strict=True)]
                if scores[BASE] != old['scores'][BASE]:
                    raise ValueError('The baseline training tables failed to reproduce')
                slot, allowed, _ = evidence
                address_checks = [{'q': i, 'matches_current': values[i] == gold[slot],
                                   'typed_agreement': allowed[at] == values[i] if allowed[at] is not None else None}
                                  for i, (paid, at) in enumerate(history) if paid == slot and at in allowed]
        rows.append({'key': key, 'history': history, 'choices': choices, 'scores': scores, 'address_checks': address_checks,
                     'peers': old['peers'], 'endpoints': 0})
    if source:
        raise ValueError('The original training roster was not fully replayed')

    def summary(group):
        return {m: REPLAY.parent.effects(group, m) for m in MODES}

    overall, folds = summary(rows), []
    for fold in cuts['folds']:
        view = [r for r in rows if r['key'][1] in fold['services']]
        if len(view) != fold['original_frames']:
            raise ValueError('The original service fold changed')
        folds.append(summary(view))
    passing = [m for m, s in overall.items() if s['clean_repairs'] and not s['all_address_clean_regressions']
               and s['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    selected = max(passing, key=lambda m: (overall[m]['delta_pp']['iid25'], -MODES.index(m)), default=None)
    trace = output / 'training.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    atomic_json(output / 'freeze.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'training_parent': stamp, 'trace': sha(trace), 'summary': overall, 'folds': folds, 'admitted': passing, 'selected': selected})
    return selected


def parent_arms(row):
    arms = row['fixed']
    if route := row['route']:
        arms = {**arms, CANDIDATE: route['tables'][route['choices']['current_star']]}
    return arms


def development(data, runtime, parent):
    roster, dialogues, assets = previous.native.menu(data)
    raw = GATE.intake.read(previous.PARENT / 'development.json')
    if raw['assets'] != assets or raw['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime:
        raise ValueError('The original native decoder or release changed')
    trace = PARENT / 'predictions.jsonl.gz'
    frozen = {tuple(row['key']): parent_arms(row) for row in previous.load(trace)}
    if parent['predictions'] != sha(trace) or frozen.keys() != roster.keys():
        raise ValueError('The prior hotel replay or development menu changed')
    wanted = [d for d in dialogues if d.service.startswith('Flights_')]
    labels = {(d.cluster, d.service) for d in wanted}
    pending = {key: {'history': row['addresses']} for key, row in roster.items() if key[:2] in labels}
    models = NATIVE.load_models(data)
    updates = {}
    for frame, _, _, prefix, _, _, dialogue, _ in NATIVE.SCREEN.model_records(wanted, pending, models.reader, models.calibration):
        key = frame.key
        history = roster[key]['addresses']
        visible = NATIVE.witness.shared.previous.masked(dialogue, prefix.turn)
        evidence = checked(dialogue, visible, prefix.turn, history)
        if not evidence[1]:
            continue
        _, variants = hotel.frontier.all_addresses(dialogue, prefix, history, runtime, models)
        dims = tuple(map(len, visible.domains))
        old = [hotel.expand(arms[hotel.frontier.BROAD], history, q, dims) for q, arms in enumerate(variants)]
        plan, grid, *_ = UPDATES.COMPOSITION.public(visible, prefix, models.request, None)
        if plan['history'] != history:
            raise ValueError('The local passenger table changed the legal read menu')
        original, _ = UPDATES.unread.compile_tables(visible, {**plan, 'anchors': dict(enumerate(range(len(history))))}, prefix.turn)
        before = [np.asarray(original[q][runtime['unread_mode']]) for q in range(len(history))]
        tables = compile_tables(visible, prefix.turn, history, grid, old, before, plan['carrier'] | plan['preference'], evidence)
        methods = CANDIDATE, *UPDATES.PEERS
        selected = {m: history.index(frozen[key][m]['reads'][0]) for m in methods}
        for m, q in selected.items():
            if NATIVE.pack(tuple(history[q]), grid[old[q]]) != frozen[key][m]:
                raise ValueError('An original fixed-read table does not reproduce')
        slot, addresses, edits = evidence
        proof = {'slot': slot, 'address_claims': addresses, 'unread_edits': [asdict(edit) for edit in edits]}
        updates[key] = {'evidence': proof, 'updates': {mode: {
            m: NATIVE.pack(tuple(history[q]), grid[panels[q]]) for m, q in selected.items()} for mode, panels in tables.items()}}
    if pending:
        raise ValueError('A flight frame was skipped in the native replay')
    rows = [{'key': k, 'original': a, **updates.get(k, {'evidence': None, 'updates': {}})} for k, a in frozen.items()]
    return roster, dialogues, rows


def score(rows, roster, dialogues, family):
    selection = {}
    for (identity, service, turn), row in roster.items():
        selection.setdefault(identity, {})[service, turn] = row['addresses']
    references = GATE.scoring.sgd_frames(dialogues, selection)
    if references.keys() != roster.keys():
        raise ValueError('The formal scorer and passenger read menu disagree')
    methods = CANDIDATE, *CONTROLS
    groups = {'all': rows, 'flights': [r for r in rows if r['key'][1].startswith('Flights_')]}
    reports = {g: {m: {} for m in MODES} for g in groups}
    ledger, changes = [], {m: Counter() for m in MODES}
    for mode in MODES:
        for channel, (rate, kind) in NOISE.SCENARIOS.items():
            values = {}
            for row in rows:
                key, old = tuple(row['key']), row['original']
                arms = {**old, **row['updates'].get(mode, {}), REFERENCE: old[CANDIDATE]}
                values[key] = [NOISE.arm_score(references[key], key, arms[m], m, rate, kind)['expected'] for m in methods]
                if channel == 'clean':
                    changes[mode]['changed'] += int(arms[CANDIDATE] != old[CANDIDATE])
                    changes[mode]['clean_repairs'] += int(values[key][0] > values[key][1])
                    changes[mode]['clean_regressions'] += int(values[key][0] < values[key][1])
            for group, subset in groups.items():
                keys = [tuple(r['key']) for r in subset]
                reports[group][mode][channel] = previous.native.contrast(keys, [values[k] for k in keys], CONTROLS, family)
            ledger.append({'mode': mode, 'channel': channel, 'methods': methods,
                           'values': [{'key': k, 'points': v} for k, v in values.items()]})
    return reports, ledger, changes


def run(data, output, stage):
    runtime = GATE.pinned_protocol(sgd_candidate=UPDATES.OFFER_BINDING_MODE)['sgd_prediction']['quantity_revision']
    _, fixed, cuts, _, _, _ = STUDY.AUDIT.load_run(data)
    parent = GATE.intake.read(PARENT / 'development.json')
    output.mkdir()
    selected = training(data, fixed, runtime, cuts, output)
    print('Training screen selected', selected, flush=True)
    if stage == 'training':
        return
    roster, dialogues, predictions = development(data, runtime, parent)
    ledger = output / 'predictions.jsonl.gz'
    STUDY.ORIG.dump(ledger, predictions)
    if stage == 'tables':
        return
    family = parent['family'] + 2 * len(MODES) * len(NOISE.SCENARIOS) * len(CONTROLS)
    results, scores, changes = score(predictions, roster, dialogues, family)
    paired = output / 'paired.jsonl.gz'
    STUDY.ORIG.dump(paired, scores)
    atomic_json(output / 'development.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'stage': 'archived_multi_service_development', 'freeze': sha(output / 'freeze.json'), 'selected': selected,
        'parent_predictions': parent['predictions'], 'predictions': sha(ledger), 'paired_trace': sha(paired),
        'comparisons': results, 'family': family, 'readout_changes': changes})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('training', 'tables', 'full'), default='full')
    opts = parser.parse_args()
    run(opts.data, opts.output, opts.stage)
