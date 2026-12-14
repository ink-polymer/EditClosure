"""Lock a jointly screened SGD candidate and score the full archived read matrix."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_screened_composition as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_cabin_alternatives_replay as cabin
from . import sgd_carrier_handoff_replay as carrier
from . import sgd_party_scope_replay as party
from . import sgd_passenger_readout_replay as passenger
from . import sgd_stage_route_replay as stage


ROOT, STUDY, GATE, NOISE = stage.ROOT, stage.STUDY, stage.GATE, stage.NOISE
NATIVE, UPDATES, REPLAY = stage.NATIVE, stage.UPDATES, stage.REPLAY
BASE, CANDIDATE = stage.BASE, stage.CANDIDATE
ARM = 'screened_composition'
FIXED, ARCHIVED, EXPLORATORY = 'same_decoder_fixed_read', 'native_frozen_offer_binding', 'wide_development_composition'
SHARED = {m: 'screened_' + m for m in UPDATES.PEERS}
CONTROLS = FIXED, ARCHIVED, EXPLORATORY, *SHARED.values()
GROUPS = 'all', 'Flights', 'Restaurants', *policy.stage.FAMILIES
STAGE_PARENT = ROOT / 'sgd-stage-route-20261201'
OPTIONS = {
    'cabin': ('sgd-cabin-alternatives-20261201', cabin, policy.cabin, 'policy'),
    'carrier': ('sgd-carrier-handoff-20261201', carrier, policy.carrier, 'rule'),
    'party': ('sgd-party-scope-20261201', party, policy.party, 'policy'),
    'passenger': ('sgd-passenger-readout-20261201', passenger, policy.passenger, 'policy'),
    'route': ('sgd-stage-route-20261201', stage, policy.stage, 'policy'),
}


def selection(runtime):
    values, proof = {}, {}
    for name, (folder, driver, implementation, key) in OPTIONS.items():
        path = ROOT / folder / 'freeze.json'
        receipt = GATE.intake.read(path)
        chosen = receipt['selected']
        evidence = ROOT / folder / 'training.jsonl.gz'
        if (chosen not in implementation.MODES or chosen not in receipt['admitted'] or receipt['read_budget'] != 1
                or receipt[key] != sha(implementation.__file__) or receipt['source'] != sha(driver.__file__)
                or receipt['trace'] != sha(evidence)):
            raise ValueError(f'Training selection is unavailable or changed for {name}')
        if name == 'route' and receipt['margin'] != runtime['booking_receipt_route']['margin']:
            raise ValueError('The single-read switch margin is no longer the original one')
        values[name] = chosen
        proof[name] = {'selection': chosen, 'receipt': sha(path), 'training': sha(evidence)}
    if values['passenger'] != 'witnessed_read':
        raise ValueError('The selected readout is missing its original corroboration guard')
    return policy.Selection(**values, margin=runtime['booking_receipt_route']['margin']), proof


def public_facts(dialogue, visible, turn, history, selected):
    facts = policy.evidence(visible, turn, history, selected)
    if facts != policy.evidence(dialogue, turn, history, selected):
        raise ValueError('Composition depended on a hidden API value, future turn or label')
    return facts


def train_frame(dialogue, visible, prefix, history, old, anchors, composed, fixed, runtime, selected, facts):
    public = replace(prefix, fields=(), reference=())
    incumbent, native = REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
    if incumbent != old['choices'][BASE]:
        raise ValueError('The original training read changed')
    dims = tuple(map(len, visible.domains))
    grid = state_grid(dims)
    original = [np.ravel_multi_index(t.T, dims) for t in native]
    before = [np.asarray(anchors['decoded'][str(q)][STUDY.SCOPE.parent.ANCHOR]) for q in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    chosen, updated = policy.compose(visible, prefix.turn, history, grid, original, before, protected,
                                     incumbent, selected, facts)
    target, responses = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    gold = np.ravel_multi_index(target, dims)
    points = {m: [STUDY.ORIG.score(t, gold, y-2) for t, y in zip(tables, responses, strict=True)]
              for m, tables in ((BASE, original), (ARM, updated))}
    if points[BASE] != old['scores'][BASE]:
        raise ValueError('The original training table failed to reproduce')
    return chosen, points


def training(data, fixed, runtime, cuts, output, selected):
    source, digest = carrier.archive.load(carrier.TRAIN_SOURCE, 'training')
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input('training')
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old = source.pop(key)
        history, incumbent = old['history'], old['choices'][BASE]
        if history != [[i, a[0]] for i, a in prefix.anchors]:
            raise ValueError('A training read menu changed')
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        facts = public_facts(dialogue, visible, prefix.turn, history, selected)
        chosen, points = incumbent, dict.fromkeys((BASE, ARM), old['scores'][BASE])
        if facts:
            chosen, points = train_frame(dialogue, visible, prefix, history, old, anchors[key], composed[key], fixed,
                                         runtime, selected, facts)
        rows.append({'key': key, 'history': history, 'choices': {BASE: incumbent, ARM: chosen}, 'scores': points,
                     'evidence_slots': [e.slot for e in facts.edits], 'corroborated_count': any(
                         value is not None for value in facts.passenger[1].values()), 'terminal_slots': sorted(facts.terminal),
                     'peers': old['peers'], 'endpoints': 0})
    if source:
        raise ValueError('The reference training roster was not completely replayed')
    score = REPLAY.parent.effects
    joint, folds = score(rows, ARM), []
    for fold in cuts['folds']:
        group = [r for r in rows if r['key'][1] in fold['services']]
        if len(group) != fold['original_frames']:
            raise ValueError('The original service split changed')
        folds.append(score(group, ARM))
    admitted = bool(joint['clean_repairs'] and not joint['clean_regressions'] and not joint['all_address_clean_regressions']
                    and joint['delta_pp']['iid25'] > 1e-12 and all(r['delta_pp']['iid25'] >= -1e-12 for r in folds))
    trace = output / 'training.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    return {'source': digest, 'trace': sha(trace), 'summary': joint, 'folds': folds, 'admitted': admitted}


def native_frame(dialogue, visible, prefix, menu, models, runtime, original, selected, facts):
    incumbent, native = REPLAY.parent.response_tables(visible, prefix, models.request, runtime, menu)
    incumbent_from_packet = menu.index(original[CANDIDATE]['reads'][0])
    if incumbent != incumbent_from_packet:
        raise ValueError('The original candidate changed its read')
    dims = tuple(map(len, dialogue.domains))
    plan, grid, *_ = UPDATES.COMPOSITION.public(visible, prefix, models.request, None)
    if plan['history'] != menu:
        raise ValueError('The extended candidate changed the original legal read menu')
    original_tables = [np.ravel_multi_index(states.T, dims) for states in native]
    addresses = dict(enumerate(range(len(menu))))
    anchors, _ = UPDATES.unread.compile_tables(visible, {**plan, 'anchors': addresses}, prefix.turn)
    before = [np.asarray(anchors[q][runtime['unread_mode']]) for q in addresses]
    protected = plan['carrier'] | plan['preference']
    for method in (CANDIDATE, *UPDATES.PEERS):
        q = menu.index(original[method]['reads'][0])
        if original[method] != NATIVE.pack(menu[q], native[q]):
            raise ValueError('An original response table failed to reproduce')
    chosen, tables = policy.compose(visible, prefix.turn, menu, grid, original_tables, before, protected,
                                     incumbent, selected, facts)
    packed = [NATIVE.pack(q, grid[t]) for q, t in zip(menu, tables, strict=True)]
    new = {CANDIDATE: packed[chosen], FIXED: packed[incumbent], **{
        alias: packed[menu.index(original[method]['reads'][0])] for method, alias in SHARED.items()}}
    return new, packed


def replan(dialogues, roster, original, models, runtime, selected):
    """Apply the candidate on any native roster without scoring or accessing API values."""
    touched, included = [], {}
    for d in dialogues:
        visible = NATIVE.witness.shared.previous.masked(d, len(d.turns)-1)
        facts = {}
        for t in range(len(d.turns)):
            key = d.cluster, d.service, t
            if key in roster and (found := public_facts(d, visible, t, roster[key], selected)):
                facts[key] = found
        if facts:
            touched.append(d)
            included.update(facts)
    groups = {(d.cluster, d.service) for d in touched}
    pending = {key: {'history': value} for key, value in roster.items() if key[:2] in groups}
    replayed = {}
    for frame, _, _, prefix, _, _, dialogue, _ in NATIVE.SCREEN.model_records(touched, pending, models.reader, models.calibration):
        key = frame.key
        if key not in included:
            continue
        visible = NATIVE.witness.shared.previous.masked(dialogue, prefix.turn)
        public = replace(prefix, fields=(), reference=())
        changed, tables = native_frame(dialogue, visible, public, roster[key], models, runtime, original[key], selected,
                                       included[key])
        facts = included[key]
        replayed[key] = (changed, {'tables': tables, 'terminal': facts.terminal,
                                  'receipts': [[list(q), code] for q, code in sorted(facts.receipts.items())]})
    if pending or replayed.keys() != included.keys():
        raise ValueError('The selected native roster did not reproduce')
    for key, base in original.items():
        new, proof = replayed.get(key, ({CANDIDATE: base[CANDIDATE], FIXED: base[CANDIDATE], **{
            alias: base[method] for method, alias in SHARED.items()}}, None))
        yield {'key': key, 'arms': {**base, **new, ARCHIVED: base[CANDIDATE]}, 'proof': proof}


def development(data, runtime, selected):
    roster, dialogues, assets = carrier.native.menu(data)
    root = carrier.PARENT
    native_report = GATE.intake.read(root / 'development.json')
    native_file = root / 'predictions.jsonl.gz'
    if (native_report['assets'] != assets or native_report['predictions'] != sha(native_file)
            or native_report['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime):
        raise ValueError('The frozen source predictions or original raw release changed')
    original = {tuple(r['key']): r['arms'] for r in carrier.load(native_file)}
    route = STAGE_PARENT / 'predictions.jsonl.gz'
    wide = GATE.intake.read(STAGE_PARENT / 'development.json')
    if wide['predictions'] != sha(route) or wide['selected'] != selected.route:
        raise ValueError('The prior exploratory composition changed')
    comparison = {tuple(row['key']): (row['route']['tables'][row['route']['choices'][selected.route]]
                  if row['route'] else row['fixed'][CANDIDATE]) for row in carrier.load(route)}
    if roster.keys() != original.keys() or roster.keys() != comparison.keys():
        raise ValueError('The archived predecessor used a different source roster')
    rows = list(replan(dialogues, {k: v['addresses'] for k, v in roster.items()}, original, NATIVE.load_models(data),
                       runtime, selected))
    for row in rows:
        row['arms'][EXPLORATORY] = comparison[tuple(row['key'])]
    return roster, dialogues, rows, native_report, wide


def score(roster, dialogues, rows, native, wide):
    selection = {}
    for (identity, service, turn), data in roster.items():
        selection.setdefault(identity, {})[service, turn] = data['addresses']
    references = GATE.scoring.sgd_frames(dialogues, selection)
    if references.keys() != roster.keys():
        raise ValueError('The original score roster differs from native replay')
    official = tuple(native['pinned_protocol']['rules']['official']['controls'])
    correction = wide['family'] + len(GROUPS)*len(NOISE.SCENARIOS)*len(CONTROLS) + len(official)
    report, ledger = {}, []
    for channel, (rate, kind) in NOISE.SCENARIOS.items():
        methods = CANDIDATE, *CONTROLS, *(official if channel == 'iid25' else ())
        points = {}
        for row in rows:
            key, arms = tuple(row['key']), row['arms']
            points[key] = [NOISE.arm_score(references[key], key, arms[m], m, rate, kind)['expected'] for m in methods]
        summaries = {}
        for group in GROUPS:
            keys = [k for k in points if group == 'all' or stage.family(k[1]) == group]
            summaries[group] = carrier.native.contrast(keys, [points[k][:1+len(CONTROLS)] for k in keys], CONTROLS, correction)
        if channel == 'iid25':
            summaries['all_official'] = carrier.native.contrast(list(points), [[v[0], *v[1+len(CONTROLS):]] for v in points.values()],
                                                               official, correction)
        report[channel] = summaries
        ledger.append({'channel': channel, 'methods': methods, 'values': [{'key': k, 'points': v} for k, v in points.items()]})
    return report, ledger, correction


def run(data, output, training_only):
    base = GATE.pinned_protocol(sgd_candidate=UPDATES.OFFER_BINDING_MODE)
    runtime = base['sgd_prediction']['quantity_revision']
    _, fixed, cuts, _, _, _ = STUDY.AUDIT.load_run(data)
    chosen, components = selection(runtime)
    output.mkdir()
    screened = training(data, fixed, runtime, cuts, output, chosen)
    lock = output / 'freeze.json'
    atomic_json(lock, {'stage': 'candidate_training_freeze', 'source': sha(__file__), 'policy': sha(policy.__file__),
                       'base_prediction': base['sgd_prediction'], 'read_budget': 1,
                       'selected': asdict(chosen), 'components': components, 'training': screened})
    print('Joint training admitted:', screened['admitted'], flush=True)
    if training_only:
        return
    roster, dialogues, rows, native, wide = development(data, runtime, chosen)
    predictions = output / 'predictions.jsonl.gz'
    STUDY.ORIG.dump(predictions, rows)
    comparisons, ledger, correction = score(roster, dialogues, rows, native, wide)
    paired = output / 'paired.jsonl.gz'
    STUDY.ORIG.dump(paired, ledger)
    counts = {g: dict(Counter(v['verdict'] for v in block['comparisons'].values()))
              for g, block in comparisons['iid25'].items()}
    atomic_json(output / 'development.json', {'stage': 'archived_multi_service_development', 'source': sha(__file__),
        'policy': sha(policy.__file__), 'read_budget': 1, 'freeze': sha(lock), 'predictions': sha(predictions),
        'paired_trace': sha(paired), 'family': correction, 'base_predictions': native['predictions'],
        'exploratory_predictions': wide['predictions'], 'comparisons': comparisons, 'iid25_verdicts': counts})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    cli.add_argument('--training-only', action='store_true')
    args = cli.parse_args()
    run(args.data, args.output, args.training_only)
