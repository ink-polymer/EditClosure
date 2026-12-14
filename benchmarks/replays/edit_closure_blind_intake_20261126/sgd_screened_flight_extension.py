"""Add only training-supported flight confirmations to the screened one-read composition."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from benchmarks import edit_closure_sgd_purchase_deferral as deferral
from experiments.io import atomic_json, sha
from . import sgd_purchase_deferral_replay as old_deferral
from . import sgd_screened_composition_native as original
from . import sgd_screened_composition_replay as base


ROOT, READ, DUMP = base.ROOT, base.GATE.intake.read, base.STUDY.ORIG.dump
STRICT_PATH = ROOT/'sgd-screened-composition-20261202'
DIRECT, ANSWER, EXTENDED = 'screened_direct', 'answered_confirmation', 'answered_with_deferral'
MODES = ANSWER, EXTENDED
GROUPS = base.GROUPS
CONTROLS = (DIRECT, base.FIXED, base.ARCHIVED, base.EXPLORATORY, *base.SHARED.values())


def select_extension():
    carrier_path = ROOT/'sgd-carrier-handoff-20261201'/'freeze.json'
    previous = READ(carrier_path)
    trace = carrier_path.with_name('training.jsonl.gz')
    if (previous['rule'] != sha(base.policy.carrier.__file__) or previous['source'] != sha(base.carrier.__file__)
            or previous['read_budget'] != 1 or previous['trace'] != sha(trace)):
        raise ValueError('The training-confirmed carrier evidence changed')
    rows = list(base.carrier.load(trace))
    if len(rows) != 5629 or len({tuple(r['key']) for r in rows}) != len(rows):
        raise ValueError('The original training carrier roster changed')
    verified = {}
    for mode in base.policy.carrier.MODES:
        evidence = [r for r in rows if mode in r['supports']]
        info = previous['summary'][mode]
        if len(evidence) != info['claims'] or sum(r['supports'][mode] for r in evidence) != info['correct_claims']:
            raise ValueError('The native carrier evidence summary did not reproduce')
        if mode in previous['admitted'] and all(r['supports'][mode] for r in evidence):
            verified[mode] = len({r['key'][0] for r in evidence})
    order = base.policy.carrier.MODES
    answer = max(verified, key=lambda mode: (previous['summary'][mode]['delta_pp']['iid25'],
                                             verified[mode], -order.index(mode)))
    file = ROOT/'sgd-purchase-deferral'/'freeze.json'
    purchase = READ(file)
    mode = purchase['selected']
    if (mode not in deferral.MODES or mode not in purchase['admitted']
            or purchase['policy'] != sha(deferral.__file__) or purchase['runner'] != sha(old_deferral.__file__)
            or purchase['trace'] != sha(file.with_name('training.jsonl.gz')) or purchase['read_budget'] != 1):
        raise ValueError('The source-frozen deferral is unavailable')
    return answer, mode, {'carrier': sha(carrier_path), 'correct_dialogues_by_carrier_rule': verified,
                          'deferral': sha(file), 'carrier_choice': answer, 'deferral_choice': mode}


def addition(previous, deferred):
    """Treat same-slot confirmations as alternatives, keeping the existing one on disagreement."""
    occupied = {edit.slot for edit in previous}
    return (*previous, *(edit for edit in deferred if edit.slot not in occupied))


def facts(dialogue, visible, turn, history, selected, answer, defer):
    strict = base.public_facts(dialogue, visible, turn, history, selected)
    if not visible.service.startswith('Flights_'):
        return strict, strict, strict
    answered = base.public_facts(dialogue, visible, turn, history, replace(selected, carrier=answer))
    extended = deferral.proposals(visible, turn, history)[defer]
    if extended != deferral.proposals(dialogue, turn, history)[defer]:
        raise ValueError('Deferral evidence sees a masked value or a future turn')
    return strict, answered, replace(answered, edits=addition(answered.edits, extended))


def measure(records, mode):
    # Reuse the original training protocol, taking the current strict composition as the anchor.
    return base.REPLAY.parent.effects([
        {**r, 'choices': {base.BASE: r['choices'][DIRECT], mode: r['choices'][mode]},
         'scores': {base.BASE: r['scores'][DIRECT], mode: r['scores'][mode]}} for r in records], mode)


def training(data, fixed, cuts, runtime, selected, answer, defer, output):
    split, _, (_, anchors, composed) = base.STUDY.SCOPE.read_input('training')
    previous = {tuple(r['key']): r for r in base.carrier.load(STRICT_PATH/'training.jsonl.gz')}
    records = []
    for dialogue, prefix in base.REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old = previous.pop(key)
        history = old['history']
        if history != [[slot, entry[0]] for slot, entry in prefix.anchors]:
            raise ValueError('A training frame changed its original legal menu')
        visible = base.STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        strict, confirmed, combined = facts(dialogue, visible, prefix.turn, history, selected, answer, defer)
        known_read, known_tables = old['choices'][base.ARM], old['scores'][base.ARM]
        choices = dict.fromkeys((DIRECT, *MODES), known_read)
        scores = dict.fromkeys(choices, known_tables)
        if strict != confirmed or strict != combined:
            def compile(fact):
                return base.train_frame(dialogue, visible, prefix, history, old, anchors[key], composed[key],
                                        fixed, runtime, selected, fact)
            check, points = compile(strict)
            if check != known_read or points[base.ARM] != known_tables:
                raise ValueError('The strict training composition did not reproduce')
            for name, policy in zip(MODES, (confirmed, combined), strict=True):
                if policy != strict:
                    choices[name], table = compile(policy)
                    scores[name] = table[base.ARM]
        records.append({'key': key, 'history': history, 'choices': choices, 'scores': scores,
                        'peers': old['peers'], 'endpoints': 0,
                        'confirmed_slots': [edit.slot for edit in confirmed.edits],
                        'extra_deferral': combined.edits != confirmed.edits})
    if previous:
        raise ValueError('Not all original training frames were compared')
    stats = {mode: measure(records, mode) for mode in MODES}
    folds = []
    for fold in cuts['folds']:
        rows = [r for r in records if r['key'][1] in fold['services']]
        if len(rows) != fold['original_frames']:
            raise ValueError('The original training folds changed')
        folds.append({mode: measure(rows, mode) for mode in MODES})
    admitted = [m for m in MODES if not (stats[m]['clean_regressions'] or stats[m]['all_address_clean_regressions'])
                and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)
                and stats[m]['delta_pp']['iid25'] >= -1e-12]
    winner = max(admitted, key=lambda m: (stats[m]['delta_pp']['iid25'], -MODES.index(m)), default=DIRECT)
    trace = output/'training.jsonl.gz'
    DUMP(trace, records)
    return {'frames': len(records), 'summary': stats, 'folds': folds, 'admitted': admitted,
            'selected': winner, 'trace': sha(trace)}


def development(data, runtime, selection, answer, defer):
    roster, dialogues, assets = base.carrier.native.menu(data)
    prior = READ(STRICT_PATH/'development.json')
    native = READ(base.carrier.PARENT/'development.json')
    source = STRICT_PATH/'predictions.jsonl.gz'
    core = base.carrier.PARENT/'predictions.jsonl.gz'
    if (prior['freeze'] != sha(STRICT_PATH/'freeze.json') or prior['predictions'] != sha(source)
            or prior['base_predictions'] != sha(core) or native['assets'] != assets
            or native['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime):
        raise ValueError('Original matching cohort, model or read protocol changed')
    old = {tuple(r['key']): r['arms'] for r in base.carrier.load(source)}
    native_rows = {tuple(r['key']): r['arms'] for r in base.carrier.load(core)}
    if old.keys() != roster.keys() or native_rows.keys() != roster.keys():
        raise ValueError('The original development roster changed')
    touched, wanted = [], {}
    for d in dialogues:
        if not d.service.startswith('Flights_'):
            continue
        visible = base.NATIVE.witness.shared.previous.masked(d, len(d.turns)-1)
        start = len(wanted)
        for turn in range(len(d.turns)):
            k = d.cluster, d.service, turn
            if k not in roster:
                continue
            a, b, c = facts(d, visible, turn, roster[k]['addresses'], selection, answer, defer)
            if a != b or a != c:
                wanted[k] = a, b, c
        if len(wanted) > start:
            touched.append(d)
    identities = {(d.cluster, d.service) for d in touched}
    pending = {key: {'history': row['addresses']} for key, row in roster.items() if key[:2] in identities}
    models = base.NATIVE.load_models(data)
    updates = {}
    for frame, _, _, prefix, _, _, d, _ in base.NATIVE.SCREEN.model_records(touched, pending, models.reader, models.calibration):
        key = frame.key
        if key not in wanted:
            continue
        strict, answered, padded = wanted.pop(key)
        visible = base.NATIVE.witness.shared.previous.masked(d, prefix.turn)
        public = replace(prefix, fields=(), reference=())
        history, parent = roster[key]['addresses'], native_rows[key]
        def compile(evidence):
            return base.native_frame(d, visible, public, history, models, runtime, parent, selection, evidence)[0]
        baseline = compile(strict)
        if any(old[key][method] != value for method, value in baseline.items()):
            raise ValueError('The training-screened response table did not reproduce')
        changed = {}
        for name, claim in zip(MODES, (answered, padded), strict=True):
            arms = compile(claim) if claim != strict else baseline
            if any(arm['reads'] != baseline[m]['reads'] for m, arm in arms.items()):
                raise ValueError('The extra flight decoding must keep every original read address')
            changed[name] = arms
        updates[key] = changed
    if pending or wanted:
        raise ValueError('At least one native development prefix was missed')
    return old, updates, roster, dialogues, prior, native


def score(data, output, chosen, answer, defer):
    old, updates, roster, dialogues, prior, native = development(data, chosen[0], chosen[1], answer, defer)
    selection = {}
    for (cluster, service, turn), row in roster.items():
        selection.setdefault(cluster, {})[service, turn] = row['addresses']
    references = base.GATE.scoring.sgd_frames(dialogues, selection)
    if references.keys() != roster.keys():
        raise ValueError('The same native development references are required')
    official = tuple(native['pinned_protocol']['rules']['official']['controls'])
    family = prior['family'] + len(MODES)*(len(GROUPS)*len(base.NOISE.SCENARIOS)*len(CONTROLS)+len(official))
    report, ledger = {}, []
    for channel, (rate, kind) in base.NOISE.SCENARIOS.items():
        points = {}
        for key, former in old.items():
            def point(arm, name):
                return base.NOISE.arm_score(references[key], key, arm, name, rate, kind)['expected']
            original = {name: point(former[name], name) for name in (base.CANDIDATE, base.ARCHIVED, base.EXPLORATORY)}
            prior_controls = [point(former[name], name) for name in official] if channel == 'iid25' else []
            by_method = {}
            for mode in MODES:
                patched = updates.get(key, {}).get(mode, former)
                by_method[mode] = [point(patched[base.CANDIDATE], base.CANDIDATE), original[base.CANDIDATE],
                                   point(patched[base.FIXED], base.FIXED), original[base.ARCHIVED], original[base.EXPLORATORY],
                                   *(point(patched[m], m) for m in base.SHARED.values()), *prior_controls]
            points[key] = by_method
        result = {}
        for mode in MODES:
            groups = {}
            for group in GROUPS:
                keys = [key for key in points if group == 'all' or base.stage.family(key[1]) == group]
                groups[group] = base.carrier.native.contrast(keys, [points[k][mode][:1+len(CONTROLS)] for k in keys],
                                                                CONTROLS, family)
            if channel == 'iid25':
                groups['all_official'] = base.carrier.native.contrast(list(points), [[row[mode][0], *row[mode][1+len(CONTROLS):]]
                                                                                   for row in points.values()], official, family)
            result[mode] = groups
        report[channel] = result
        ledger.append({'channel': channel, 'methods': ['candidate', *CONTROLS, *(official if channel == 'iid25' else ())],
                       'values': [{'key': key, 'points': row} for key, row in points.items()]})
    trace = output/'paired.jsonl.gz'
    proposals = output/'updated-predictions.jsonl.gz'
    DUMP(trace, ledger)
    DUMP(proposals, [{'key': key, 'modes': variants} for key, variants in updates.items()])
    return {'family': family, 'comparisons': report, 'paired': sha(trace), 'updated_predictions': sha(proposals),
            'frames': len(old), 'changed_evidence_frames': len(updates),
            'iid25_verdicts': {mode: {g: dict(Counter(v['verdict'] for v in group['comparisons'].values()))
                                     for g, group in view.items()} for mode, view in report['iid25'].items()}}


def run(data, output, training_only):
    runtime, selected = original.locked_candidate(STRICT_PATH/'freeze.json')
    answer, defer, components = select_extension()
    output.mkdir()
    _, fixed, cuts, *_ = base.STUDY.AUDIT.load_run(data)
    fit = training(data, fixed, cuts, runtime, selected, answer, defer, output)
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'base': sha(STRICT_PATH/'freeze.json'), 'read_budget': 1,
                       'stage': 'training_flight_extension', 'selected': fit['selected'], 'proof': components,
                       'original_selection': asdict(selected), 'training': fit})
    print('Training selected:', fit['selected'], fit['summary'], flush=True)
    if not training_only:
        report = score(data, output, (runtime, selected), answer, defer)
        atomic_json(output/'development.json', {'source': sha(__file__), 'freeze': sha(lock), 'read_budget': 1,
                    'stage': 'archived_sgd_flight_extension', **report})
        print({m: (v['all']['candidate_pct'], v['Flights']['candidate_pct'])
               for m, v in report['comparisons']['iid25'].items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'output'):
        cli.add_argument('--'+key, required=True, type=Path)
    cli.add_argument('--training-only', action='store_true')
    args = cli.parse_args()
    run(args.data, args.output, args.training_only)
