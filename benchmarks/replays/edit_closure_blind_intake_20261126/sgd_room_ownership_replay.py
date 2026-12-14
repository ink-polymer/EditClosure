"""Screen hotel room ownership on train and replay the fixed one-read dev menu."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

from benchmarks import edit_closure_sgd_room_ownership as policy
from experiments.io import atomic_json, sha
from . import sgd_party_scope_replay as party


ROOT, STUDY, REPLAY, GATE = party.ROOT, party.STUDY, party.REPLAY, party.GATE
NATIVE, UPDATES, NOISE = party.NATIVE, party.UPDATES, party.NOISE
PARENT = ROOT / 'sgd-party-scope-20261201'
BASE, CANDIDATE, MODES = party.BASE, party.CANDIDATE, policy.MODES
REFERENCE = 'with_party_scope'
CONTROLS = REFERENCE, *UPDATES.PEERS


def checked(dialogue, visible, turn, history):
    visible_edits = policy.proposals(visible, turn, history)
    if visible_edits != policy.proposals(dialogue, turn, history):
        raise ValueError('Room ownership used a hidden label, payload or future turn')
    return visible_edits


def training(data, fixed, runtime, cuts, output):
    previous = party.previous
    source, stamp = previous.archive.load(previous.TRAIN_SOURCE, 'training')
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input('training')
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old = source.pop(key)
        history = old['history']
        if history != [[i, a[0]] for i, a in prefix.anchors]:
            raise ValueError('The original training read menu changed')
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        edits = checked(dialogue, visible, prefix.turn, history)
        scores, cues = dict.fromkeys((BASE, *MODES), old['scores'][BASE]), {}
        if any(edits.values()):
            public = replace(prefix, fields=(), reference=())
            scores, cues = previous.train_frame(dialogue, public, visible, runtime, fixed, anchors[key],
                                                composed[key], old, edits)
        rows.append({'key': key, 'history': history, 'choices': dict.fromkeys(scores, old['choices'][BASE]),
                     'scores': scores, 'claims': cues, 'endpoints': 0, 'peers': old['peers']})
    if source:
        raise ValueError('The original training roster changed')

    def summarize(group):
        return {m: {**REPLAY.parent.effects(group, m), 'claims': sum(m in r['claims'] for r in group),
                    'matching_claims': sum(r['claims'].get(m, False) for r in group)} for m in MODES}

    summary, folds = summarize(rows), []
    for fold in cuts['folds']:
        view = [r for r in rows if r['key'][1] in fold['services']]
        if len(view) != fold['original_frames']:
            raise ValueError('An original service fold changed')
        folds.append(summarize(view))
    passing = [m for m, s in summary.items() if s['clean_repairs'] and not s['all_address_clean_regressions']
               and s['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    winner = max(passing, key=lambda m: (summary[m]['delta_pp']['iid25'], -MODES.index(m)), default=None)
    trace = output / 'training.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    atomic_json(output / 'freeze.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'training_parent': stamp, 'trace': sha(trace), 'summary': summary, 'folds': folds,
        'selected': winner, 'admitted': passing})
    return winner


def development(data, runtime):
    previous = party.previous
    receipt = GATE.intake.read(PARENT / 'development.json')
    trace = PARENT / 'predictions.jsonl.gz'
    if receipt['predictions'] != sha(trace):
        raise ValueError('The prior restaurant replay changed')
    roster, dialogues, assets = previous.native.menu(data)
    original = GATE.intake.read(previous.PARENT / 'development.json')
    if original['assets'] != assets or original['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime:
        raise ValueError('The original data or native decoder changed')
    frozen = {tuple(r['key']): {**r['original'], **r['updates'].get('partial_recap', {})}
              for r in previous.load(trace)}
    if frozen.keys() != roster.keys():
        raise ValueError('The archived labels and predictions disagree on their frame roster')
    claims, touched = {}, []
    for dialogue in dialogues:
        if not dialogue.service.startswith('Hotels_'):
            continue
        visible = NATIVE.witness.shared.previous.masked(dialogue, len(dialogue.turns)-1)
        entries = {}
        for turn in range(len(dialogue.turns)):
            key = dialogue.cluster, dialogue.service, turn
            if key in roster:
                edits = checked(dialogue, visible, turn, roster[key]['addresses'])
                if any(edits.values()):
                    entries[key] = edits
        if entries:
            claims.update(entries)
            touched.append(dialogue)
    models = NATIVE.load_models(data)
    wanted = {(d.cluster, d.service) for d in touched}
    pending = {k: {'history': v['addresses']} for k, v in roster.items() if k[:2] in wanted}
    revised = {}
    for frame, _, _, prefix, _, _, dialogue, _ in NATIVE.SCREEN.model_records(
            touched, pending, models.reader, models.calibration):
        key = frame.key
        if key in claims:
            visible = NATIVE.witness.shared.previous.masked(dialogue, prefix.turn)
            history = roster[key]['addresses']
            edits = checked(dialogue, visible, prefix.turn, history)
            if edits != claims[key]:
                raise ValueError('The native prefix changed the room ownership claim')
            revised[key] = party.compile_party(dialogue, prefix, visible, history, frozen[key], edits, runtime, models)
    if pending or revised.keys() != claims.keys():
        raise ValueError('A room ownership claim was omitted from replay')
    rows = [{'key': k, 'original': fs, 'updates': revised.get(k, {}),
             'claims': {m: {'source': es[0].source, 'stamp': es[0].stamp, 'slot': es[0].slot, 'value': es[0].value}
                        for m, es in claims.get(k, {}).items() if es}} for k, fs in frozen.items()]
    return roster, dialogues, rows, sha(trace), receipt['family']


def score(rows, roster, dialogues, family):
    selection = {}
    for (key, service, turn), r in roster.items():
        selection.setdefault(key, {})[service, turn] = r['addresses']
    references = GATE.scoring.sgd_frames(dialogues, selection)
    if references.keys() != roster.keys():
        raise ValueError('The original formal scorer and native menu disagree')
    methods = CANDIDATE, *CONTROLS
    groups = {'all': rows, 'hotels': [r for r in rows if r['key'][1].startswith('Hotels_')]}
    output = {group: {m: {} for m in MODES} for group in groups}
    ledger = []
    for mode in MODES:
        for channel, (rate, kind) in NOISE.SCENARIOS.items():
            values = {}
            for row in rows:
                key, old = tuple(row['key']), row['original']
                arms = {**old, **row['updates'].get(mode, {}), REFERENCE: old[CANDIDATE]}
                values[key] = [NOISE.arm_score(references[key], key, arms[m], m, rate, kind)['expected'] for m in methods]
            for group, subset in groups.items():
                keys = [tuple(row['key']) for row in subset]
                output[group][mode][channel] = party.previous.native.contrast(
                    keys, [values[k] for k in keys], CONTROLS, family)
            ledger.append({'mode': mode, 'channel': channel, 'methods': methods,
                           'values': [{'key': k, 'points': v} for k, v in values.items()]})
    return output, ledger


def run(data, output, *, training_only=False):
    runtime = GATE.pinned_protocol(sgd_candidate=UPDATES.OFFER_BINDING_MODE)['sgd_prediction']['quantity_revision']
    _, fixed, cuts, _, _, _ = STUDY.AUDIT.load_run(data)
    output.mkdir()
    selected = training(data, fixed, runtime, cuts, output)
    print('Training screen selected', selected, flush=True)
    if training_only:
        return
    roster, dialogues, predictions, parent, prior_family = development(data, runtime)
    trace = output / 'predictions.jsonl.gz'
    STUDY.ORIG.dump(trace, predictions)
    family = prior_family + 2 * len(MODES) * len(NOISE.SCENARIOS) * len(CONTROLS)
    results, scores = score(predictions, roster, dialogues, family)
    paid = output / 'paired.jsonl.gz'
    STUDY.ORIG.dump(paid, scores)
    atomic_json(output / 'development.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'stage': 'archived_multi_service_development', 'freeze': sha(output / 'freeze.json'), 'selected': selected,
        'parent_predictions': parent, 'predictions': sha(trace), 'paired_trace': sha(paid), 'comparisons': results,
        'family': family, 'claims': {m: [r['key'] for r in predictions if m in r['claims']] for m in MODES}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--training-only', action='store_true')
    args = parser.parse_args()
    run(args.data, args.output, training_only=args.training_only)
