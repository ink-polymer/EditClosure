"""Screen party ownership on train and replay shared single-read multi-service dev."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_party_scope as policy
from experiments.io import atomic_json, sha
from . import sgd_carrier_handoff_replay as previous


ROOT, STUDY, REPLAY, GATE = previous.ROOT, previous.STUDY, previous.REPLAY, previous.GATE
NATIVE, UPDATES, NOISE = previous.NATIVE, previous.UPDATES, previous.NOISE
PARENT = ROOT/'sgd-carrier-handoff-20261201'
FRONTIER = ROOT/'sgd-multiservice-address-oracle-20261201'
BASE, CANDIDATE, MODES = previous.BASE, previous.CANDIDATE, policy.MODES
REFERENCE = 'with_carrier_handoff'
CONTROLS = (REFERENCE, *UPDATES.PEERS)


def checked(dialogue, visible, turn, history):
    claims = policy.proposals(visible, turn, history)
    if claims != policy.proposals(dialogue, turn, history):
        raise ValueError('A party-size edit depended on a hidden label, payload or future turn')
    return claims


def training(data, fixed, runtime, cuts, output):
    source, stamp = previous.archive.load(previous.TRAIN_SOURCE, 'training')
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input('training')
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old = source.pop(key)
        history = old['history']
        if history != [[i, a[0]] for i, a in prefix.anchors]:
            raise ValueError('The training legal addresses changed')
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
        raise ValueError('The frozen training roster was not fully reconstructed')

    def summarize(group):
        return {m: {**REPLAY.parent.effects(group, m), 'claims': sum(m in r['claims'] for r in group),
                    'matching_claims': sum(r['claims'].get(m, False) for r in group)} for m in MODES}

    summary = summarize(rows)
    folds = []
    for fold in cuts['folds']:
        view = [r for r in rows if r['key'][1] in fold['services']]
        if len(view) != fold['original_frames']:
            raise ValueError('An original service fold changed')
        folds.append(summarize(view))
    passing = [m for m, s in summary.items() if s['clean_repairs'] and not s['all_address_clean_regressions']
               and s['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    winner = max(passing, key=lambda m: (summary[m]['delta_pp']['iid25'], -MODES.index(m)), default=None)
    trace = output/'training.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    atomic_json(output/'freeze.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'training_parent': stamp, 'trace': sha(trace), 'summary': summary, 'folds': folds,
        'selected': winner, 'admitted': passing})
    return winner


def compile_party(dialogue, prefix, visible, history, original, edits, runtime, models):
    plan, grid, *_ = UPDATES.COMPOSITION.public(visible, prefix, models.request, None)
    if plan['history'] != history:
        raise ValueError('The raw decoder changed the legal read menu')
    protected = plan['carrier'] | plan['preference']
    addresses = {name: history.index(original[name]['reads'][0]) for name in (CANDIDATE, *UPDATES.PEERS)}
    original_anchors, _ = UPDATES.unread.compile_tables(visible, {**plan, 'anchors': addresses}, prefix.turn)
    dims = tuple(map(len, dialogue.domains))
    panels = {m: {} for m, claims in edits.items() if claims}
    for name, q in addresses.items():
        paid, stamp = history[q]
        base = {}
        for branch in original[name]['branches']:
            for y in branch['responses']:
                if y in base:
                    raise ValueError('A frozen branch emitted a duplicate value')
                base[y] = np.ravel_multi_index(branch['state'], dims)
        alphabet = range(2, len(dialogue.domains[paid]))
        if set(base) != set(alphabet):
            raise ValueError('The frozen table omitted a possible response')
        before = np.asarray(original_anchors[q][runtime['unread_mode']])
        unedited = np.asarray([base[y] for y in alphabet])
        for m, panel in panels.items():
            result = previous.revise(before, grid, unedited, paid, protected, edits[m])
            panel[name] = NATIVE.pack((paid, stamp), grid[result])
    return panels


def development(data, runtime):
    base = GATE.intake.read(PARENT/'development.json')
    trace = PARENT/'predictions.jsonl.gz'
    if base['predictions'] != sha(trace):
        raise ValueError('The prior carrier replay changed')
    roster, dialogues, assets = previous.native.menu(data)
    original = GATE.intake.read(previous.PARENT/'development.json')
    if original['assets'] != assets or original['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime:
        raise ValueError('The frozen data or native decoder changed')
    frozen = {tuple(r['key']): {**r['frozen'], **r['proposals'].get(previous.MODES[-1], {})}
              for r in previous.load(trace)}
    if frozen.keys() != roster.keys():
        raise ValueError('The archived labels and predictions have different rosters')
    claims, touched = {}, []
    for d in dialogues:
        if not d.service.startswith('Restaurants_'):
            continue
        visible = NATIVE.witness.shared.previous.masked(d, len(d.turns)-1)
        entries = {}
        for t in range(len(d.turns)):
            key = d.cluster, d.service, t
            if key in roster:
                proposal = checked(d, visible, t, roster[key]['addresses'])
                if any(proposal.values()):
                    entries[key] = proposal
        if entries:
            claims.update(entries)
            touched.append(d)
    models = NATIVE.load_models(data)
    wanted = {(d.cluster, d.service) for d in touched}
    pending = {k: {'history': v['addresses']} for k, v in roster.items() if k[:2] in wanted}
    revised = {}
    for frame, _, _, prefix, _, _, d, _ in NATIVE.SCREEN.model_records(touched, pending, models.reader, models.calibration):
        key = frame.key
        if key not in claims:
            continue
        visible = NATIVE.witness.shared.previous.masked(d, prefix.turn)
        history = roster[key]['addresses']
        edits = checked(d, visible, prefix.turn, history)
        if edits != claims[key]:
            raise ValueError('The compiled native prefix changed the party-size claim')
        revised[key] = compile_party(d, prefix, visible, history, frozen[key], edits, runtime, models)
    if pending or revised.keys() != claims.keys():
        raise ValueError('A party-size edit was omitted during native replay')
    rows = [{'key': k, 'original': fs, 'updates': revised.get(k, {}),
             'claims': {m: {'source': es[0].source, 'stamp': es[0].stamp, 'slot': es[0].slot, 'value': es[0].value}
                        for m, es in claims.get(k, {}).items() if es}} for k, fs in frozen.items()]
    return roster, dialogues, rows, sha(trace)


def score(rows, roster, dialogues, family):
    selection = {}
    for (key, service, turn), r in roster.items():
        selection.setdefault(key, {})[service, turn] = r['addresses']
    references = GATE.scoring.sgd_frames(dialogues, selection)
    if references.keys() != roster.keys():
        raise ValueError('The original formal scorer and the native development menu disagreed')
    methods = CANDIDATE, *CONTROLS
    groups = {'all': rows, 'restaurants': [r for r in rows if r['key'][1].startswith('Restaurants_')]}
    output = {g: {m: {} for m in MODES} for g in groups}
    ledger = []
    for mode in MODES:
        for channel, (rate, kind) in NOISE.SCENARIOS.items():
            values = {}
            for row in rows:
                key = tuple(row['key'])
                old = row['original']
                arms = {**old, **row['updates'].get(mode, {}), REFERENCE: old[CANDIDATE]}
                values[key] = [NOISE.arm_score(references[key], key, arms[m], m, rate, kind)['expected'] for m in methods]
            for group, subset in groups.items():
                keys = [tuple(row['key']) for row in subset]
                output[group][mode][channel] = previous.native.contrast(keys, [values[k] for k in keys], CONTROLS, family)
            ledger.append({'mode': mode, 'channel': channel, 'methods': methods,
                           'values': [{'key': k, 'points': v} for k, v in values.items()]})
    return output, ledger


def run(data, output):
    protocol = GATE.pinned_protocol(sgd_candidate=UPDATES.OFFER_BINDING_MODE)
    runtime = protocol['sgd_prediction']['quantity_revision']
    _, fixed, cuts, _, _, _ = STUDY.AUDIT.load_run(data)
    output.mkdir()
    selected = training(data, fixed, runtime, cuts, output)
    print('Training screen selected', selected, flush=True)
    roster, dialogues, predictions, parent = development(data, runtime)
    trace = output/'predictions.jsonl.gz'
    STUDY.ORIG.dump(trace, predictions)
    family = GATE.intake.read(FRONTIER/'development.json')['family']+2*len(MODES)*len(NOISE.SCENARIOS)*len(CONTROLS)
    results, scores = score(predictions, roster, dialogues, family)
    paid = output/'paired.jsonl.gz'
    STUDY.ORIG.dump(paid, scores)
    atomic_json(output/'development.json', {'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
        'stage': 'archived_multi_service_development', 'freeze': sha(output/'freeze.json'), 'selected': selected,
        'parent_predictions': parent, 'predictions': sha(trace), 'paired_trace': sha(paid), 'comparisons': results,
        'family': family, 'claims': {m: [r['key'] for r in predictions if m in r['claims']] for m in MODES}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
