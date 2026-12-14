"""Screen carrier handoff grounding and transport it to native multi-service dev."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_carrier_handoff as policy
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_multiservice_cabin_replay as native
from . import sgd_pet_search_replay as archive
from . import sgd_public_role_ablation_replay as prior
from .verify_sgd_scoped_revisions import load


ROOT, STUDY, REPLAY = prior.ROOT, prior.STUDY, prior.REPLAY
GATE, NATIVE, UPDATES, NOISE = native.gate, native.NATIVE, native.UPDATES, native.NOISE
PARENT, TRAIN_SOURCE = ROOT/'sgd-multiservice-cabin-20261201', ROOT/'sgd-public-role-ablation-20261201'
BASE = prior.BASE
MODES = policy.MODES
CANDIDATE, REFERENCE = GATE.CANDIDATE, native.REFERENCE


def revise(anchor, grid, original, paid, protected, edits):
    if not edits:
        return original
    edit, = edits
    revised = apply(anchor, original, grid, paid, protected, edits)
    changed = grid[original] != grid[revised]
    if (changed[:, paid].any() or (changed.sum(axis=1) != changed[:, edit.slot]).any()
            or ((grid[anchor] != grid[revised]).sum(axis=1) > 2).any()
            or any(np.any(changed[:, i] & (grid[revised][:, i] != value)) for i, value in protected.items())):
        raise ValueError('Carrier handoff exceeded the original closed single-read update')
    return revised


def train_frame(dialogue, prefix, visible, runtime, fixed, anchors, composed, row, claims):
    history = row['history']
    chosen, panels = REPLAY.parent.response_tables(visible, prefix, fixed, runtime, history)
    if chosen != row['choices'][BASE]:
        raise ValueError('The frozen training selector changed')
    dims = tuple(map(len, visible.domains))
    grid = state_grid(dims)
    old = [np.ravel_multi_index(states.T, dims) for states in panels]
    anchor = [np.asarray(anchors['decoded'][str(i)][STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    tables = {name: [revise(a, grid, b, paid, protected, edits)
                     for a, b, (paid, _) in zip(anchor, old, history, strict=True)]
              for name, edits in {BASE: (), **claims}.items()}
    gold, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    target = np.ravel_multi_index(gold, dims)
    scores = {name: [STUDY.ORIG.score(panel, target, y-2) for panel, y in zip(table, actual, strict=True)]
              for name, table in tables.items()}
    if scores[BASE] != row['scores'][BASE]:
        raise ValueError('The regenerated training response tables disagree with the frozen scores')
    return scores, {name: bool(gold[edits[0].slot] == edits[0].value) for name, edits in claims.items() if edits}


def checked_claims(dialogue, visible, turn, menu):
    edits = policy.proposals(visible, turn, menu)
    if edits != policy.proposals(dialogue, turn, menu):
        raise ValueError('A carrier handoff used masked history or future turns')
    return edits


def training(data, fixed, runtime, cuts, output):
    source, digest = archive.load(TRAIN_SOURCE, 'training')
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input('training')
    train = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = source.pop(key)
        if row['history'] != [[slot, entry[0]] for slot, entry in prefix.anchors]:
            raise ValueError('The training legal read menu changed')
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        claims = checked_claims(dialogue, visible, prefix.turn, row['history'])
        payoff, supports = dict.fromkeys((BASE, *MODES), row['scores'][BASE]), {}
        if any(claims.values()):
            public = replace(prefix, fields=(), reference=())
            # Train_frame receives the masked prefix when compiling response branches.
            payoff, supports = train_frame(dialogue, public, visible, runtime, fixed, anchors[key], composed[key],
                                            row, claims)
        train.append({'key': key, 'history': row['history'], 'scores': payoff, 'supports': supports,
                      'choices': dict.fromkeys(payoff, row['choices'][BASE]), 'endpoints': 0, 'peers': row['peers']})
    if source:
        raise ValueError('The fixed training roster changed')

    def summarize(rows):
        return {m: {**REPLAY.parent.effects(rows, m), 'claims': sum(m in r['supports'] for r in rows),
                    'correct_claims': sum(r['supports'].get(m, False) for r in rows)} for m in MODES}

    summary, folds = summarize(train), []
    for fold in cuts['folds']:
        records = [r for r in train if r['key'][1] in fold['services']]
        if len(records) != fold['original_frames']:
            raise ValueError('A training fold changed')
        folds.append(summarize(records))
    admitted = [m for m, s in summary.items() if s['clean_repairs'] and not s['all_address_clean_regressions']
                and s['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    selected = max(admitted, key=lambda m: (summary[m]['delta_pp']['iid25'], -MODES.index(m)), default=None)
    ledger = output/'training.jsonl.gz'
    STUDY.ORIG.dump(ledger, train)
    atomic_json(output/'freeze.json', {'source': sha(__file__), 'rule': sha(policy.__file__), 'read_budget': 1,
        'source_training': digest, 'trace': sha(ledger), 'summary': summary, 'folds': folds, 'admitted': admitted,
        'selected': selected})
    return selected


def public_panels(d, prefix, method_arms, visible, history, claims, models, runtime):
    plan, grid, *_ = UPDATES.COMPOSITION.public(visible, prefix, models.request, None)
    if plan['history'] != history:
        raise ValueError('The native response menu changed')
    methods = CANDIDATE, *UPDATES.PEERS
    addresses = {m: history.index(method_arms[m]['reads'][0]) for m in methods}
    anchors, _ = UPDATES.unread.compile_tables(visible, {**plan, 'anchors': addresses}, prefix.turn)
    protected = plan['carrier'] | plan['preference']
    dims = tuple(map(len, d.domains))
    result = {m: {} for m in MODES}
    for name, q in addresses.items():
        paid, stamp = history[q]
        original = np.full(dims[paid]-2, -1, dtype=np.intp)
        for b in method_arms[name]['branches']:
            for response in b['responses']:
                if original[response-2] >= 0:
                    raise ValueError('A frozen response appeared multiple times')
                original[response-2] = np.ravel_multi_index(b['state'], dims)
        if (original < 0).any():
            raise ValueError('A frozen response was omitted')
        before = np.asarray(anchors[q][runtime['unread_mode']])
        for m, edits in claims.items():
            if edits:
                updated = revise(before, grid, original, paid, protected, edits)
                result[m][name] = NATIVE.pack((paid, stamp), grid[updated])
    return result


def development(data, runtime, output):
    report = GATE.intake.read(PARENT/'development.json')
    trace = PARENT/'predictions.jsonl.gz'
    if sha(trace) != report['predictions'] or report['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime:
        raise ValueError('The verified native comparator run changed')
    roster, dialogues, assets = native.menu(data)
    if assets != report['assets']:
        raise ValueError('The native multi-service inputs changed')
    frozen = {tuple(row['key']): row['arms'] for row in load(trace)}
    if frozen.keys() != roster.keys():
        raise ValueError('The previous native comparator omitted development cases')
    claims, touched = {}, []
    for d in dialogues:
        if not d.service.startswith('Flights_'):
            continue
        visible = NATIVE.witness.shared.previous.masked(d, len(d.turns)-1)
        start = len(claims)
        for t in range(len(d.turns)):
            key = d.cluster, d.service, t
            if key in roster:
                proposed = checked_claims(d, visible, t, roster[key]['addresses'])
                if any(proposed.values()):
                    claims[key] = proposed
        if len(claims) > start:
            touched.append(d)
    models = NATIVE.load_models(data)
    names = {(d.cluster, d.service) for d in touched}
    pending = {k: {'history': v['addresses']} for k, v in roster.items() if k[:2] in names}
    edited = {}
    for frame, _, _, prefix, _, _, d, _ in NATIVE.SCREEN.model_records(touched, pending, models.reader, models.calibration):
        key = frame.key
        if key in claims:
            visible = NATIVE.witness.shared.previous.masked(d, prefix.turn)
            history = roster[key]['addresses']
            edits = checked_claims(d, visible, prefix.turn, history)
            if edits != claims[key]:
                raise ValueError('The carrier proposal changed when constructing a native prefix')
            edited[key] = public_panels(d, prefix, frozen[key], visible, history, edits, models, runtime)
    if pending or edited.keys() != claims.keys():
        raise ValueError('Some development edits did not rebuild')
    records = [{'key': key, 'frozen': arms, 'proposals': edited.get(key, {})} for key, arms in frozen.items()]
    ledger = output/'predictions.jsonl.gz'
    STUDY.ORIG.dump(ledger, records)
    return report, roster, dialogues, records, sha(ledger)


def evaluate(roster, dialogues, records, family):
    selected = {}
    for (key, service, t), r in roster.items():
        selected.setdefault(key, {})[service, t] = r['addresses']
    refs = GATE.scoring.sgd_frames(dialogues, selected)
    if refs.keys() != roster.keys():
        raise ValueError('The scoring references do not cover the frozen development roster')
    methods = CANDIDATE, REFERENCE, *UPDATES.PEERS
    reports = {group: {m: {} for m in MODES} for group in ('all', 'flights')}
    trace = []
    for channel, (rate, kind) in NOISE.SCENARIOS.items():
        for m in MODES:
            packet = []
            for row in records:
                key = tuple(row['key'])
                old = row['frozen']
                arms = {**old, **row['proposals'].get(m, {}), REFERENCE: old[CANDIDATE]}
                if any(arms[name]['reads'][0] not in roster[key]['addresses'] for name in methods):
                    raise ValueError('A development method did not use a legal historical read')
                vals = [NOISE.arm_score(refs[key], key, arms[name], name, rate, kind)['expected'] for name in methods]
                packet.append({'key': key, 'values': vals})
            for group in reports:
                subset = [r for r in packet if group == 'all' or r['key'][1].startswith('Flights_')]
                reports[group][m][channel] = native.contrast([r['key'] for r in subset],
                    [r['values'] for r in subset], methods[1:], family)
            trace.append({'mode': m, 'channel': channel, 'methods': methods, 'records': packet})
    return reports, trace


def run(data, output):
    protocol = GATE.pinned_protocol(sgd_candidate=UPDATES.OFFER_BINDING_MODE)
    runtime = protocol['sgd_prediction']['quantity_revision']
    _, fixed, cuts, _, _, _ = STUDY.AUDIT.load_run(data)
    output.mkdir()
    selected = training(data, fixed, runtime, cuts, output)
    print('Training selected', selected, flush=True)
    previous, roster, dialogues, records, prediction_sha = development(data, runtime, output)
    family = previous['family']+2*len(MODES)*len(NOISE.SCENARIOS)*(1+len(UPDATES.PEERS))
    summary, trace = evaluate(roster, dialogues, records, family)
    ledger = output/'paired.jsonl.gz'
    STUDY.ORIG.dump(ledger, trace)
    atomic_json(output/'development.json', {'source': sha(__file__), 'rule': sha(policy.__file__), 'read_budget': 1,
        'stage': 'archived_multi_service_development', 'freeze': sha(output/'freeze.json'), 'selected': selected,
        'parent': sha(PARENT/'development.json'), 'family': family, 'predictions': prediction_sha,
        'trace': sha(ledger), 'comparisons': summary,
        'carrier_claims': {m: [r['key'] for r in records if r['proposals'].get(m)] for m in MODES}})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
