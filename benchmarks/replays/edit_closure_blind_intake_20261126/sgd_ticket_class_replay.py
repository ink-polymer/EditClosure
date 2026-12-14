"""Replay ticket-class continuity with shared closed updates and one historical read."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_public_receipt_route as routing
from benchmarks import edit_closure_sgd_ticket_class as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_joint_evidence_replay as joint


ROOT, STUDY, REPLAY, BASE, PEERS, CHANNELS = joint.ROOT, joint.STUDY, joint.REPLAY, joint.BASE, joint.PEERS, joint.CHANNELS
MODES = (*policy.MODES, 'guarded_routing')


def replay_claims(visible, prefix, dialogue, row, original, composed, fixed, runtime, edits, archived_scores):
    public = replace(prefix, fields=(), reference=())
    history = row['history']
    q, table = REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
    if q != row['choices'][BASE]:
        raise ValueError('The original single-read selection changed')
    dims = tuple(map(len, dialogue.domains))
    grid = state_grid(dims)
    anchor = [np.asarray(original['decoded'][str(i)][STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    current = [np.ravel_multi_index(states.T, dims) for states in table]
    choices = dict.fromkeys((BASE, *MODES), q)
    decoded = {BASE: current}
    for name, claims in edits.items():
        decoded[name], terminal = joint.repaired_tables(current, anchor, grid, history, protected, claims)
        if name == 'carry_subtype':
            decoded['guarded_routing'] = decoded[name]
            margin = runtime['booking_receipt_route']['margin']
            choices['guarded_routing'] = routing.choose(decoded[name], grid, history, q, terminal, {}, margin)['uniform_and_rotation']
    # The actual historical reply and reference are needed only for scoring.
    target, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    gold = np.ravel_multi_index(target, dims)
    scores = {name: [STUDY.ORIG.score(states, gold, value-2)
                     for states, value in zip(panel, actual, strict=True)] for name, panel in decoded.items()}
    if scores[BASE] != archived_scores:
        raise ValueError(f'The original response scores changed at {row["key"]}')
    return choices, scores, {name: [e.value == target[e.slot] for e in claims] for name, claims in edits.items()}


def sweep(data, phase, roster, fixed, runtime, frontier):
    split, _, (_, original, composed) = STUDY.SCOPE.read_input(phase)
    pending = {tuple(row['key']): row for row in roster}
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = pending.pop(key)
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        history = row['history']
        if history != [[i, anchor[0]] for i, anchor in prefix.anchors]:
            raise ValueError(f'The legal read menu changed at {key}')
        baseline = [entry['scores'] for entry in frontier[key]['addresses']] if frontier else row['scores'][BASE]
        edits = policy.proposals(visible, prefix.turn)
        if edits != policy.proposals(dialogue, prefix.turn):
            raise ValueError('A ticket preference used hidden API payloads or future turns')
        choices = dict.fromkeys((BASE, *MODES), row['choices'][BASE])
        scores, claims = dict.fromkeys((BASE, *MODES), baseline), {}
        if any(edits.values()):
            choices, scores, claims = replay_claims(visible, prefix, dialogue, row, original[key], composed[key],
                                                    fixed, runtime, edits, baseline)
        rows.append({'key': row['key'], 'history': history, 'choices': choices, 'scores': scores,
                     'peers': row.get('matched', {}), 'claims': claims, 'endpoints': 0})
    if pending or len(rows) != len(roster):
        raise ValueError('The frozen SGD frame roster changed')
    return rows


def summarize(rows):
    counts = {}
    for mode in MODES:
        cue = 'carry_subtype' if mode == 'guarded_routing' else mode
        claims = [hit for row in rows for hit in row['claims'].get(cue, ())]
        counts[mode] = {**REPLAY.parent.effects(rows, mode), 'claims': len(claims),
                        'claims_matching_reference': sum(claims),
                        'newly_reachable': sum(not any(x[0] for x in row['scores'][BASE])
                                               and any(x[0] for x in row['scores'][mode]) for row in rows)}
    return counts


def run(data, output):
    gate = joint.budget.gate
    protocol = gate.pinned_protocol(sgd_candidate='offer_binding')['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, dev_digest = STUDY.AUDIT.load_run(data)
    roster, source = REPLAY.training_roster(protocol)
    rows = sweep(data, 'training', roster, fixed, runtime, {})
    panels = [[row for row in rows if row['key'][1] in fold['services']] for fold in cuts['folds']]
    if any(len(panel) != fold['original_frames'] for panel, fold in zip(panels, cuts['folds'], strict=True)):
        raise ValueError('The training service folds changed')
    stats, folds = summarize(rows), [summarize(panel) for panel in panels]
    admitted = [m for m, s in stats.items() if s['clean_repairs'] and not s['all_address_clean_regressions']
                and s['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    selection = max(admitted, key=lambda m: stats[m]['delta_pp']['iid25'], default=None)
    output.mkdir()
    trace, freeze = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(trace, rows)
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(policy.__file__), 'reader_assets': assets,
                         'original_training_roster': source, 'trace': sha(trace), 'read_budget': 1,
                         'admitted': admitted, 'selected': selection, 'summary': stats, 'folds': folds})
    print('Training selected', selection, flush=True)
    roster, _, dev_source = REPLAY.development_roster(runtime)
    frontier = STUDY.AUDIT.read(joint.budget.FRONTIER)
    if (frontier['parent'] != dev_source
            or STUDY.AUDIT.read(joint.budget.VERIFY)['frontier'] != sha(joint.budget.FRONTIER)):
        raise ValueError('The archived all-address audit changed')
    dev = sweep(data, 'development', roster, fixed, runtime, {tuple(row['key']): row for row in frontier['records']})
    groups = {'all': dev, 'unseen_services': [row for row in dev if row['key'][1] not in cuts['seen_services']]}
    family = STUDY.AUDIT.read(ROOT/'sgd-same-address-replan-20261201'/'development.json')['family']
    family += len(groups)*len(MODES)*len(CHANNELS)*(1+len(PEERS))
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, dev)
    atomic_json(output/'development.json', {'stage': 'previously_used_development', 'freeze': sha(freeze),
                  'trace': sha(trace), 'original_development': dev_digest, 'read_budget': 1, 'family': family,
                  'selected': selection, 'views': {key: summarize(group) for key, group in groups.items()},
                  'comparisons': {key: {mode: joint.compare(group, mode, family) for mode in MODES}
                                  for key, group in groups.items()}})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for field in ('data', 'output'):
        cli.add_argument('--'+field, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
