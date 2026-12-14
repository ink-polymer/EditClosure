"""Combine public SGD repair cues and compare selectors using the same response table."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_argument_ownership as ownership
from benchmarks import edit_closure_sgd_boolean_requests as boolean
from benchmarks import edit_closure_sgd_cabin_route_reset as cabin
from benchmarks import edit_closure_sgd_itinerary_carrier as carrier
from benchmarks import edit_closure_sgd_offer_binding as offer
from benchmarks import edit_closure_sgd_public_receipt_route as routing
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import audit_sgd_joint_repair_budget as budget
from . import sgd_price_release_route_replay as release


ROOT, STUDY, BASE, PEERS, CHANNELS = release.ROOT, release.STUDY, release.BASE, release.PEERS, release.CHANNELS
REPLAY = release.replay
FIXED = ('direct', 'extended_carrier')
ROUTED = {m: m+'_routed' for m in FIXED}
ARMS = (*FIXED, *ROUTED.values())
WITNESS = budget.FRONTIER.with_name('joint-repair-budget-20261130.json')


def claims(dialogue, public, history):
    turn = public.turn
    core = (*boolean.proposals(dialogue, turn, public.posterior)['current_request'],
            *ownership.proposals(dialogue, turn)['both'], *cabin.proposals(dialogue, turn)['new_route'])
    price, _ = release.release_evidence(dialogue, turn, history)
    if price is not None:
        core = (*core, price)
    extra = (*offer.proposals(dialogue, turn, history)['offer_close'],
             *carrier.proposals(dialogue, turn, history)['combined'])
    return {FIXED[0]: core, FIXED[1]: (*core, *extra)}


def repaired_tables(current, anchor, grid, history, protected, edits):
    tables, effective = [], set()
    for before, original, (paid, _) in zip(anchor, current, history, strict=True):
        updated = apply(before, original, grid, paid, protected, edits)
        difference = grid[updated] != grid[original]
        changed = set(np.flatnonzero(difference.any(axis=0)))
        if (paid in changed or not changed <= {e.slot for e in edits} or (difference.sum(axis=1) > 1).any()
                or ((grid[updated] != grid[before]).sum(axis=1) > 2).any()):
            raise ValueError('One shared response table violated the closed update budget')
        tables.append(updated)
        effective.update(changed)
    possible = {slot: {e.value for e in edits if e.slot == slot} for slot in sorted(effective)}
    terminal = {slot: next(iter(values)) for slot, values in possible.items() if len(values) == 1}
    return tables, terminal


def uniform_oracle(row, frontier, states, target, actual):
    """Give the same single-slot old-to-new write to all eligible responses."""
    if frontier['indices'] != {'candidate': row['choices'][BASE], **row['matched']}:
        raise ValueError('The counterfactual menu or peer address changed')
    truth = np.asarray(target)
    clean = [state[value-2] for state, value in zip(states, actual, strict=True)]
    old = [bool(np.array_equal(value, truth)) for value in clean]
    peers = [row['matched'][arm] for arm in PEERS]
    if old != [a['correct_under']['frozen'] for a in frontier['addresses']]:
        raise ValueError('Clean scores changed in the frozen frontier')
    if any(old):
        # New correct responses cannot improve the candidate's one-frame score.
        return [sum(1 << j for j, q in enumerate(peers) if not old[q])]
    groups = defaultdict(set)
    for q, (before, evidence) in enumerate(zip(clean, frontier['addresses'], strict=True)):
        if not evidence['correct_under']['reader_or_surface_one_write']:
            continue
        wrong = np.flatnonzero(before != truth)
        if len(wrong) != 1:
            raise ValueError('The shared oracle has an invalid single-slot response')
        slot = int(wrong[0])
        groups[slot, int(before[slot])].add(q)
    return sorted({0, *(sum(1 << j for j, q in enumerate(peers) if q not in available)
                        for available in groups.values())})


def score_frame(dialogue, visible, public, prefix, row, anchors, composed, fixed, runtime, proposals, frontier):
    history = row['history']
    incumbent, states = REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
    if incumbent != row['choices'][BASE] or history != [[i, meta[0]] for i, meta in public.anchors]:
        raise ValueError('The original per-frame selection or legal menu changed')
    dims = tuple(map(len, dialogue.domains))
    grid = state_grid(dims)
    anchor = [np.asarray(anchors['decoded'][str(i)][STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    current = [np.ravel_multi_index(table.T, dims) for table in states]
    plans, choices = {BASE: current}, dict.fromkeys((BASE, *ARMS), incumbent)
    for name, edits in proposals.items():
        tables, terminal = repaired_tables(current, anchor, grid, history, protected, edits)
        plans[name] = plans[ROUTED[name]] = tables
        margin = runtime['booking_receipt_route']['margin']
        choices[ROUTED[name]] = routing.choose(tables, grid, history, incumbent, terminal, {}, margin)['uniform_and_rotation']

    label, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    gold = np.ravel_multi_index(label, dims)
    scores = {name: [STUDY.ORIG.score(t, gold, v-2) for t, v in zip(plan, actual, strict=True)]
              for name, plan in plans.items()}
    original = [a['scores'] for a in frontier['addresses']] if frontier else row['scores'][BASE]
    if scores[BASE] != original:
        raise ValueError('The original decoder no longer reproduces for a legal address')
    cues = {name: [{'slot': dialogue.slots[e.slot], 'source': e.source, 'correct_value': bool(e.value == label[e.slot])}
                   for e in edits] for name, edits in proposals.items()}
    oracle = uniform_oracle(row, frontier, states, label, actual) if frontier else None
    return choices, scores, cues, oracle


def sweep(data, part, roster, fixed, runtime, frontier):
    split, _, (_, original, composed) = STUDY.SCOPE.read_input(part)
    pending = {tuple(r['key']): r for r in roster}
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = (prefix.cluster, prefix.service, prefix.turn)
        row = pending.pop(key)
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        public = replace(prefix, fields=(), reference=())
        evidence = claims(visible, public, row['history'])
        if evidence != claims(dialogue, public, row['history']):
            raise ValueError('A repair cue depended on hidden values or future turns')
        if frontier or any(evidence.values()):
            choices, scores, cues, oracle = score_frame(dialogue, visible, public, prefix, row,
                                                       original[key], composed[key], fixed, runtime, evidence,
                                                       frontier[key] if frontier else None)
        else:
            choices = dict.fromkeys((BASE, *ARMS), row['choices'][BASE])
            scores = dict.fromkeys((BASE, *ARMS), row['scores'][BASE])
            cues, oracle = {}, None
        rows.append({'key': row['key'], 'history': row['history'], 'choices': choices, 'scores': scores,
                     'peers': row.get('matched', {}), 'cues': cues, 'uniform_oracle_masks': oracle, 'endpoints': 0})
    if pending or len(rows) != len(roster):
        raise ValueError('The original development or training frame roster changed')
    return rows


def uniform_ceiling(rows, family):
    """Bound simultaneous superiority with a single pre-specified shared slot rewrite."""
    groups = defaultdict(lambda: {0})
    for row in rows:
        masks = row['uniform_oracle_masks']
        key = row['key'][0]
        groups[key] = {old | new for old in groups[key] for new in masks}
    # The cost is immaterial for this ceiling. Reuse the exact joint support solver.
    options = [[(0, -mask.bit_count(), mask, ()) for mask in sorted(choices)] for choices in groups.values()]
    floor = budget.support_floor(len(groups), family)
    bound, _ = budget.cover_dialogues(options, floor)
    sites = {control: sum(any(mask & (1 << j) for mask in choices) for choices in groups.values())
             for j, control in enumerate(PEERS)}
    return {'required_positive_dialogues': floor, 'per_control_upper_positive_dialogues': sites,
            'maximum_weakest_support_capped_at_floor': bound['closest_minimum_support_capped_at_floor']}


def compare(rows, selected, family):
    score = REPLAY.parent.scores
    fixed_read = next((mode for mode, routed in ROUTED.items() if routed == selected), None)
    controls = (BASE, *((fixed_read,) if fixed_read else ()), *PEERS)
    result = {}
    for noise in CHANNELS:
        columns = [score(rows, m, noise) for m in (selected, BASE)]
        if fixed_read:
            columns.append(score(rows, fixed_read, noise))
        columns.extend(score(rows, selected, noise, peer) for peer in PEERS)
        result[noise] = budget.gate.comparisons(rows, np.column_stack(columns)[:, :, None],
                                                  {'metrics': ['state'], 'controls': controls}, family)['state']
    return result


def run(data, output):
    candidate = REPLAY.parent.frozen.UPDATE.OFFER_BINDING_MODE
    protocol = budget.gate.pinned_protocol(sgd_candidate=candidate)['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, _ = STUDY.AUDIT.load_run(data)
    roster, origin = REPLAY.training_roster(protocol)
    training = sweep(data, 'training', roster, fixed, runtime, {})
    score = REPLAY.parent.effects
    overall = {arm: score(training, arm) for arm in ARMS}
    folds = [[row for row in training if row['key'][1] in fold['services']] for fold in cuts['folds']]
    if any(len(rows) != f['original_frames'] for rows, f in zip(folds, cuts['folds'], strict=True)):
        raise ValueError('An original training service fold changed')
    folds = [{arm: score(rows, arm) for arm in ARMS} for rows in folds]
    admitted = [m for m, s in overall.items() if s['clean_repairs'] and not s['all_address_clean_regressions']
                and s['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    selected = max(admitted, key=lambda m: overall[m]['delta_pp']['iid25'], default=None)
    output.mkdir()
    trace, receipt = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(trace, training)
    atomic_json(receipt, {'source': sha(__file__), 'training_roster': origin, 'reader_assets': assets,
                'trace': sha(trace), 'read_budget': 1, 'selected': selected, 'admitted': admitted,
                'original_candidate': protocol, 'overall': overall, 'folds': folds})
    print('training freeze', selected, overall, flush=True)
    if selected is None:
        return

    roster, _, origin = REPLAY.development_roster(runtime)
    frozen = STUDY.AUDIT.read(budget.FRONTIER)
    source = STUDY.AUDIT.read(budget.VERIFY)
    if source['frontier'] != sha(budget.FRONTIER) or frozen['parent'] != origin:
        raise ValueError('The native all-address audit changed')
    frontier = {tuple(r['key']): r for r in frozen['records']}
    dev = sweep(data, 'development', roster, fixed, runtime, frontier)
    views = {'all': dev, 'unseen': [r for r in dev if r['key'][1] not in cuts['seen_services']]}
    views.update({sub: [r for r in dev if r['key'][1].startswith(service+'_')]
                  for sub, service in (('flights', 'Flights'), ('travel', 'Travel'), ('hotels', 'Hotels'))})
    history = STUDY.AUDIT.read(budget.LAST_DEVELOPMENT)['family']
    control_count = sum(len(PEERS)+1+int(mode in ROUTED.values()) for mode in admitted)
    family = history+len(views)*len(CHANNELS)*control_count
    witness = STUDY.AUDIT.read(WITNESS)
    if witness['response_frontier'] != sha(budget.FRONTIER):
        raise ValueError('The ideal-repair witness was constructed against a different response menu')
    witness_choices = witness['views']['unseen_service']['modes']['reader_or_surface_one_write']['minimum_repair_witness']
    by_key = {tuple(r['key']): r for r in dev}
    witness_reach = []
    for item in witness_choices['changed_choices']:
        if not item['repair']:
            continue
        row = by_key[tuple(item['key'])]
        witness_addr = item['address']
        witness_reach.append({
            'key': item['key'], 'address': row['history'][witness_addr],
            'correct_at_witness_address': [m for m in admitted if row['scores'][m][witness_addr][0]],
            'correct_at_selected_address': [m for m in admitted if row['scores'][m][row['choices'][m]][0]],
            'also_correct_at_peer_addresses': {m: [p for p in PEERS if row['scores'][m][row['peers'][p]][0]]
                                               for m in admitted},
        })
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, dev)
    atomic_json(output/'development.json', {'scope': 'previously_used_development', 'selected': selected,
                'frozen_training': sha(receipt), 'trace': sha(trace), 'original_frontier': sha(budget.FRONTIER),
                'read_budget': 1, 'family': family,
                'previous_ideal_repair_witness': sha(WITNESS), 'ideal_repair_frame_reach': witness_reach,
                'joint_shared_single_write_ceiling': {v: uniform_ceiling(views[v], family) for v in ('all', 'unseen')},
                'contrasts': {m: {v: compare(panel, m, family) for v, panel in views.items()} for m in admitted}})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
