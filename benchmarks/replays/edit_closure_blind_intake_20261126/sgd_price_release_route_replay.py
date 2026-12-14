"""Screen routing after explicitly releasing a restaurant search budget."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_price_persistence as budget_rule
from benchmarks import edit_closure_sgd_public_receipt_route as routing
from benchmarks.edit_closure_dialogue import ANY
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_price_persistence_replay as replay


ROOT, STUDY, BASE, PEERS, CHANNELS = replay.ROOT, replay.STUDY, replay.BASE, replay.PEERS, replay.SCENARIOS
FIXED, UNKNOWN, TIMESTAMPED = 'release_fixed_read', 'release_unknown_payload', 'release_timestamped_payload'
MODES = (FIXED, UNKNOWN, TIMESTAMPED)


def old_prices(dialogue, release, history):
    """Match the old request to a call that preceded the user's release."""
    slot = release.slot
    domain = dialogue.domains[slot]
    policy = budget_rule.price
    codes = {tier: domain.index(value) for tier, values in policy.TIERS.items()
             for value in values if value in domain[2:]}
    active, receipts = None, {}
    for stamp, item in enumerate(dialogue.turns[:release.stamp + 1]):
        if active is not None and 'price_range' in item.earlier_call:
            receipts[slot, stamp] = active
        user = policy.preference.normalize(item.user)
        if policy.preference.RESET.search(user) or policy.preference.REOPEN.search(user):
            active = None
        if (change := policy.price_change(user)) is not None:
            name, weak = change
            active = None if weak or name in (None, ANY) else codes.get(name)
    return {address: receipts[address] for raw in history if (address := tuple(raw)) in receipts}


def release_evidence(dialogue, turn, history):
    if not dialogue.service.startswith('Restaurants_') or 'price_range' not in dialogue.slots:
        return None, {}
    slot = dialogue.slots.index('price_range')
    claim = budget_rule.budget_claim(dialogue, turn, slot, allow_release=True, allow_tolerance=False)
    if claim is None or claim.edit.source != 'release':
        return None, {}
    return claim.edit, old_prices(dialogue, claim.edit, history)


def score_frame(dialogue, prefix, visible, row, anchor, composed, fixed, runtime, edit, receipts):
    public = replace(prefix, fields=(), reference=())
    history = row['history']
    q, states = replay.parent.response_tables(visible, public, fixed, runtime, history)
    if q != row['choices'][BASE] or history != [[slot, meta[0]] for slot, meta in public.anchors]:
        raise ValueError('The original legal read or selected address changed')
    dims = tuple(map(len, visible.domains))
    grid = state_grid(dims)
    original = [np.asarray(anchor['decoded'][str(j)][STUDY.SCOPE.parent.ANCHOR]) for j in range(len(history))]
    current = [np.ravel_multi_index(state.T, dims) for state in states]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    revised = [apply(a, b, grid, paid, protected, (edit,))
               for a, b, (paid, _) in zip(original, current, history, strict=True)]
    for a, b, changed, (paid, _) in zip(original, current, revised, history, strict=True):
        touched = grid[changed] != grid[b]
        if (touched[:, paid].any() or not set(np.flatnonzero(touched.any(axis=0))) <= {edit.slot}
                or ((grid[a] != grid[changed]).sum(axis=1) > 2).any()):
            raise ValueError('The patch violated the frozen closed-write budget')
    choices = dict.fromkeys((BASE, *MODES), q)
    if history[q][0] == edit.slot and protected.get(edit.slot, edit.value) == edit.value:
        terminal = {edit.slot: edit.value}
        margin = runtime['booking_receipt_route']['margin']
        for mode, witness in ((UNKNOWN, {}), (TIMESTAMPED, receipts)):
            choices[mode] = routing.choose(revised, grid, history, q, terminal, witness, margin)['uniform_and_rotation']

    # Construct both routing policies and all response tables before seeing any observed read or label.
    target, factual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    golden = np.ravel_multi_index(target, dims)
    original_scores, revised_scores = [
        [STUDY.ORIG.score(a, golden, value - 2) for a, value in zip(panel, factual, strict=True)]
        for panel in (current, revised)
    ]
    expected = row['expected'] if 'expected' in row else dict(enumerate(row['scores'][BASE]))
    if any(original_scores[j] != score for j, score in expected.items()):
        raise ValueError('The original frozen response scores did not reproduce')
    evidence = {'release_turn': edit.stamp, 'current_price_matches_reference': bool(target[edit.slot] == edit.value),
                'historical_prices': [[*addr, value, bool(value == factual[history.index(list(addr))])]
                                      for addr, value in sorted(receipts.items())],
                'closed_responses_changed': int(sum(np.count_nonzero(a != b)
                                                    for a, b in zip(current, revised, strict=True)))}
    return choices, {BASE: original_scores, **dict.fromkeys(MODES, revised_scores)}, evidence


def sweep(data, phase, roster, fixed, runtime):
    split, _, (_, original, composed) = STUDY.SCOPE.read_input(phase)
    pending = {tuple(row['key']): row for row in roster}
    results = []
    for dialogue, prefix in replay.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = pending.pop(key)
        history, q = row['history'], row['choices'][BASE]
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        edit, receipts = release_evidence(visible, prefix.turn, history)
        if (edit, receipts) != release_evidence(dialogue, prefix.turn, history):
            raise ValueError('The claimed evidence changed when historical API values were masked')
        if edit is not None:
            choices, scores, evidence = score_frame(dialogue, prefix, visible, row, original[key], composed[key],
                                                    fixed, runtime, edit, receipts)
        else:
            known = [row['expected'].get(j) for j in range(len(history))] if phase == 'development' else row['scores'][BASE]
            choices, scores, evidence = dict.fromkeys((BASE, *MODES), q), dict.fromkeys((BASE, *MODES), known), None
        results.append({'key': row['key'], 'history': history, 'choices': choices, 'scores': scores,
                        'peers': row.get('matched', {}), 'evidence': evidence, 'endpoints': 0})
    if pending or len(results) != len(roster):
        raise ValueError('An original SGD frame was not reproduced')
    return results


def screen(rows):
    return {mode: replay.parent.effects(rows, mode) for mode in MODES}


def combine_budget_routes(rows, selected):
    """Verify whether the existing expensive-price route and the release route affect disjoint frames."""
    folder = ROOT/'sgd-price-persistence'
    lock = STUDY.AUDIT.read(folder/'freeze.json')
    trace = folder/'training.jsonl.gz'
    if sha(trace) != lock['trace']:
        raise ValueError('The archived budget routing trace changed')
    old = {tuple(r['key']): r for r in STUDY.SCOPE.parent.load(trace)}
    older_mode = lock['selected']
    combined, active = [], {older_mode: 0, selected: 0}
    for row in rows:
        previous = old.pop(tuple(row['key']))
        base = row['choices'][BASE], row['scores'][BASE]
        if previous['history'] != row['history'] or (previous['choices'][BASE], previous['scores'][BASE]) != base:
            raise ValueError('The two diagnostics do not share a frozen read menu and decoder')
        outcomes = {mode: (source['choices'][mode], source['scores'][mode])
                    for mode, source in ((older_mode, previous), (selected, row))}
        changed = [mode for mode, result in outcomes.items() if result != base]
        if len(changed) > 1:
            raise ValueError('Both budget routes changed the same frame')
        choice, scores = base
        if changed:
            mode, = changed
            active[mode] += 1
            choice, scores = outcomes[mode]
        combined.append({**row, 'choices': {BASE: base[0], 'combined': choice},
                         'scores': {BASE: base[1], 'combined': scores}})
    if old:
        raise ValueError('The archived diagnostic contains an unmatched frame')
    return {'archived_trace': lock['trace'], 'active_frames': active,
            'effects': replay.parent.effects(combined, 'combined')}


def run(data, output):
    candidate = replay.parent.frozen.UPDATE.OFFER_BINDING_MODE
    protocol = replay.parent.frozen.gate.pinned_protocol(sgd_candidate=candidate)['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, _ = STUDY.AUDIT.load_run(data)
    roster, baseline = replay.training_roster(protocol)
    rows = sweep(data, 'training', roster, fixed, runtime)
    overall = screen(rows)
    folds = [[row for row in rows if row['key'][1] in split['services']] for split in cuts['folds']]
    if any(len(rows) != split['original_frames'] for rows, split in zip(folds, cuts['folds'], strict=True)):
        raise ValueError('The original training service folds changed')
    reports = [screen(fold) for fold in folds]
    evidence = [row['evidence'] for row in rows if row['evidence'] is not None]
    eps = replay.parent.policy.EPS
    admitted = [m for m, r in overall.items() if r['clean_repairs'] and not r['all_address_clean_regressions']
                and r['delta_pp']['iid25'] > eps and all(f[m]['delta_pp']['iid25'] >= -eps for f in reports)]
    selected = max(admitted, key=lambda m: overall[m]['delta_pp']['iid25'], default=None)
    output.mkdir()
    trace = output/'training.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    freeze = output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'original_training_roster': baseline, 'assets': assets,
                         'read_budget': 1, 'runtime': protocol, 'trace': sha(trace), 'overall': overall,
                         'folds': reports, 'admitted': admitted, 'selected': selected,
                         'evidence_frames': len(evidence), 'evidence_label_matches': sum(r['current_price_matches_reference']
                                                                                       for r in evidence)})
    print('training', selected, len(evidence), overall, flush=True)
    if selected is None:
        return
    atomic_json(output/'composition.json', {'release_training': sha(freeze),
                                            **combine_budget_routes(rows, selected)})

    roster, original_family, baseline = replay.development_roster(runtime)
    rows = sweep(data, 'development', roster, fixed, runtime)
    views = {'all': rows, 'unseen': [r for r in rows if r['key'][1] not in cuts['seen_services']],
             'restaurants': [r for r in rows if r['key'][1].startswith('Restaurants_')]}
    controls = (BASE, FIXED, *PEERS) if selected != FIXED else (BASE, *PEERS)
    latest = STUDY.AUDIT.read(ROOT/'sgd-cabin-route-reset'/'development.json')['family']
    family = max(original_family, latest) + len(views)*len(CHANNELS)*len(controls)
    gate = replay.parent.frozen.gate
    score = replay.parent.scores
    contrasts = {view: {scenario: gate.comparisons(
        panel, np.column_stack([score(panel, m, scenario) for m in (selected, BASE)]
                               + ([score(panel, FIXED, scenario)] if FIXED in controls else [])
                               + [score(panel, selected, scenario, peer) for peer in PEERS])[:, :, None],
        {'metrics': ['state'], 'controls': controls}, family)['state']
        for scenario in CHANNELS} for view, panel in views.items()}
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    atomic_json(output/'development.json', {'frozen_training': sha(freeze), 'source_roster': baseline,
                'scope': 'previously_used_development', 'read_budget': 1, 'trace': sha(trace), 'family': family,
                'contrasts': contrasts})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
