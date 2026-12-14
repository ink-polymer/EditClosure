"""Test single-read closure candidates elicited by omitting system wording."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import batched
from pathlib import Path

import joblib
import numpy as np

from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.edit_closure_sgd_unread_commitment import Edit
from benchmarks.edit_closure_value import advance
from experiments.io import atomic_json, sha
from . import sgd_ticket_class_replay as audited


ROOT, STUDY, REPLAY, BASE, PEERS, CHANNELS = (
    audited.ROOT, audited.STUDY, audited.REPLAY, audited.BASE, audited.PEERS, audited.CHANNELS,
)
MARGINS = (.15, .30)
SCREENS = {f'{scope}_{int(margin*100)}': (scope, margin)
           for scope in ('current_system', 'both_ablations') for margin in MARGINS}
POOLS = ('full_top_two', 'with_role_omission_top_two', 'any_unlogged_value')
EPS = 1e-12


def proposals(prefix, current, complete):
    """Nominate one change to an unsupported field before seeing any reply."""
    anchored = {slot for slot, _ in prefix.anchors}
    evidence = {arm: [] for arm in SCREENS}
    for slot, (original, local, history) in enumerate(zip(prefix.posterior, current, complete, strict=True)):
        if slot in anchored:
            continue
        old, new = int(original.argmax()), int(local.argmax())
        if new == old:
            continue
        shift = float(local[new]-local[old])
        # The new value must gain mass, not merely become the best of worse choices.
        lift = float(local[new]-original[new])
        for arm, (scope, margin) in SCREENS.items():
            gap = min(shift, lift)
            if scope == 'both_ablations':
                if int(history.argmax()) != new:
                    continue
                gap = min(gap, float(history[new]-history[old]), float(history[new]-original[new]))
            if gap > margin + EPS:
                evidence[arm].append((gap, Edit(slot, new, (old,), arm, prefix.turn)))
    return {arm: [max(edits, key=lambda item: (item[0], -item[1].slot))[1]] if edits else []
            for arm, edits in evidence.items()}


def public_frames(data, split):
    audit = STUDY.AUDIT
    rank = audit.CAL.shared.previous.rank
    rows, _, digest = audit.RANK.read_split(data/split)
    reader_freeze = audit.read(audit.INPUTS['reader_freeze'])
    if digest != reader_freeze['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The frozen reader data changed')
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibration = audit.read(audit.INPUTS['calibration'])
    for chunk in batched(rows, 64):
        public = [audit.CAL.shared.previous.masked(d, len(d.turns)-1) for d in chunk]
        shadow = [replace(d, turns=tuple(replace(t, system='') for t in d.turns)) for d in public]
        streams = [rank.plans(source, reader['hasher'], reader['reader']) for source in (public, shadow)]
        for dialogue, (masked, edits), (_, omissions) in zip(chunk, *streams, strict=True):
            full = rank.retention.decoder(masked, edits, calibration)
            omitted = rank.retention.decoder(masked, omissions, calibration)
            calls = [set(t.earlier_call) for t in masked.turns]
            trace = rank.slot.local.filter_snapshots
            paths = [trace(masked.slots, masked.domains, calls, program) for program in (full, omitted)]
            previous = [np.eye(1, len(d))[0] for d in masked.domains]
            for (turn, anchors, posterior), (other_turn, other_anchors, alternate) in zip(*paths, strict=True):
                if turn != other_turn or anchors.keys() != other_anchors.keys():
                    raise ValueError('Omitting public words changed the legal historical address set')
                if len(anchors) >= 2:
                    prefix = rank.noisy.condition(rank.noisy.Prefix(masked.cluster, masked.service, turn,
                        tuple(posterior), tuple(sorted(anchors.items())), (), ()), calibration['floor'])
                    # Nominated slots have no prior call, so no presence filter is involved here.
                    local = tuple(advance(p, *k) for p, k in zip(previous, omitted[turn], strict=True))
                    yield dialogue, masked, prefix, local, alternate
                previous = posterior


def coverage_pools(prefix, local, alternate):
    """Offer value sets to the scorer before seeing the true state or the response."""
    anchored = {slot for slot, _ in prefix.anchors}
    pools = {name: {} for name in POOLS}
    for slot, (full, current, history) in enumerate(zip(prefix.posterior, local, alternate, strict=True)):
        if slot not in anchored:
            baseline = set(np.argsort(-full, kind='stable')[:2])
            expanded = baseline | set(np.argsort(-current, kind='stable')[:2]) | set(np.argsort(-history, kind='stable')[:2])
            for name, values in zip(POOLS, (baseline, expanded, set(range(len(full)))), strict=True):
                pools[name][slot] = values
    return pools


def coverage(scores, anchor, grid, target, actual, pools, incumbent, protected):
    """Score relaxed one-coordinate reachability on originally uncovered frames."""
    target = np.asarray(target)
    reports = {mode: [False, False, False] for mode in POOLS}
    eligible = {mode: np.array([value in pool.get(slot, ()) and protected.get(slot, value) == value
                               for slot, value in enumerate(target)]) for mode, pool in pools.items()}
    for i, (table, before, reply) in enumerate(zip(scores, anchor, actual, strict=True)):
        changed = grid[table] != target
        closed = (changed.sum(axis=1) == 1) & ((grid[before] != target).sum(axis=1) <= 2)
        for mode in POOLS:
            possible = closed & (changed & eligible[mode]).any(axis=1)
            factual = bool(possible[reply-2])
            reports[mode][0] |= factual and i == incumbent
            reports[mode][1] |= factual
            reports[mode][2] |= bool(possible.any())
    return reports


def sweep(data, phase, roster, fixed, runtime, frontier):
    split, _, (_, anchors, composed) = STUDY.SCOPE.read_input(phase)
    pending = {tuple(row['key']): row for row in roster}
    rows = []
    for dialogue, masked, prefix, local, alternate in public_frames(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = pending.pop(key)
        history, incumbent = row['history'], row['choices'][BASE]
        if history != [[slot, info[0]] for slot, info in prefix.anchors]:
            raise ValueError('The original reading menu changed')
        expected = [a['scores'] for a in frontier[key]['addresses']] if frontier else row['scores'][BASE]
        scores = dict.fromkeys((BASE, *SCREENS), expected)
        edits = proposals(prefix, local, alternate)
        uncovered = not any(report[1] for report in expected)
        claims, upper = {}, {}
        if uncovered or any(edits.values()):
            visible = STUDY.ORIG.SCAN.shared.masked(masked, prefix.turn)
            selected, tables = REPLAY.parent.response_tables(visible, prefix, fixed, runtime, history)
            if selected != incumbent:
                raise ValueError('The frozen decoder changed its chosen read address')
            dims = tuple(map(len, masked.domains))
            grid = state_grid(dims)
            before = [np.asarray(anchors[key]['decoded'][str(i)][STUDY.SCOPE.parent.ANCHOR])
                      for i in range(len(history))]
            protected = STUDY.ORIG.previous.cue(composed[key], 'carrier') | STUDY.ORIG.previous.cue(composed[key], 'preference')
            original = [np.ravel_multi_index(t.T, dims) for t in tables]
            output = {arm: audited.joint.repaired_tables(original, before, grid, history, protected, claim)[0]
                      for arm, claim in edits.items() if claim}
            pools = coverage_pools(prefix, local, alternate) if uncovered else None
            # Predictions have all been compiled when scoring sees the factual payload and truth.
            target, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
            gold = np.ravel_multi_index(target, dims)
            for arm, states in {BASE: original, **output}.items():
                scores[arm] = [STUDY.ORIG.score(t, gold, v-2) for t, v in zip(states, actual, strict=True)]
            if scores[BASE] != expected:
                raise ValueError('The frozen full-input response scores changed')
            if pools is not None:
                upper = coverage(original, before, grid, target, actual, pools, incumbent, protected)
            for arm, by_address in output.items():
                edit, = edits[arm]
                claims[arm] = {'slot': masked.slots[edit.slot], 'value': masked.domains[edit.slot][edit.value],
                               'matches': bool(edit.value == target[edit.slot]),
                               'changed_responses': sum(int(np.count_nonzero(a != b))
                                                        for a, b in zip(by_address, original, strict=True))}
        rows.append({'key': row['key'], 'history': history, 'choices': dict.fromkeys(scores, incumbent),
                     'scores': scores, 'endpoints': 0, 'peers': row.get('matched', {}), 'claims': claims,
                     'coverage': upper})
        if len(rows) % 1000 == 0:
            print(phase, len(rows), 'frozen frame inputs processed', flush=True)
    if pending or len(rows) != len(roster):
        raise ValueError('The original frozen frames changed')
    return rows


def summarize(rows):
    result = {}
    for arm in SCREENS:
        records = [r['claims'][arm] for r in rows if arm in r['claims']]
        old_miss = [r for r in rows if not any(entry[1] for entry in r['scores'][BASE])]
        result[arm] = {**REPLAY.parent.effects(rows, arm), 'single_slot_claims': len(records),
                       'claims_matching_reference': sum(r['matches'] for r in records),
                       'changed_responses': sum(r['changed_responses'] for r in records),
                       'added_correct_terminal_frames': sum(any(v[1] for v in r['scores'][arm]) for r in old_miss),
                       'added_correct_terminal_keys': [r['key'] for r in old_miss if any(v[1] for v in r['scores'][arm])]}
    return result


def coverage_summary(rows):
    missing = [row for row in rows if row['coverage']]
    labels = ('fixed_clean', 'any_address_clean', 'any_address_any_response')
    return {'initially_uncovered': len(missing),
            'pools': {mode: {label: sum(row['coverage'][mode][i] for row in missing)
                            for i, label in enumerate(labels)} for mode in POOLS},
            'new_keys_from_role_omission': {label: [row['key'] for row in missing
                if row['coverage']['with_role_omission_top_two'][i] and not row['coverage']['full_top_two'][i]]
                for i, label in enumerate(labels)}}


def run(data, output):
    budget = audited.joint.budget
    protocol = budget.gate.pinned_protocol(sgd_candidate='offer_binding')['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, dev_digest = STUDY.AUDIT.load_run(data)
    roster, source = REPLAY.training_roster(protocol)
    rows = sweep(data, 'training', roster, fixed, runtime, {})
    total = summarize(rows)
    folds = []
    for fold in cuts['folds']:
        group = [r for r in rows if r['key'][1] in fold['services']]
        if len(group) != fold['original_frames']:
            raise ValueError('A training service fold changed')
        folds.append(summarize(group))
    passed = [m for m in SCREENS if total[m]['clean_repairs'] and not total[m]['all_address_clean_regressions']
              and total[m]['delta_pp']['iid25'] > EPS and all(f[m]['delta_pp']['iid25'] >= -EPS for f in folds)]
    output.mkdir()
    ledger, freeze = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(ledger, rows)
    atomic_json(freeze, {'stage': 'train_screen_role_ablation', 'source': sha(__file__), 'read_budget': 1,
                         'training_roster': source, 'reader_assets': assets, 'screens': SCREENS,
                         'trace': sha(ledger), 'admitted': passed, 'training': total, 'folds': folds,
                         'candidate_coverage': coverage_summary(rows)})
    print('Training', passed, {m: s['added_correct_terminal_frames'] for m, s in total.items()}, flush=True)

    roster, _, dev_source = REPLAY.development_roster(runtime)
    frontier = STUDY.AUDIT.read(budget.FRONTIER)
    if frontier['parent'] != dev_source or STUDY.AUDIT.read(budget.VERIFY)['frontier'] != sha(budget.FRONTIER):
        raise ValueError('The original development address data changed')
    rows = sweep(data, 'development', roster, fixed, runtime, {tuple(r['key']): r for r in frontier['records']})
    groups = {'all': rows, 'unseen_services': [r for r in rows if r['key'][1] not in cuts['seen_services']]}
    parent = ROOT/'sgd-pairwise-magnitude-20261201'/'verification.json'
    family = STUDY.AUDIT.read(parent)['family']+len(groups)*len(SCREENS)*len(CHANNELS)*(1+len(PEERS))
    ledger = output/'development.jsonl.gz'
    STUDY.ORIG.dump(ledger, rows)
    atomic_json(output/'development.json', {'stage': 'previously_used_development', 'source': sha(__file__),
        'freeze': sha(freeze), 'trace': sha(ledger), 'development': dev_digest, 'read_budget': 1,
        'admitted_on_training': passed, 'family_parent': sha(parent), 'family': family,
        'candidate_coverage': {name: coverage_summary(group) for name, group in groups.items()},
        'views': {name: summarize(group) for name, group in groups.items()},
        'comparisons': {name: {arm: audited.joint.compare(group, arm, family) for arm in SCREENS}
                        for name, group in groups.items()}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
