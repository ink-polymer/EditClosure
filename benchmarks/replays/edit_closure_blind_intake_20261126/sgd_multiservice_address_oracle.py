"""Audit the full one-read address frontier on the archived multi-service development split."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.io import atomic_json, sha
from . import sgd_carrier_handoff_replay as handoff


ROOT, STUDY = handoff.ROOT, handoff.STUDY
GATE, NATIVE, UPDATES, NOISE = handoff.GATE, handoff.NATIVE, handoff.UPDATES, handoff.NOISE
PARENT = ROOT/'sgd-carrier-handoff-20261201'
FROZEN, DIRECT, BROAD = 'frozen', handoff.MODES[0], handoff.MODES[-1]
DECODERS = FROZEN, DIRECT, BROAD
CONTROLS = 'chosen_address', *UPDATES.PEERS
ARMS = 'per_channel_upper', 'no_channel_regression'
EPS = 1e-12


def all_addresses(dialogue, prefix, history, runtime, models):
    visible = NATIVE.witness.shared.previous.masked(dialogue, prefix.turn)
    claims = handoff.checked_claims(dialogue, visible, prefix.turn, history)
    addressed = []
    width = len(UPDATES.PEERS)
    for start in range(0, len(history), width):
        offered = list(range(start, min(start+width, len(history))))
        forced = dict(zip(UPDATES.PEER_READS, (offered[min(i, len(offered)-1)] for i in range(width)), strict=True))
        found = UPDATES.response_states(visible, prefix, models.request, runtime, forced)
        arms = {name: NATIVE.pack(*found[name]) for name in (GATE.CANDIDATE, *UPDATES.PEERS)}
        updates = (handoff.public_panels(dialogue, prefix, arms, visible, history, claims, models, runtime)
                   if any(claims.values()) else {})
        for q, role in zip(offered, UPDATES.PEERS):
            choices = {FROZEN: arms[role], **{m: updates.get(m, {}).get(role, arms[role]) for m in DECODERS[1:]}}
            if any(a['reads'] != [history[q]] for a in choices.values()):
                raise ValueError('The full address replay requested an illegal read')
            addressed.append(choices)
    return visible, addressed


def measure_frame(dialogue, prefix, visible, history, tables, runtime, models, old):
    choices = {m: history.index(old['frozen'][m]['reads'][0]) for m in (GATE.CANDIDATE, *UPDATES.PEERS)}
    for m, q in choices.items():
        if tables[q][FROZEN] != old['frozen'][m]:
            raise ValueError('An original method failed to reproduce on its selected address')
        for mode in DECODERS[1:]:
            if tables[q][mode] != old['proposals'].get(mode, {}).get(m, old['frozen'][m]):
                raise ValueError('A handoff method failed to reproduce on its selected address')

    # The original target and API return values first enter here, after all tables were frozen.
    gold = dialogue.turns[prefix.turn].reference
    real = [dialogue.domains[slot].index(dialogue.turns[stamp].earlier_call[dialogue.slots[slot]])
            for slot, stamp in history]
    score = {m: [] for m in DECODERS}
    actual = {m: [] for m in DECODERS}
    for (slot, _), observed, alternatives in zip(history, real, tables, strict=True):
        alphabet = set(range(2, len(dialogue.domains[slot])))
        for mode, arm in alternatives.items():
            outcomes = {}
            for cell in arm['branches']:
                truth = int(tuple(cell['state']) == gold)
                for value in cell['responses']:
                    if value in outcomes:
                        raise ValueError('A legal response was emitted twice')
                    outcomes[value] = truth
                if observed in cell['responses']:
                    actual[mode].append(cell['state'])
            if set(outcomes) != alphabet or observed not in alphabet:
                raise ValueError('The official corruption alphabet did not reproduce')
            size = len(outcomes)
            score[mode].append([outcomes[observed], sum(outcomes.values()), outcomes[2+(observed-1) % size], size])
    missing = [m for m in DECODERS if not any(point[0] for point in score[m])]
    repairs = dict.fromkeys(DECODERS, ())
    if missing:
        plan, grid, *_ = UPDATES.COMPOSITION.public(visible, prefix, models.request, None)
        if plan['history'] != history:
            raise ValueError('The counterfactual anchor changed its read menu')
        original, _ = UPDATES.unread.compile_tables(
            visible, {**plan, 'anchors': {str(i): i for i in range(len(history))}}, prefix.turn)
        protected = plan['carrier'] | plan['preference']
        target = np.asarray(gold)
        for mode in missing:
            eligible = []
            for q, ((paid, _), state, observed) in enumerate(zip(history, actual[mode], real, strict=True)):
                positions = np.flatnonzero(np.asarray(state) != target)
                if len(positions) != 1:
                    continue
                slot, = map(int, positions)
                before = grid[original[q][runtime['unread_mode']][observed-2]]
                if (slot != paid and protected.get(slot, target[slot]) == target[slot]
                        and np.count_nonzero(before != target) <= 2):
                    top = np.argsort(-prefix.posterior[slot], kind='stable')[:2]
                    eligible.append((q, dialogue.slots[slot], bool(target[slot] in top)))
            repairs[mode] = eligible
    return {'key': old['key'], 'history': history, 'choices': choices, 'payoff': score, 'single_slot_repairs': repairs}


def sweep(data, runtime):
    parent = GATE.intake.read(PARENT/'development.json')
    checked = GATE.intake.read(PARENT/'verification.json')
    trace = PARENT/'predictions.jsonl.gz'
    if parent['predictions'] != sha(trace) or checked['verified_artifacts'][trace.name] != sha(trace):
        raise ValueError('The original carrier replay ledger changed')
    roster, dialogues, release = handoff.native.menu(data)
    original = GATE.intake.read(handoff.PARENT/'development.json')
    if (release != original['assets'] or original['pinned_protocol']['sgd_prediction']['quantity_revision'] != runtime):
        raise ValueError('The archived multi-service data or recipe changed')
    pending = {key: {'history': row['addresses']} for key, row in roster.items()}
    archived = {tuple(r['key']): r for r in handoff.load(trace)}
    models = NATIVE.load_models(data)
    rows = []
    for frame, _, _, prefix, _, _, d, _ in NATIVE.SCREEN.model_records(dialogues, pending, models.reader, models.calibration):
        key = frame.key
        history = roster[key]['addresses']
        visible, tables = all_addresses(d, prefix, history, runtime, models)
        rows.append(measure_frame(d, prefix, visible, history, tables, runtime, models, archived.pop(key)))
        if len(rows) % 500 == 0:
            print('Rebuilt', len(rows), 'development frames', flush=True)
    if pending or archived or len(rows) != len(roster):
        raise ValueError('The original multi-service roster did not reproduce completely')
    return rows, release, parent


def channel_values(payoffs):
    actual, uniform_count, shift, width = np.asarray(payoffs).T
    return np.column_stack([(1-rate)*actual+rate*(shift if kind == 'shift' else uniform_count/width)
                            for rate, kind in NOISE.SCENARIOS.values()])


def diagnose(rows, decoder, family):
    names = tuple(NOISE.SCENARIOS)
    iid, clean = names.index('iid25'), names.index('clean')
    chosen, peers, upper, safe = [], [], [], []
    cover, slots = Counter(), Counter()
    support = defaultdict(Counter)
    address_support = {arm: [] for arm in ARMS}
    for r in rows:
        payoffs = r['payoff'][decoder]
        scores = channel_values(payoffs)
        q = r['choices'][GATE.CANDIDATE]
        current = scores[q]
        choice = max(range(len(scores)), key=lambda i: (scores[i, iid], i == q, -i))
        defensible = np.flatnonzero(np.all(scores >= current-EPS, axis=1))
        preserved = max(map(int, defensible), key=lambda i: (scores[i, iid], i == q, -i))
        chosen.append(current)
        peers.append([scores[r['choices'][m]] for m in UPDATES.PEERS])
        upper.append(scores.max(axis=0))
        safe.append(scores[preserved])
        address_support[ARMS[0]].append(choice)
        address_support[ARMS[1]].append(preserved)
        item = support[r['key'][1]]
        item['frames'] += 1
        item['iid25_upper_gain_frames'] += int(scores[choice, iid] > current[iid]+EPS)
        item['all_channels_safe_gain_frames'] += int(scores[preserved, iid] > current[iid]+EPS)
        if current[clean] == 1:
            continue
        item['clean_errors'] += 1
        if scores[:, clean].max() == 1:
            stratum = 'another_address_correct_for_actual_reply'
        elif any(p[1] for p in payoffs):
            stratum = 'only_correct_for_unreceived_reply'
        else:
            stratum = 'no_response_branch_has_correct_state'
        cover[stratum] += 1
        item[stratum] += 1
        if r['single_slot_repairs'][decoder]:
            cover['one_slot_can_complete_when_no_actual_reply_is_correct'] += 1
            cover['one_slot_top_two_can_complete_when_no_actual_reply_is_correct'] += int(
                any(v[2] for v in r['single_slot_repairs'][decoder]))
            slots.update({v[1] for v in r['single_slot_repairs'][decoder]})
    full = np.concatenate((np.asarray(chosen)[:, None, :], np.asarray(peers)), axis=1)
    ids = [r['key'] for r in rows]
    contrasts = {}
    for arm, ceiling in zip(ARMS, (upper, safe), strict=True):
        values = np.concatenate((np.asarray(ceiling)[:, None, :], full), axis=1)
        contrasts[arm] = {name: handoff.native.contrast(ids, values[:, :, at], CONTROLS, family)
                          for at, name in enumerate(names)}
    return {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}),
            'clean_error_partition': dict(cover), 'repairable_slots': dict(sorted(slots.items())),
            'by_service': dict(support), 'comparisons': contrasts,
            'iid25_selected_oracle_addresses': address_support}


def run(data, output):
    protocol = GATE.pinned_protocol(sgd_candidate=UPDATES.OFFER_BINDING_MODE)
    rows, release, parent = sweep(data, protocol['sgd_prediction']['quantity_revision'])
    output.mkdir()
    trace = output/'addresses.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    groups = {'all': rows, 'flights': [r for r in rows if r['key'][1].startswith('Flights_')]}
    family = parent['family']+len(groups)*len(DECODERS)*len(ARMS)*len(NOISE.SCENARIOS)*len(CONTROLS)
    reports = {group: {m: diagnose(roster, m, family) for m in DECODERS} for group, roster in groups.items()}
    atomic_json(output/'development.json', {'source': sha(__file__), 'stage': 'archived_development_oracle',
        'read_budget': 1, 'release': release, 'family': family, 'addresses': sum(len(r['history']) for r in rows),
        'trace': sha(trace), 'carrier_parent': sha(PARENT/'development.json'), 'reports': reports})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
