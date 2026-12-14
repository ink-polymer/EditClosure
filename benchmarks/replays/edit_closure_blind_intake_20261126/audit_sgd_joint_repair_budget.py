"""Compute the minimum ideal closed repairs required to beat three SGD selectors."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.edit_closure_sgd_unread_commitment import Edit
from experiments.io import atomic_json, sha
from .audit_sgd_offer_binding_repair_frontier import MODES, PEERS, ROOT, offer, visible_mentions


FRONTIER = ROOT/'sgd-offer-binding'/'repair-frontier-20261130.json'
VERIFY = FRONTIER.with_name('repair-frontier-verification-20261130.json')
FEATURES = ROOT/'sgd-paired-routing-calibration'/'training-features.json.gz'
LAST_DEVELOPMENT = ROOT/'sgd-price-release-route'/'development.json'
EMPTY = (0,)*len(PEERS)


def support_floor(n, family):
    total = n**n
    for k in range(n+1):
        tail = (n-k)**n*40*family
        if tail == total:
            raise ValueError('The exact percentile lies on a zero-mass boundary')
        if tail < total:
            return k
    raise ValueError('A dialogue support floor was not found')


def frame_choices(row, mode):
    """Enumerate nondetrimental choices and their ideal repair costs at one address."""
    arms = row['indices']
    choices = row['addresses']
    frozen = [bool(q['correct_under']['frozen']) for q in choices]
    if frozen != [bool(q['scores'][0]) for q in choices]:
        raise ValueError('A frozen clean response has incompatible scores')
    options = {}
    # With no already correct address, leaving the frame uncorrected ties all peers.
    # Otherwise an already correct address costs nothing and dominates any incorrect one.
    if not any(frozen):
        options[0] = (False, arms['candidate'])
    for address, candidate in enumerate(choices):
        if not candidate['correct_under'][mode]:
            continue
        mask = sum(1 << j for j, peer in enumerate(PEERS)
                   if arms[peer] != address and not frozen[arms[peer]])
        decision = (not frozen[address], address)
        if mask not in options or decision < options[mask]:
            options[mask] = decision
    if not options:
        raise ValueError('The repair regime removed a previously correct response')
    return options


def dialogue_choices(rows, mode, omit_service=None):
    """Return each attainable positive-contrast mask and its cheapest frame decisions."""
    states = {0: (0, ())}
    for row in rows:
        updated = {}
        effective = 'frozen' if row['key'][1] == omit_service else mode
        for mask, (cost, decisions) in states.items():
            for addition, (repair, address) in frame_choices(row, effective).items():
                combined = mask | addition
                entry = cost+repair, (*decisions, (address, repair))
                if combined not in updated or entry < updated[combined]:
                    updated[combined] = entry
        states = updated
    return sorted((cost, -mask.bit_count(), mask, trace) for mask, (cost, trace) in states.items())


def cover_dialogues(options, floor):
    """Minimize repairs with enough positive dialogues for each separate contrast."""
    states = {EMPTY: (0, 0, ())}
    for i, choices in enumerate(options):
        updated = {}
        for before, (dialogues, frames, selected) in states.items():
            for index, (cost, _, mask, _) in enumerate(choices):
                after = tuple(min(floor, n+int(bool(mask & (1 << j)))) for j, n in enumerate(before))
                path = (*selected, (i, index)) if index else selected
                entry = dialogues+bool(cost), frames+cost, path
                if after not in updated or entry < updated[after]:
                    updated[after] = entry
        states = updated
    goal = states.get((floor,)*len(PEERS))
    report = {'minimum_repaired_dialogues': goal[0] if goal is not None else None,
              'minimum_frames_at_dialogue_optimum': goal[1] if goal is not None else None,
              'closest_minimum_support_capped_at_floor': max(map(min, states))}
    return report, dict(goal[2]) if goal is not None else None


def score_plan(groups, options, selection, mode, family):
    rows, scores, revisions = [], [], []
    for i, panel in enumerate(groups):
        _, _, _, trace = options[i][selection.get(i, 0)]
        for row, (address, repair) in zip(panel, trace, strict=True):
            before = [bool(a['scores'][0]) for a in row['addresses']]
            after = before.copy()
            if repair:
                if after[address] or not row['addresses'][address]['correct_under'][mode]:
                    raise ValueError('A repair exceeded the frozen closure menu')
                after[address] = True
            q = row['indices']['candidate']
            if address != q or repair:
                revisions.append({'key': row['key'], 'address': address, 'repair': repair})
            rows.append({'key': row['key'], 'endpoints': 0})
            scores.append([after[address], *[after[row['indices'][p]] for p in PEERS]])
    matrix = np.asarray(scores, dtype=float)[:, :, None]
    _, units, _ = gate.paired_differences(rows, matrix)
    if (units < 0).any():
        raise ValueError('A dominated choice survived the exact positive-tail reduction')
    support = (units[:, :, 0] > 0).sum(axis=0)
    n = len(units)
    exact_tails = {peer: (1.-int(k)/n)**n for peer, k in zip(PEERS, support, strict=True)}
    clean = gate.comparisons(rows, matrix, {'metrics': ['state'], 'controls': PEERS}, family)['state']
    return {'positive_dialogues': dict(zip(PEERS, support.tolist(), strict=True)),
            'exact_bootstrap_nonpositive_mass': exact_tails,
            'repairs_by_service': dict(Counter(r['key'][1] for r in revisions if r['repair'])),
            'original_clean_scoring': clean, 'changed_choices': revisions}


def address_envelope(rows):
    """Upper bound fixed-decoder accuracy in every noise condition using one address."""
    scenarios = gate.sgd_noise.SCENARIOS
    totals, shared = Counter(), 0
    for row in rows:
        matrix = [[(1.-rate)*c+rate*(s if kind == 'shift' else u)
                   for rate, kind in scenarios.values()] for c, u, s in
                  (a['scores'] for a in row['addresses'])]
        best = np.max(matrix, axis=0)
        shared += bool(np.any(np.isclose(matrix, best, atol=1e-12, rtol=0.).all(axis=1)))
        for noise, value in zip(scenarios, best, strict=True):
            totals[noise] += float(value)
        for arm, q in row['indices'].items():
            original = row['arms'][arm]
            if original.keys() != scenarios.keys():
                raise ValueError('The stored noise conditions differ from the original protocol')
            np.testing.assert_allclose(matrix[q], [original[name] for name in scenarios], atol=1e-12, rtol=0.)
    return {'scenario_specific_ceiling_pct': {s: 100.*v/len(rows) for s, v in totals.items()},
            'frames_with_a_common_maximizing_address': shared}


def audit(rows, family):
    roster = defaultdict(list)
    for row in rows:
        roster[row['key'][0]].append(row)
    # Preserve the original first-occurrence order used by the paired resampling seed.
    groups = list(roster.values())
    floor = support_floor(len(groups), family)
    results = {}
    for mode in MODES:
        options = [dialogue_choices(panel, mode) for panel in groups]
        result, plan = cover_dialogues(options, floor)
        if plan is None:
            # An unattainable cover has no opportunity to improve by picking a different scoring plan.
            if mode == 'frozen':
                result['best_address_only_witness'] = score_plan(groups, options, {}, mode, family)
        else:
            result['minimum_repair_witness'] = score_plan(groups, options, plan, mode, family)
        results[mode] = result
    narrow = 'reader_or_surface_one_write'
    affected = sorted({r['key'][1] for r in rows if any(a['correct_under'][narrow] and
                       not a['correct_under']['frozen'] for a in r['addresses'])})
    without = {service: cover_dialogues([dialogue_choices(panel, narrow, service) for panel in groups], floor)[0]
               for service in affected}
    return {'frames': len(rows), 'dialogues': len(groups), 'required_positive_dialogues': floor,
            'read_only_envelope': address_envelope(rows), 'modes': results,
            'omit_reader_or_surface_repairs_in_one_service': without}


def replay_repairs(data, rows, requests):
    """Replay the oracle's one-slot repairs through the original closed write implementation."""
    study = offer.archived.frozen.study
    protocol = gate.pinned_protocol(sgd_candidate=offer.UPDATE.OFFER_BINDING_MODE)
    runtime = protocol['sgd_prediction']['quantity_revision']
    _, fixed, _, _, assets, dev_stamp = study.AUDIT.load_run(data)
    _, _, (_, original, composed) = study.SCOPE.read_input('development')
    records = []
    for dialogue, prefix in offer.archived.frozen.streams(data, False):
        key = prefix.cluster, prefix.service, prefix.turn
        if key not in requests:
            continue
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        menu = [a['paid'] for a in rows[key]['addresses']]
        tables = dict(offer.archived.frozen.legal_tables(visible, prefix, fixed, runtime, menu))
        target, actual = study.AUDIT.RANK.factual(dialogue, prefix)
        dims = tuple(map(len, dialogue.domains))
        grid = state_grid(dims)
        gold = np.ravel_multi_index(target, dims)
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        for q in sorted(requests.pop(key)):
            factual = actual[q]-2
            table = np.ravel_multi_index(tables[q].T, dims)
            baseline = study.ORIG.score(table, gold, factual)
            changed = np.flatnonzero(grid[table[factual]] != target)
            if baseline != rows[key]['addresses'][q]['scores'] or len(changed) != 1:
                raise ValueError(f'The original clean response did not reproduce at {key}/{q}')
            slot = int(changed[0])
            old, value = int(grid[table[factual], slot]), int(target[slot])
            paid, stamp = menu[q]
            anchor = np.asarray(original[key]['decoded'][str(q)][study.SCOPE.parent.ANCHOR])
            candidate = apply(anchor, table, grid, paid, protected, (Edit(slot, value, (old,), 'ideal_repair', prefix.turn),))
            mentions = visible_mentions(visible, dialogue.domains[slot][value])
            rank = int(np.flatnonzero(np.argsort(-prefix.posterior[slot], kind='stable') == value)[0])+1
            if candidate[factual] != gold or stamp > prefix.turn or (rank > 2 and not mentions):
                raise ValueError(f'The selected ideal write was outside its legitimate candidate menu at {key}/{q}')
            records.append({'key': key, 'chosen_address': menu[q], 'written_slot': dialogue.slots[slot],
                            'reader_rank': rank, 'literal_mentions': mentions})
    if requests:
        raise ValueError('A proposed repair was absent from the original release')
    return {'verified_writes': records, 'assets': assets, 'original_development_digest': dev_stamp}


def run(data, output):
    original = gate.intake.read(FRONTIER)
    receipt = gate.intake.read(VERIFY)
    features = gate.intake.read(FEATURES.with_name('summary.json'))
    if (original['read_budget'] != 1 or receipt['frontier'] != sha(FRONTIER) or
            not receipt['replicated_raw_replay'] or features['training_features_archive'] != sha(FEATURES)):
        raise ValueError('The frozen one-read source evidence changed')
    seen = json.loads(gzip.decompress(FEATURES.read_bytes()))['seen_services']
    family = gate.intake.read(LAST_DEVELOPMENT)['family']
    rows = original['records']
    views = {'all': rows, 'unseen_service': [r for r in rows if r['key'][1] not in seen]}
    for name, panel in views.items():
        previous = original['views'][name]
        if len(panel) != previous['frames'] or len({r['key'][0] for r in panel}) != previous['dialogues']:
            raise ValueError('The previously frozen development views changed')
    results = {name: audit(panel, family) for name, panel in views.items()}
    requests = defaultdict(set)
    for view in results.values():
        narrow = view['modes']['reader_or_surface_one_write']
        witness = narrow.get('minimum_repair_witness', {})
        for repair in witness.get('changed_choices', ()):
            if repair['repair']:
                requests[tuple(repair['key'])].add(repair['address'])
    native = replay_repairs(data, {tuple(r['key']): r for r in rows}, requests)
    atomic_json(output, {'source': sha(__file__), 'response_frontier': sha(FRONTIER),
                'roster_receipt': sha(VERIFY), 'comparison_family_source': sha(LAST_DEVELOPMENT),
                'family': family, 'read_budget': 1, 'scope': 'oracle_on_previously_used_development',
                'views': results, 'native_replay': native})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
