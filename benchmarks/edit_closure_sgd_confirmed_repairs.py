"""Apply compatible training-selected public repairs to an existing one-read table."""

from collections import Counter

import numpy as np

from . import edit_closure_sgd_bank_phase as bank_phase
from . import edit_closure_sgd_bank_recipient as bank_recipient
from . import edit_closure_sgd_booking_quantities as closure
from . import edit_closure_sgd_cabin_flexibility as cabin
from . import edit_closure_sgd_flight_counts as manifest
from . import edit_closure_sgd_offer_reference as offer
from . import edit_closure_sgd_purchase_deferral as deferral
from . import edit_closure_sgd_ticket_class as ticket


COMPONENTS = ('clear_recipient', 'restore_recipient', 'explicit_ticket', 'flexible_cabin', 'manifest', 'offer_reference')
MERGED = 'compatible_public_repairs'
MODES = (*COMPONENTS, MERGED)


def proposals(dialogue, prefix, history):
    turn = prefix.turn
    posterior = prefix.posterior
    service = dialogue.service
    result = dict.fromkeys(COMPONENTS, ())
    if service.startswith('Banks_'):
        result['clear_recipient'] = bank_phase.proposals(dialogue, turn, posterior)['reader_agreement']
        recipient, _ = bank_recipient.confirmed_recipient(dialogue, turn)
        if recipient is not None and posterior[recipient.slot].argmax() == recipient.value:
            result['restore_recipient'] = (recipient,)
    if service.startswith(('Flights_', 'Buses_')):
        result['explicit_ticket'] = ticket.proposals(dialogue, turn)['explicit_subtype']
    if service.startswith('Flights_'):
        result['flexible_cabin'] = cabin.proposals(dialogue, turn)['retain_flexible_cabin']
        result['manifest'] = manifest.proposals(dialogue, turn, posterior)['accepted_manifest']
        result['offer_reference'] = (deferral.proposals(dialogue, turn, history)['offer_confirmation'] or
                                     offer.proposals(dialogue, turn, history)['purchase_deferral'])
    return result


def merge(anchor, original, grid, dimensions, paid, results):
    """Merge edits evaluated from the same state, retaining it on conflict."""
    initial = grid[original]
    working = initial.copy()
    conflict = np.zeros(len(initial), dtype=bool)
    for codes in results:
        proposed = grid[codes]
        edits = proposed != initial
        conflict |= np.any(edits & (working != initial) & (proposed != working), axis=1)
        working[edits] = proposed[edits]
    if np.any(working[:, paid] != initial[:, paid]):
        raise ValueError('An unpaid repair attempted to overwrite the observed slot')
    comparison = grid[anchor].copy()
    comparison[:, paid] = initial[:, paid]
    excess = ((working != comparison).sum(axis=1) > 2) & ~conflict
    revised = np.ravel_multi_index(working.T, dimensions)
    return np.where(conflict | excess, original, revised), int(conflict.sum()), int(excess.sum())


def claim_outcomes(baseline, aligned, revised, paid, protected, claim):
    slot, value = claim.slot, claim.value
    current = baseline[:, slot]
    distance = (baseline != aligned).sum(axis=1) - (current != aligned[:, slot]) + (value != aligned[:, slot])
    conditions = (
        current == value,
        np.full(len(current), slot == paid),
        np.full(len(current), protected.get(slot, value) != value),
        ~np.isin(current, claim.prior),
        distance > 2,
    )
    names = ('already_present', 'paid_slot', 'protected_value', 'outside_original_values', 'write_cap')
    result = np.select(conditions, names, default='applied')
    if not np.array_equal(revised[:, slot] != current, result == 'applied'):
        raise ValueError('The evidence outcome did not agree with the component decoder')
    return Counter(result.tolist())


def tables(grid, dimensions, history, before, closed, protected, anchor_facts, edits):
    established = {**{e.slot: e.value for e in anchor_facts.edits}, **protected}
    panels = {name: [] for name in MODES}
    outcomes = {name: Counter() for name in COMPONENTS if edits[name]}
    conflicts = excess = 0
    for (paid, _), initial, current in zip(history, before, closed, strict=True):
        baseline = grid[current]
        aligned = grid[initial].copy()
        aligned[:, paid] = baseline[:, paid]
        aligned_codes = np.ravel_multi_index(aligned.T, dimensions)
        alternatives = [closure.apply(aligned_codes, current, grid, paid, established, edits[name])
                        for name in COMPONENTS]
        for name, revised in zip(COMPONENTS, alternatives, strict=True):
            if edits[name]:
                claim, = edits[name]
                outcomes[name].update(claim_outcomes(baseline, aligned, grid[revised], paid, established, claim))
        combined, bad, crowded = merge(aligned_codes, current, grid, dimensions, paid, alternatives)
        conflicts += bad
        excess += crowded
        for name, changed in zip(MODES, (*alternatives, combined), strict=True):
            final = grid[changed]
            changed_mask = final != baseline
            if (changed_mask[:, paid].any() or ((final != aligned).sum(axis=1) > 2).any()
                    or any(np.any(changed_mask[:, i] & (final[:, i] != v)) for i, v in established.items())):
                raise ValueError('A repaired table exceeded the original closed update limits')
            panels[name].append(changed)
    return panels, {'conflicting_responses': conflicts, 'over_budget_responses': excess}, outcomes
