"""Interpret a single logged passenger return within its active flight request."""

import re

import numpy as np

from . import edit_closure_sgd_booking_quantities as closure
from . import edit_closure_sgd_flight_counts as counts
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('current_call', 'live_call', 'witnessed_read', 'live_call_and_request')
REQUEST = re.compile(r'\b(?:need|want|require|book|buy|purchase|reserve|find|change|make (?:that|it))\b')
PASSENGER = re.compile(rf'\b({counts.COUNT})\s+(?:(?:one[- ]way|round[- ]trip|flight|economy|'
                       r'business|premium economy)\s+)?(?:passengers?|adults?|seats?|tickets?)\b')
GROUP = re.compile(rf'\b(?:we (?:are|will be)|there (?:are|will be)(?: only)?|(?:going|travel(?:l)?ing) with|party of) '
                   rf'({counts.COUNT}) (?:people|persons?|adults?|passengers?)\b')
TICKETS = re.compile(r'\b(?:seats?|tickets?)\b')
NONFLIGHT = re.compile(r'\b(?:bus|train|event|movie|concert|show)\b')
REOPEN = re.compile(r'\b(?:new|another|different) (?:flight|trip|itinerary|booking)\b|'
                    r'\b(?:start over|cancel (?:the |my |this )?(?:flight|booking|reservation))\b')
QUOTE = re.compile(r'\b(?:how many|how much|would it|is it|are there|per person|per passenger|available for)\b')
AMBIGUOUS = re.compile(r'\b(?:or|if|unless|maybe|at (?:least|most)|up to|more|fewer|not|instead of)\b')


def passenger_request(user):
    """Accept exact flight quantities within their local clause."""
    values = set()
    for clause, _ in counts.revisions.persistent.clauses(user):
        found = list(PASSENGER.finditer(clause))
        groups = GROUP.findall(clause)
        if not (groups or (found and REQUEST.search(clause))) or QUOTE.search(clause):
            continue
        if TICKETS.search(clause) and NONFLIGHT.search(clause):
            continue
        if AMBIGUOUS.search(clause):
            return True, set()
        values.update(counts.absolute(v) for v in [*groups, *(m[1] for m in found)])
    return bool(values), values


def scope(dialogue, turn, history):
    """Track public request ownership and legal call stamps without reading their values."""
    if not dialogue.service.startswith('Flights_') or 'passengers' not in dialogue.slots:
        return None, {}, ()
    slot = dialogue.slots.index('passengers')
    domain = dialogue.domains[slot]
    stamped = {i for paid, i in history if paid == slot}
    active = None
    last_declaration = -1
    latest_call = None
    committed = None
    for i, item in enumerate(dialogue.turns[:turn+1]):
        if i in stamped:
            latest_call = i
            committed = active
        user = counts.unread.preference.normalize(item.user)
        reset = counts.revisions.numeric.RESET.search(user) or counts.unread.preference.REOPEN.search(user) or REOPEN.search(user)
        if reset:
            latest_call = committed = active = None
            last_declaration = i
            user = user[reset.end():].lstrip(' ,.!?;')
        declared, values = passenger_request(user)
        if declared:
            last_declaration = i
            active = (domain.index(next(iter(values))), i) if len(values) == 1 and values <= set(domain[2:]) else None
    addresses = {}
    if latest_call is not None:
        revision = last_declaration >= latest_call and (not active or not committed or active[0] != committed[0])
        if not revision:
            addresses[latest_call] = None if committed is None else committed[0]
    edits = ()
    if addresses and committed is not None and active is not None and active[0] == committed[0]:
        value, stamp = active
        edits = (Edit(slot, value, tuple(i for i in range(len(domain)) if i != value), 'logged_passenger_request', stamp),)
    return slot, addresses, edits


def tables(visible, turn, history, grid, original, anchors, protected, evidence):
    """Change only the paid-read interpretation, or a separate licensed unread field."""
    slot, addresses, edits = evidence
    if slot is None or not addresses:
        return dict.fromkeys(MODES, original)
    proposals = {mode: [] for mode in MODES}
    for (paid, stamp), current, before in zip(history, original, anchors, strict=True):
        if paid == slot and stamp in addresses and paid not in protected:
            readouts = np.arange(2, len(current)+2)
            asserted = addresses[stamp]
            mask = np.ones(len(current), dtype=bool) if asserted is None else readouts == asserted
            base = grid[current].copy()
            base[mask, paid] = readouts[mask]
            updated = np.ravel_multi_index(base.T, tuple(map(len, visible.domains)))
            proposals['current_call'].append(updated if stamp == turn else current)
            proposals['live_call'].append(updated)
            proposals['witnessed_read'].append(updated if asserted is not None else current)
            proposals['live_call_and_request'].append(updated)
        else:
            fixed = closure.apply(before, current, grid, paid, protected, edits)
            proposals['current_call'].append(current)
            proposals['live_call'].append(current)
            proposals['witnessed_read'].append(current)
            proposals['live_call_and_request'].append(fixed)
    return proposals
