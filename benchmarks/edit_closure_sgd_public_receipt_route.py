"""Route a single SGD read using public state and clean-response witnesses."""

import re

import numpy as np

from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_preference_scope as preference
from . import edit_closure_sgd_witness_route as witness


MODES = ('all_receipts', 'uniform_and_rotation')
_HOTEL_REQUEST = re.compile(r'\b(?:how about|find|search for|look for|need|want|looking for)\b.*\bhotels?\b')
_ROOMS = re.compile(r'\b(\d+|one|two|three|four|five)\s+(?:available\s+)?rooms?\b')
_EVENT_REQUEST = re.compile(r'\b(?:find|search|look|want|wish|need|show|watch)\b')
_SPORTS = re.compile(r'\b(?:sports? events?|match events?)\b')
_MUSIC = re.compile(r'\b(?:music events?|concerts?)\b')
_HEDGE = re.compile(r'\b(?:if|maybe|unless|or|not|no|do(?:es)? not|at least|at most|between|more than|less than)\b')


def evidence(dialogue, turn, history):
    """Return terminal constraints and separately timestamped historical receipt support."""
    service = dialogue.service.rsplit('_', 1)[0]
    role = 'number_of_rooms' if service == 'Hotels' else 'category' if service == 'Events' else None
    if role not in dialogue.slots:
        return {}, {}
    slot = dialogue.slots.index(role)
    domain = dialogue.domains[slot]
    current = None
    followed = False
    receipts = {}
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        if current and 0 < stamp-current[1] <= 2 and role in item.earlier_call:
            followed = True
            receipts[slot, stamp] = current[0]
        user = preference.normalize(item.user)
        if revisions.numeric.RESET.search(user) or preference.REOPEN.search(user):
            current, followed = None, False
        for clause, _ in revisions.persistent.clauses(user):
            if service == 'Hotels':
                raw = _ROOMS.findall(clause)
                values = {revisions.numeric.CARDINALS.get(s, s) for s in raw}
                scoped = bool(_HOTEL_REQUEST.search(clause))
            else:
                values = {name for name, pattern in (('sports', _SPORTS), ('music', _MUSIC)) if pattern.search(clause)}
                scoped = bool(_EVENT_REQUEST.search(clause))
            if not values:
                continue
            hedged = bool(_HEDGE.search(clause))
            if current and values == {domain[current[0]]} and not hedged:
                continue
            current, followed = None, False
            if scoped and len(values) == 1 and not hedged:
                value, = values
                if value in domain[2:]:
                    current = domain.index(value), stamp
    terminal = {slot: current[0]} if current and followed else {}
    if service == 'Events' and 'number_of_seats' in dialogue.slots:
        count_slot = dialogue.slots.index('number_of_seats')
        _, active, confirmed, _, _ = revisions.trace(dialogue, turn)
        logged, recap = witness.transaction_values(dialogue, turn, active)
        if count_slot in logged or count_slot in recap:
            terminal[count_slot] = active[count_slot].value
        for i, stamp in history:
            if i != count_slot or stamp == 0:
                continue
            _, active_then, confirmed_then, _, _ = revisions.trace(dialogue, stamp-1)
            if (fact := active_then.get(i)) is not None and (i in confirmed_then or stamp-fact.turn <= 2):
                receipts[i, stamp] = fact.value
    return terminal, {q: receipts[q] for read in history if (q := tuple(read)) in receipts}


def choose(tables, states, history, reference, terminal, receipts, margin):
    """Weakly dominate the old address on every compatible target under each original channel."""
    best = dict.fromkeys(MODES, (margin, reference))
    if not terminal:
        return {m: reference for m in MODES}
    fixed = np.asarray(tables[reference])
    for q, table in enumerate(tables):
        if q == reference or np.array_equal(table, fixed):
            continue
        targets = np.union1d(fixed, table)
        credible = witness.allowed_states(states[targets], terminal, exact=True)
        if not credible.any():
            continue
        old = fixed[:, None] == targets[credible]
        new = np.asarray(table)[:, None] == targets[credible]
        gain_count = len(old)*new.sum(axis=0)-len(new)*old.sum(axis=0)
        uniform_gain = gain_count/(len(old)*len(new))
        strict = new.all(axis=0).astype(int)-old.any(axis=0)
        old_support = receipts.get(tuple(history[reference]))
        new_support = receipts.get(tuple(history[q]))
        old_clean = old if old_support is None else old[[old_support-2]]
        new_clean = new if new_support is None else new[[new_support-2]]
        old_rotated = old if old_support is None else old[[(old_support-1) % len(old)]]
        new_rotated = new if new_support is None else new[[(new_support-1) % len(new)]]
        clean = new_clean.all(axis=0).astype(int)-old_clean.any(axis=0)
        rotation = new_rotated.all(axis=0).astype(int)-old_rotated.any(axis=0)
        admissible = ((strict >= 0).all(), (clean >= 0).all() and (gain_count >= 0).all() and (rotation >= 0).all())
        for mode, safe, delta in zip(MODES, admissible, (strict, clean), strict=True):
            score = float(np.mean(.75*delta+.25*uniform_gain))
            if safe and score > best[mode][0]:
                best[mode] = score, q
    return {m: chosen for m, (_, chosen) in best.items()}
