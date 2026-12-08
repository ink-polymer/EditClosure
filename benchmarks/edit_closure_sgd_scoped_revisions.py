"""Compile scoped category and itinerary revisions from the public prefix."""

import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_boolean_evidence as boolean_evidence
from . import edit_closure_sgd_boolean_requests as boolean
from . import edit_closure_sgd_enum_commitment as enum
from . import edit_closure_sgd_itinerary_carrier as carrier
from . import edit_closure_sgd_request_act as request
from . import edit_closure_sgd_unread_commitment as unread


CATEGORY_SLOTS = frozenset(('category', 'event_type'))
REQUEST = re.compile(r"^\s*(?:how about|what about|i (?:want|need|would like|prefer)|please (?:find|show|recommend))\b")
REPLACE = re.compile(r"^\s*(?:how about|what about|actually|instead|maybe)\b")
HEDGE = re.compile(r"\b(?:or|if|unless|whether|might|except|don't|do not)\b")
TENTATIVE = re.compile(r"^\s*maybe\s+(?:a|an|some)\s+")
CARRY = re.compile(r"\b(?:the same flight|the flight (?:above|we (?:discussed|were discussing))|"
                   r"(?:we|you) (?:discussed|were discussing) earlier|the one (?:above|we discussed))\b")
RETURN = re.compile(r"\b(?:return(?:ing)? flights?|round[ -]trip|return (?:date|leaves?|departs?))\b")
ACK = re.compile(r"^\s*(?:ok(?:ay)?|yes|yep|that sounds (?:good|great)|that works)[.!, ]*(?:thank you|thanks)?[.! ]*$")
CLOSE = re.compile(r"^\s*(?:(?:no|nope|okay)[,. ]+)?(?:that(?:'s| is| will be) all|thanks|thank you)"
                   r"(?:[,. ]+(?:thank you|thanks))*[.! ]*$")


def category_requests(dialogue, turn):
    slots = tuple(i for i, s in enumerate(dialogue.slots) if s in CATEGORY_SLOTS)
    if not dialogue.service.startswith(('Travel_', 'Events_')) or len(slots) != 1:
        return (), ()
    slot, = slots
    domain = dialogue.domains[slot]
    labels = {i: tuple(enum.TOKEN.findall(v)) for i, v in enumerate(domain[2:], 2)}
    user = request.preference.normalize(dialogue.turns[turn].user)
    tracked, scoped = [], False
    for clause, _ in request.persistent.clauses(user):
        found = itinerary.positive_values(clause, labels)
        if HEDGE.search(clause) or len(found) > 1:
            return (), ()
        if not found:
            continue
        requested = bool(REQUEST.search(clause) or request.action_request(clause) is not None)
        if requested and not itinerary.HEDGE.search(clause):
            (value,) = found
            if tracked and tracked[-1] != value and not REPLACE.search(clause):
                return (), ()
            tracked.append(value)
            scoped = bool(REPLACE.search(clause))
        elif scoped and TENTATIVE.search(clause):
            (value,) = found
            if len(tracked) != 1:
                return (), ()
            tracked.append(value)
        elif tracked:
            return (), ()
    if not tracked:
        return (), ()
    old, new = tracked[0], tracked[-1]
    if len(set(tracked)) == 1:
        # Preserve nonblank labels unless an explicit contrast named them.
        exact = (unread.Edit(slot, new, (0,), 'scoped_category_request', turn),)
        return exact, exact
    if len(tracked) != 2:
        return (), ()
    choice = (unread.Edit(slot, new, (0, old), 'contrastive_category_revision', turn),)
    second_is_tentative = any(TENTATIVE.search(c) for c, _ in request.persistent.clauses(user))
    return (() if second_is_tentative else choice), choice


def flight_revision(dialogue, turn):
    slots = tuple(i for i, s in enumerate(dialogue.slots) if s in ('airline', 'airlines'))
    if not dialogue.service.startswith('Flights_') or len(slots) != 1:
        return ()
    slot, = slots
    domain = dialogue.domains[slot]
    labels = {i: tuple(enum.TOKEN.findall(v)) for i, v in enumerate(domain[2:], 2)}
    previous, directed, active = set(), set(), None
    return_at = None
    for at, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(itinerary.normalize, (line.user, line.system))
        if itinerary.RESET.search(user) or itinerary.OFF_TASK.search(user) or itinerary.NO_OFFER.search(system):
            previous, directed, active, return_at = set(), set(), None, None
            continue
        if carrier.RETURN.search(user) and carrier.REQUEST.search(user) and not HEDGE.search(user):
            return_at = at
        named = itinerary.positive_values(system, labels)
        requested = enum.explicit(user, labels, True)
        if requested:
            directed.update(requested)
        if (itinerary.NEW_OFFER.search(system) or active is not None and named-{active[0]}
                or itinerary.REJECT.search(user) and not CLOSE.fullmatch(user)
                or itinerary.NEW_OFFER.search(user) or requested and active is not None and requested != {active[0]}):
            active = None
        if active is not None and not (CLOSE.fullmatch(user) or ACK.fullmatch(user)):
            active = None
        if len(named) == 1:
            value, = named
            if (value in previous and return_at is not None and 0 < at-return_at <= 3 and RETURN.search(system)
                    and CARRY.search(system) and ACK.fullmatch(user) and not HEDGE.search(system)):
                active = value, tuple(sorted(previous-{value}-directed)), at
            if itinerary.FLIGHT.search(system) and itinerary.DETAIL.search(system) and not HEDGE.search(system):
                previous.update(named)
    if active is None:
        return ()
    value, stale, at = active
    user = itinerary.normalize(dialogue.turns[turn].user)
    if turn > at and (turn-at > 2 or not (CLOSE.fullmatch(user) or ACK.fullmatch(user))):
        return ()
    if directed-{value}:
        return ()
    return (unread.Edit(slot, value, (0, 1, *stale), 'same_flight_return_confirmation', at),)


def receipts(dialogue, turn, history, allow_tentative):
    """Use only explicit prior requests aligned to an observed call field's timestamp."""
    concepts = boolean_evidence.concepts(dialogue)
    fee = next((i for i in concepts if dialogue.slots[i] == 'free_entry'), None)
    stamps = {}
    for read in map(tuple, history):
        slot, stamp = read
        if not 0 < stamp <= turn or dialogue.slots[slot] not in dialogue.turns[stamp].earlier_call:
            continue
        category = category_requests(dialogue, stamp-1)[allow_tentative]
        candidates = {e.value for e in category if e.slot == slot}
        if slot in concepts:
            user = request.preference.normalize(dialogue.turns[stamp-1].user)
            typed = boolean.request_claims(user, concepts, fee)
            if slot in typed:
                candidates.add(dialogue.domains[slot].index(str(typed[slot]).lower()))
        if len(candidates) == 1:
            stamps[read] = candidates.pop()
    return stamps
