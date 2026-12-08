"""Keep counts of companions and flight-quote capacity out of unchecked slots."""

import re

import numpy as np

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_argument_ownership as ownership
from . import edit_closure_sgd_flight_counts as counts
from . import edit_closure_sgd_itinerary_carrier as carrier
from . import edit_closure_sgd_unread_commitment as unread


COMPANION = re.compile(r"\b(" + ownership.NUMERAL + r")\s+(?:other |more |additional )?"
                       r"(?:team members?|colleagues?|companions?|friends?|co[ -]?workers?)\b")
CHECKED = re.compile(r"\b(?:bags?|luggage|baggage|suitcases?|carry[ -]?on|check(?:ed|ing)?[ -]+in)\b")
HEAD = r"(?:(?:can|could|would) (?:i|we|you) (?:get|offer|provide)|(?:is|would) (?:it|this|that)(?: be)? available)"
QUOTED_COUNT = re.compile(r"^\s*" + HEAD + r"(?: this| that| it)? for (" + ownership.NUMERAL + r") "
                          r"(?:person|people|passengers?|adults?)\s*\?\s*$")
CONFIRM_QUOTE = re.compile(r"^\s*(?:yes|yeah|yep|sure)[,. ]+for\b")
BEGIN = re.compile(r"\b(?:book|purchase|buy|reserve|want|need|find|search|look for)\b")
DECLINE = re.compile(r"\b(?:maybe|if|unless|not|or|instead)\b")
RETURN_REQUEST = re.compile(r"\b(?:round[ -]trip|return (?:flights?|date))\b")


def baggage(dialogue, turn, slot):
    domain = dialogue.domains[slot]
    conflicting = set()
    for line in dialogue.turns[:turn+1]:
        user, system = map(unread.preference.normalize, (line.user, line.system))
        if CHECKED.search(user) or CHECKED.search(system):
            return ()
        if itinerary.RESET.search(user) or itinerary.OFF_TASK.search(user):
            conflicting.clear()
            continue
        if not DECLINE.search(user):
            conflicting.update(counts.absolute(s) for s in COMPANION.findall(user))
    donors = tuple(i for i, v in enumerate(domain[2:], 2) if v in conflicting and v != '0')
    return (unread.Edit(slot, 0, donors, 'companion_count_is_not_checked_bags', turn),) if donors else ()


def quote_passengers(dialogue, turn, slot):
    domain = dialogue.domains[slot]
    units = unread.unit_names(dialogue)[slot]
    owned = False
    pending, confirmed = None, None
    latest_offer, reopened = None, False
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(unread.preference.normalize, (line.user, line.system))
        if itinerary.RESET.search(user) or itinerary.OFF_TASK.search(user):
            owned, reopened = False, False
            pending = confirmed = latest_offer = None
            continue
        if ((itinerary.DETAIL.search(system) or itinerary.CLOCK_TIME.search(system))
                and itinerary.FLIGHT.search(system) and not itinerary.NO_OFFER.search(system)):
            latest_offer = stamp
        present, value = unread.recap_count(user, domain, units, 'passengers')
        spoken, echo = unread.recap_count(system, domain, units, 'passengers')
        if ((present and BEGIN.search(user) and not counts.OPTION.search(user))
                or (unread.ASK_COUNT.search(system) and units.intersection(unread.TOKEN.findall(system))
                    and unread.BARE_COUNT.fullmatch(user))
                or (spoken and unread.RECAP.search(system) and unread.ACCEPTANCE.search(user))):
            owned = True
        if counts.PURCHASE.search(user) or itinerary.BOOK_REQUEST.search(user):
            owned = True
        if owned:
            pending = confirmed = None
            reopened = False
            continue
        if (pending is not None and stamp == pending[1]+1 and echo == pending[0]
                and CONFIRM_QUOTE.search(system) and not counts.OPTION.search(system)):
            confirmed, reopened = pending[0], False
        pending = None
        quote = QUOTED_COUNT.fullmatch(user)
        if quote is not None and latest_offer is not None and stamp-latest_offer <= 2:
            numeral = counts.absolute(quote[1])
            if numeral in domain[2:]:
                pending = domain.index(numeral), stamp
        if (confirmed is not None and RETURN_REQUEST.search(user) and carrier.REQUEST.search(user)
                and value is None and not counts.OPTION.search(user)):
            reopened = True
    if confirmed is None:
        return (), ()
    proposed = (unread.Edit(slot, 0, (confirmed,), 'quote_capacity_is_not_passenger_request', turn),)
    return proposed, proposed if reopened else ()


def proposals(dialogue, turn, history):
    if not dialogue.service.startswith('Flights_'):
        return (), (), ()
    logged = {k for s in dialogue.turns[:turn+1] for k in s.earlier_call}
    readable = {dialogue.slots[i] for i, _ in history}
    bags = baggage(dialogue, turn, dialogue.slots.index('number_checked_bags')) if (
        'number_checked_bags' in dialogue.slots and 'number_checked_bags' not in logged | readable) else ()
    quote = quote_passengers(dialogue, turn, dialogue.slots.index('passengers')) if (
        'passengers' in dialogue.slots and 'passengers' not in logged | readable) else ((), ())
    return bags, *quote


def compose(anchor, original, current, grid, paid, protected, edits):
    """Add one disjoint correction without exceeding the original two-write budget."""
    updated = unread.apply(current, grid, paid, protected, edits)
    existing = grid[original] != grid[current]
    additional = grid[current] != grid[updated]
    allowed = (~(existing & additional).any(axis=1) & (additional.sum(axis=1) <= 1)
               & ~additional[:, paid] & ((grid[anchor] != grid[updated]).sum(axis=1) <= 2))
    return np.where(allowed, updated, current)
