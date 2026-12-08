"""Keep quantities tied to the noun and request that introduced them."""

import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_flight_count_ownership as ownership
from . import edit_closure_sgd_flight_counts as flight
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('room_request', 'baggage_request', 'capacity_question')
ITINERARY_DETAIL = re.compile(r'^\s*(?:when|where|what (?:time|airport))\b')
UNIT_FARE = re.compile(r'\bper (?:person|passenger|ticket)\b')


def room_request(dialogue, turn, history):
    slot = dialogue.slots.index('number_of_rooms')
    domain = dialogue.domains[slot]
    user = unread.preference.normalize(dialogue.turns[turn].user)
    _, stars = unread.recap_count(user, domain, {'star', 'stars'}, 'star_rating')
    if stars is None:
        return ()
    claim = revisions.trace(dialogue, turn)[1].get(slot)
    if (claim is None or claim.source != 'explicit_user' or claim.value == stars
            or not any(i == slot and stamp > claim.turn for i, stamp in history)):
        return ()
    return (unread.Edit(slot, claim.value, (stars,), 'room_count_cannot_inherit_star_rating', claim.turn),)


def capacity_question(dialogue, turn, history):
    if turn < 2:
        return ()
    slot = dialogue.slots.index('passengers')
    domain = dialogue.domains[slot]
    lines = dialogue.turns[:turn+1]
    user = unread.preference.normalize(lines[-1].user)
    count = ownership.QUOTED_COUNT.fullmatch(user)
    if (count is None or any(i == slot for i, _ in history)
            or any('passengers' in line.earlier_call for line in lines)):
        return ()
    inquiry = unread.preference.normalize(lines[-2].user)
    quote = unread.preference.normalize(lines[-2].system)
    if not (ITINERARY_DETAIL.search(inquiry) and UNIT_FARE.search(quote) and itinerary.FLIGHT.search(quote)):
        return ()
    units = unread.unit_names(dialogue)[slot]
    for line in lines[:-1]:
        statement = unread.preference.normalize(line.user)
        known, _ = unread.recap_count(statement, domain, units, 'passengers')
        if known or flight.PURCHASE.search(statement):
            return ()
    value = flight.absolute(count[1])
    return (unread.Edit(slot, 0, (domain.index(value),), 'itinerary_capacity_question', turn),) if value in domain[2:] else ()


def proposals(dialogue, turn, history):
    edits = dict.fromkeys(MODES, ())
    if dialogue.service.startswith('Hotels_') and 'number_of_rooms' in dialogue.slots:
        edits['room_request'] = room_request(dialogue, turn, history)
    if dialogue.service.startswith('Flights_'):
        if 'number_checked_bags' in dialogue.slots:
            edits['baggage_request'] = flight.bags_proposal(dialogue, turn)
        if 'passengers' in dialogue.slots:
            edits['capacity_question'] = capacity_question(dialogue, turn, history)
    return edits
