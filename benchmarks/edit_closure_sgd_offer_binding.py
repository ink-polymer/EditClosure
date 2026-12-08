"""Bind offer-specific follow-ups to the most recent visible flight offer."""

import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_cabin_commitment as cabin
from . import edit_closure_sgd_itinerary_carrier as known_carrier
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('follow_up', 'follow_up_and_revision', 'offer_close', 'confirmed_follow_up', 'unspecified_cabin')
CARRIER_MODES = MODES[:-1]
FOLLOW_UP = re.compile(
    r"\b(?:which|what) (?:airport|terminal)\b|"
    r"\b(?:does|would|will) (?:it|that flight|this flight) (?:arrive|depart|land|leave|take off)\b|"
    r"\b(?:when|where|what time) (?:does|would|will) (?:it|the flight|this flight|that flight)\b|"
    r"\b(?:departure|arrival|destination) (?:airport|terminal)\b")
ITINERARY_REQUEST = re.compile(r'\b(?:round[ -]trip|return date|return flights?)\b')
MODIFY = re.compile(r'\b(?:change|make|switch|need|want|find|how about)\b')
SUITABLE = re.compile(r'\b(?:this|that|the) flight (?:seems?|looks?) like a good fit\b')
NEGATIVE = re.compile(r"\b(?:don't|do not|not interested|other than|instead|whether)\b")
OTHER = re.compile(r'\b(?:something (?:else|different)|different (?:airline|flight)|(?:new|another) search)\b')
PRICE_FOCUS = re.compile(r'\b(?:cheapest|lowest (?:price|fare)|least expensive|whatever is cheapest)\b')
FLEXIBLE = re.compile(r"\b(?:anything (?:is fine|works)|whatever (?:you (?:find|have)|is (?:fine|available))|"
                      r"(?:it )?(?:doesn't|does not) matter|no preference)\b")
CABIN_QUESTION = re.compile(r'\b(?:what|which|any) (?:seating |flight |ticket )?(?:class|cabin)\b')


def carrier_bindings(dialogue, turn, history):
    updates = dict.fromkeys(CARRIER_MODES, ())
    slots = [i for i, name in enumerate(dialogue.slots) if name in ('airline', 'airlines')]
    if len(slots) != 1:
        return updates
    slot, = slots
    if any(i == slot for i, _ in history):
        return updates
    domain = dialogue.domains[slot]
    labels = {i: tuple(itinerary.TOKEN.findall(name)) for i, name in enumerate(domain[2:], 2)}
    offered = focused = None
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(itinerary.normalize, (line.user, line.system))
        names = itinerary.positive_values(system, labels)
        if (len(names) > 1 or itinerary.ALTERNATIVE.search(system) or itinerary.NO_OFFER.search(system)
                or itinerary.OFF_TASK.search(system)):
            offered = focused = None
        elif (len(names) == 1 and itinerary.FLIGHT.search(system)
              and (itinerary.DETAIL.search(system) or itinerary.CLOCK_TIME.search(system))
              and not itinerary.HEDGE.search(itinerary.SUITABILITY.sub('found flights', system))):
            value, = names
            if offered is None or offered[0] != value or itinerary.NEW_OFFER.search(system):
                focused = None
            offered = value, stamp
        elif itinerary.NEW_OFFER.search(system) or (names and (offered is None or names != {offered[0]})):
            offered = focused = None

        if offered is None:
            continue
        value, offered_at = offered
        if (itinerary.RESET.search(user) or itinerary.REJECT.search(user) or itinerary.NEW_OFFER.search(user)
                or itinerary.OFF_TASK.search(user) or OTHER.search(user)
                or itinerary.positive_values(user, labels)-{value}):
            offered = focused = None
            continue
        if itinerary.HEDGE.search(user) or NEGATIVE.search(user):
            focused = None
            continue
        if stamp-offered_at <= 2 and FOLLOW_UP.search(user):
            focused = stamp
        if stamp != turn:
            continue
        edit = (unread.Edit(slot, value, (0, 1), 'public_offer_binding', stamp),)
        if focused is not None and stamp-focused <= 2 and stamp-offered_at <= 4:
            accepts = itinerary.POSITIVE.search(user) or itinerary.BOOK_REQUEST.search(user) or SUITABLE.search(user)
            revises = ITINERARY_REQUEST.search(user) and MODIFY.search(user)
            if FOLLOW_UP.search(user):
                updates['follow_up'] = updates['follow_up_and_revision'] = edit
            elif accepts or revises:
                updates['follow_up_and_revision'] = updates['confirmed_follow_up'] = edit
        if stamp == offered_at and known_carrier.FINISHED.fullmatch(user.strip()):
            updates['offer_close'] = edit
    return updates


def cabin_indifference(dialogue, turn, history):
    slots = [i for i, name in enumerate(dialogue.slots) if name in cabin.cabin.CABIN_SLOTS]
    if len(slots) != 1:
        return ()
    slot, = slots
    if any(i == slot for i, _ in history):
        return ()
    schema = cabin.preference.schema(dialogue)
    if slot not in schema:
        return ()
    _, labels, any_code = schema[slot]
    pending = None
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(itinerary.normalize, (line.user, line.system))
        if (itinerary.RESET.search(user) or itinerary.NEW_OFFER.search(user) or OTHER.search(user)
                or cabin.enum.explicit(user, labels, longest=True) or cabin.unread.alternatives(user, labels)):
            pending = None
        # A preference question licenses a scoped reply, including an explicit price-only preference.
        if (CABIN_QUESTION.search(system) and cabin.cabin._PREFERENCE_ASK.search(system)
                and not (itinerary.HEDGE.search(user) or NEGATIVE.search(user))
                and not cabin.unread.alternatives(user, labels)
                and (FLEXIBLE.search(user) or PRICE_FOCUS.search(user))):
            pending = stamp
    if pending is None or turn-pending > 2:
        return ()
    return (unread.Edit(slot, any_code, (0,), 'scoped_cabin_indifference', pending),)


def proposals(dialogue, turn, history):
    if not dialogue.service.startswith('Flights_'):
        return dict.fromkeys(MODES, ())
    return {**carrier_bindings(dialogue, turn, history),
            'unspecified_cabin': cabin_indifference(dialogue, turn, history)}
