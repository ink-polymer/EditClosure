"""Keep a flight offer separate from a resolved choice at a service boundary."""

import re

from . import edit_closure_sgd_accepted_itinerary as flight
from . import edit_closure_sgd_carrier_handoff as handoff
from . import edit_closure_sgd_enum_commitment as enum
from . import edit_closure_sgd_offer_binding as binding
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('confirmed_option', 'linked_request', 'answered_handoff')
ACK = re.compile(r"^\s*(?:okay\b|ok\b|fine\b|alright\b|great\b|i see\b|got it\b|"
                 r"that(?:'s| is| sounds) (?:fine|good|great|perfect)\b|that (?:works|will work)\b)")
CLOSE = re.compile(r"^\s*(?:(?:okay|ok|alright|great|fine|perfect|cool)(?: then)?[,.! ]*)?"
                   r"(?:thank you|thanks)(?: for (?:your help|the information|the details))?[.! ]*$")
ASK_DETAIL = re.compile(
    r"\b(?:when|where|what time)\b[^.!?]*\b(?:flights?|arriv\w*|land\w*|depart\w*|"
    r"leav\w*|take off|get (?:there|to))\b[^.!?]*\?|"
    r"\b(?:which airport|what airport|how many (?:stops|layovers)|"
    r"does (?:it|this flight|the flight) have)\b[^.!?]*\?"
)
MORE = re.compile(r"\b(?:something (?:else|different)|anything else|find (?:some )?alternatives?|"
                  r"(?:any|some) other flights?|more options|another (?:one|trip|flight|search)|"
                  r"switch(?:ing)? (?:to|the)|try another|what else)\b")
CLOCK = re.compile(r'\b\d{1,2}:\d{2}\s*(?:a\.?m\.?|p\.?m\.?)?\b')
NEXT_TASK = re.compile(r'\b(?:one|two|three|four|[1-9][0-9]*) (?:hotel )?rooms?\b|'
                       r'\b(?:my|the) (?:checking|savings) (?:account )?balance\b')
LOCATION = re.compile(r'\b(?:in|near|around) (?:that area|the same area|the destination)\b|'
                      r'\b(?:there|that destination)\s*(?:too|as well|now|please)?[.!? ]*$')


def proposals(dialogue, turn):
    choices = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Flights_'):
        return choices
    slots = [i for i, name in enumerate(dialogue.slots) if name in ('airline', 'airlines')]
    if len(slots) != 1:
        return choices
    slot, = slots
    domain = dialogue.domains[slot]
    labels = {i: tuple(flight.TOKEN.findall(v)) for i, v in enumerate(domain[2:], start=2)}
    offer = pending = resolved = None
    for at, line in enumerate(dialogue.turns[:turn+1]):
        system, user = map(flight.normalize, (line.system, line.user))
        mentioned = flight.positive_values(system, labels)
        clock = bool(handoff.CLOCK.search(system) or CLOCK.search(system))
        price = bool(handoff.PRICE.search(system))
        qualified = (flight.FLIGHT.search(system) or price) and (clock or price and flight.DETAIL.search(system))
        if (len(mentioned) > 1 or flight.ALTERNATIVE.search(system) or flight.NO_OFFER.search(system)
                or flight.OFF_TASK.search(system)):
            offer = pending = resolved = None
        elif len(mentioned) == 1 and qualified and not flight.HEDGE.search(flight.SUITABILITY.sub('found flights', system)):
            value, = mentioned
            offer, pending, resolved = (value, at), None, None
        elif (mentioned and (offer is None or mentioned != {offer[0]})) or flight.NEW_OFFER.search(system):
            offer = pending = resolved = None

        if offer is None:
            continue
        value, origin = offer
        if (at-origin > 4 or flight.RESET.search(user) or flight.REJECT.search(user) or MORE.search(user)
                or flight.NEW_OFFER.search(user) or flight.positive_values(user, labels)-{value}):
            offer = pending = resolved = None
            continue
        if pending == at-1 and (clock or handoff.DETAIL_ANSWER.search(system)):
            resolved = at
        pending = at if (ASK_DETAIL.search(user) or binding.FOLLOW_UP.search(user)
                         or handoff.DETAIL_QUESTION.search(user)) else None
        transfer = bool(handoff.HANDOFF.search(user) or NEXT_TASK.search(user))
        if at == turn and not flight.HEDGE.search(user):
            clear_confirmation = bool(flight.POSITIVE.search(user) or flight.BOOK_REQUEST.search(user)
                                      or enum.ASSENT.search(user) and flight.BOOK_QUESTION.search(system))
            anchored = at == origin or resolved is not None and at-resolved <= 1
            acknowledgement = bool(ACK.search(user))
            acceptance = clear_confirmation or anchored and bool(CLOSE.fullmatch(user.strip()))
            acceptance &= pending is None and not transfer
            linked = transfer and pending is None and anchored and bool(LOCATION.search(user) or acknowledgement)
            answered = transfer and pending is None and resolved is not None and at-resolved <= 1
            # The question itself grants access to an offer's details. It does not select its airline.
            accepted = (acceptance, acceptance or linked, acceptance or linked or answered)
            edit = (Edit(slot, value, (0, 1), 'public_airline_choice', origin),)
            choices = {name: edit if allowed else () for name, allowed in zip(MODES, accepted, strict=True)}
        if transfer:
            offer = pending = resolved = None
    return choices
