"""Track the accepted flight separately from the next service request."""

import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_offer_binding as binding
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('direct_ack', 'answered_detail', 'acknowledged_handoff', 'linked_handoff')
CLOCK = re.compile(r'\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b')
PRICE = re.compile(r'\$\s*\d|\b\d+\s+dollars?\b')
DETAIL_QUESTION = re.compile(r"\b(?:when|where|what time) (?:does|will) (?:the flight|it)\b|"
                             r"\b(?:which|what(?:'s| is the)?) (?:departure |arrival )?(?:airport|terminal|"
                             r"(?:departure|arrival) time)\b|\bfor how many passengers\b|"
                             r"\bwhat(?:'s| is) the (?:flight's )?(?:departure|arrival) time\b")
DETAIL_ANSWER = re.compile(r'\b(?:airport|terminal|same day|next day|passengers?|depart\w*|arriv\w*|land\w*)\b')
ACK = r"(?:ok(?:ay)?|alright|fine|great|cool|sounds (?:fine|good|great)|good to know|that(?:'s| is) fine|that works)"
CLOSURE = r"(?:that(?:'s| is| will be| would be) all(?: i (?:need|needed|want))?|that(?:'s| is) enough|that(?:'s| is) everything)"
THANKS = r"(?:thank you|thanks)(?: (?:very much|a lot|for (?:your help|these details)))?"
ACK_START = re.compile(r'^\s*(?:hmm[, ]+)?'+ACK+r'\b')
ACK_ONLY = re.compile(r'^\s*(?:hmm[, ]+)?(?:(?:'+ACK+r'|'+CLOSURE+r'|'+THANKS+r')\s*[.,!]*\s*)+$')
NEW_REQUEST = re.compile(r'\b(?:something else|something different|other flights?|anything else|another one|'
                         r'look for more|what else|different time|change (?:my|the|that)|never mind)\b')
HANDOFF = re.compile(r'\b(?:check|tell me|show me)\b[^.!?]*\bbalance\b|'
                     r'\b(?:look for|look at|search for|find|get|need|want|book|reserve)\b[^.!?]*'
                     r'\b(?:hotels?|hotel rooms?|rooms? at a hotel|rental cars?|car rentals?|restaurants?)\b|'
                     r'\bwhat about hotels?\b')
DEPENDENT_DESTINATION = re.compile(r'\b(?:there|that area|the area|over there|where (?:it|the flight) lands)\b')


def proposals(dialogue, turn, history):
    output = dict.fromkeys(MODES, ())
    slots = [i for i, name in enumerate(dialogue.slots) if name in ('airline', 'airlines')]
    if not dialogue.service.startswith('Flights_') or len(slots) != 1:
        return output
    slot, = slots
    if any(i == slot for i, _ in history):
        return output
    labels = {i: tuple(itinerary.TOKEN.findall(v)) for i, v in enumerate(dialogue.domains[slot][2:], 2)}
    offer, question = None, None
    for at, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(itinerary.normalize, (item.user, item.system))
        names = itinerary.positive_values(system, labels)
        if (len(names) > 1 or itinerary.ALTERNATIVE.search(system) or itinerary.NO_OFFER.search(system)
                or itinerary.OFF_TASK.search(system)):
            offer = question = None
        elif (len(names) == 1 and (itinerary.FLIGHT.search(system) or PRICE.search(system))
              and CLOCK.search(system) and (PRICE.search(system) or itinerary.DETAIL.search(system))
              and not itinerary.HEDGE.search(itinerary.SUITABILITY.sub('found flights', system))):
            value, = names
            offer, question = (value, at), None
        elif itinerary.NEW_OFFER.search(system) or (names and offer is not None and names != {offer[0]}):
            offer = question = None

        if offer is None:
            continue
        value, stamp = offer
        if (itinerary.RESET.search(user) or itinerary.REJECT.search(user) or itinerary.NEW_OFFER.search(user)
                or NEW_REQUEST.search(user) or itinerary.positive_values(user, labels) - {value}):
            offer = question = None
            continue
        if at - stamp > 4:
            offer = question = None
            continue
        direct = at == stamp
        answer = question == at - 1 and bool(DETAIL_ANSWER.search(system) or CLOCK.search(system))
        asks = bool(binding.FOLLOW_UP.search(user) or DETAIL_QUESTION.search(user))
        question = at if asks and not itinerary.HEDGE.search(user) else None
        handoff = bool(HANDOFF.search(user))
        if at == turn and not itinerary.HEDGE.search(user):
            ack = bool(ACK_ONLY.fullmatch(user.strip()) or itinerary.POSITIVE.search(user)
                       or itinerary.BOOK_REQUEST.search(user))
            direct_ack = direct and ack and not handoff
            detail_ack = answer and ack and not handoff
            acknowledged = handoff and (direct or answer) and bool(ACK_START.search(user))
            linked = handoff and (direct or answer) and bool(DEPENDENT_DESTINATION.search(user))
            cases = (direct_ack, direct_ack or detail_ack, direct_ack or detail_ack or acknowledged,
                     direct_ack or detail_ack or acknowledged or linked)
            edit = (Edit(slot, value, (0, 1), 'public_carrier_handoff', stamp),)
            output = {mode: edit if applicable else () for mode, applicable in zip(MODES, cases, strict=True)}
        if handoff:
            offer = question = None
    return output
