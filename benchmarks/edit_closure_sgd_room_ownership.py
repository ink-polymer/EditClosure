"""Bind hotel room counts to typed requests and acknowledged booking summaries."""

import re

from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_hotel_room_scope as hotel
from . import edit_closure_sgd_party_scope as party
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('explicit_rooms', 'accepted_recaps', 'cross_service_clear')
CARDINALS = revisions.numeric.CARDINALS
NUMBER = r'(?:\d+|' + '|'.join(CARDINALS) + r')'
ROOMS = re.compile(
    rf'(?<![\w.\-/])(?P<count>{NUMBER})\s+(?:different\s+)?'
    rf'(?:(?:{NUMBER}[- ]star\s+)?hotel\s+)?rooms?\b(?!\s+types?\b)'
)
ALTERNATIVE = re.compile(rf'\b{NUMBER}\s+or\s+{NUMBER}\s+(?:(?:different|hotel)\s+)?rooms?\b')
RELATIVE = re.compile(r'\b(?:more|extra|additional|fewer|another|other) (?:hotel )?rooms?\b')
AMBIGUOUS = re.compile(r'\b(?:maybe|might|whether|unless|at least|up to|more than|less than|'
                       r'no more than|not (?:need|want|book)|not looking for)\b')
REQUEST = re.compile(r'\b(?:hotel|book(?:ing)?|reserv(?:e|ation)|need|want|like|looking for|'
                     r'find(?:ing)?|what about|how about|make (?:it|that|this)|instead|'
                     r'show (?:me|us) options for|would like|need to change)\b')
SHORT_REPLY = re.compile(rf'^(?:(?:{NUMBER}[- ]stars?|yes|no|actually)[, ]+)*'
                         rf'{ROOMS.pattern}(?:[.!?, ]|$)')
INFORMATION = re.compile(r'\b(?:how much|price|cost|does (?:it|the hotel) have|'
                         r'how many rooms (?:does|are available)|have available)\b')
AVAILABILITY = re.compile(rf'\b(?:are there|do you have)\s+{ROOMS.pattern}\s+available\b')
COUNT_QUESTION = re.compile(r'\b(?:how many (?:hotel )?rooms? (?:do you|will you|would you|should i)|'
                            r'what (?:is|would be) the number of (?:hotel )?rooms?)\b')
RECAP = re.compile(r'\b(?:confirm|verify|recap|(?:is (?:that|this)|am i) (?:right|correct))\b')
RECAP_ROOM = re.compile(r"\b(?:you (?:now )?(?:need|want|requested|would like|will need)|you'd like|"
                        r"you(?: are|'re) (?:booking|reserving)|i (?:will|should) (?:book|reserve))\b")
RECAP_TRIP = re.compile(r'\b(?:check(?:ing)?[ -]in|staying|reservation|booking)\b')
QUALIFIED_QUESTION = re.compile(r'\b(?:how many|are there|do you have|which)\b')
RESET = re.compile(r'\b(?:(?:a |the )?(?:new|separate) (?:hotel )?(?:booking|reservation)|'
                   r'cancel (?:the |this |my |our )?(?:hotel |room )?(?:booking|reservation))\b')
EXTERNAL = re.compile(rf'\b({NUMBER})\s+(?:(?:event|concert|game|flight|airline)\s+tickets?|'
                      r'(?:economy|business|airline)\s+seats?)\b')
TYPED_TICKETS = re.compile(rf'\b({NUMBER})\s+tickets?\b(?:[^.?!]*\b(?:event|concert|game|flight)\b)')


def room_values(text):
    return {CARDINALS.get(m['count'], m['count']) for m in ROOMS.finditer(text)}


def explicit(user, system):
    values = set()
    ambiguous = bool(ALTERNATIVE.search(user) or RELATIVE.search(user))
    if ambiguous:
        return True, values
    for clause, _ in revisions.persistent.clauses(user):
        mentioned = room_values(clause)
        if not mentioned or INFORMATION.search(clause) or AVAILABILITY.search(clause):
            continue
        if AMBIGUOUS.search(clause) or re.search(r'\b(?:if|or|not)\b', clause):
            ambiguous = True
        elif REQUEST.search(clause) or SHORT_REPLY.search(clause) or (
                REQUEST.search(user) and not QUALIFIED_QUESTION.search(clause)):
            values.update(mentioned)
    if not values and '?' in system and COUNT_QUESTION.search(system):
        if count := unread.BARE_COUNT.fullmatch(user):
            values.add(CARDINALS.get(count[1], count[1]))
    return ambiguous or bool(values), set() if ambiguous else values


def accepted_recap(user, system):
    if not (party.ACK.search(user) and not revisions._CONFLICT.search(user) and RECAP.search(system)):
        return set()
    if AMBIGUOUS.search(system) or ALTERNATIVE.search(system) or RELATIVE.search(system):
        return set()
    if (request := RECAP_ROOM.search(system)) and room_values(system[request.start():]):
        return room_values(system)
    if ROOMS.match(system) and RECAP_TRIP.search(system):
        return room_values(system)
    return set()


def single(values, domain):
    if len(values) == 1:
        value, = values
        if value in domain[2:]:
            return domain.index(value)
    return None


def proposals(dialogue, turn, history):
    if not 0 <= turn < len(dialogue.turns):
        raise ValueError('Room ownership must refer to a visible turn')
    arms = dict.fromkeys(MODES, ())
    name = 'number_of_rooms'
    if not dialogue.service.startswith('Hotels_') or name not in dialogue.slots:
        return arms
    slot = dialogue.slots.index(name)
    domain = dialogue.domains[slot]
    direct = active = None
    witnessed = called = False
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(revisions.preference.normalize, (item.user, item.system))
        called |= name in item.earlier_call
        reset = revisions.numeric.RESET.search(user) or revisions.preference.REOPEN.search(user) or RESET.search(user)
        if reset:
            direct = active = None
            user, system = user[reset.end():].lstrip(' .,!;'), ''
        declared, values = explicit(user, system)
        if declared:
            witnessed = True
            code = single(values, domain)
            direct = active = (code, stamp, 'user_room_count') if code is not None else None
            continue
        if (active is None and not witnessed and not called and hotel.SINGULAR.search(user)
                and not AMBIGUOUS.search(user) and not re.search(r'\b(?:if|or|not)\b', user)):
            if (code := single({'1'}, domain)) is not None:
                witnessed = True
                direct = active = (code, stamp, 'user_singular_room')
                continue
        witnessed |= bool(hotel.ROOM.search(user))
        if accepted := accepted_recap(user, system):
            witnessed = True
            code = single(accepted, domain)
            active = (code, stamp, 'accepted_room_recap') if code is not None else None
            if direct and direct[0] != code:
                direct = None

    for mode, event in zip(MODES, (direct, active, active), strict=True):
        if event is not None:
            value, stamp, source = event
            arms[mode] = (unread.Edit(slot, value, tuple(i for i in range(len(domain)) if i != value), source, stamp),)
    if not (witnessed or called or any(i == slot for i, _ in history)):
        external = {CARDINALS.get(v, v) for v in (*EXTERNAL.findall(user), *TYPED_TICKETS.findall(user))}
        if (code := single(external, domain)) is not None:
            arms['cross_service_clear'] = (unread.Edit(slot, 0, (code,), 'external_ticket_count', turn),)
    return arms
