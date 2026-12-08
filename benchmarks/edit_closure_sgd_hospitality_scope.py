"""Keep a booking count attached to its owner across scheduling and service changes."""

from dataclasses import replace
import re

from . import edit_closure_sgd_party_scope as dining
from . import edit_closure_sgd_persistent_count as quantities
from . import edit_closure_sgd_room_ownership as rooms
from . import edit_closure_sgd_room_route as room_route
from .edit_closure_sgd_unread_commitment import Edit


CLOCK = re.compile(r"\b((?:make|change|set) (?:it|that|the time))\s+(?:to\s+)?"
                   r"((?:[01]?\d|2[0-3]):[0-5]\d|(?:1[0-2]|0?[1-9])\s*(?:am|pm))\b")
MONTH_DATE = re.compile(r'\bon (january|february|march|april|may|june|july|august|september|october|'
                        r'november|december) (\d{1,2}(?:st|nd|rd|th)?)\b')
LODGING_QUERY = re.compile(r'^\s*(?:what (?:other )?(?:options?|places?|houses?|hotels?) (?:are there|do you have)|'
                           r'(?:are there|do you have) (?:any )?(?:other )?(?:options?|houses?|hotels?))\b')
GUESTS = re.compile(rf'\b({rooms.NUMBER})\s+(?:adult|person|persons|people|adults|guests?)\b')


def schedule_text(text):
    normalized = CLOCK.sub(r'\1 at \2', text)
    return MONTH_DATE.sub(r'on the \2 of \1', normalized)


def dining_claims(dialogue, turn, history):
    visible = []
    for item in dialogue.turns[:turn+1]:
        user = dining.revisions.preference.normalize(item.user)
        if dining.REVISION.search(user):
            user = schedule_text(user)
        visible.append(replace(item, user=user))
    scoped = replace(dialogue, turns=tuple(visible))
    return dining.proposals(scoped, turn, history)['partial_recap']


def guest_claims(dialogue, turn):
    slot = dialogue.slots.index('number_of_adults')
    domain = dialogue.domains[slot]
    scoped = []
    for item in dialogue.turns[:turn+1]:
        user = quantities.preference.normalize(item.user)
        names = {rooms.CARDINALS.get(n, n) for n in GUESTS.findall(user)}
        if (LODGING_QUERY.search(user) and len(names) == 1 and not rooms.AMBIGUOUS.search(user)
                and not re.search(r'\b(?:or|if|additional|fewer|extra|per)\b', user)):
            value, = names
            user = f'i want lodging for {value} adults'
        scoped.append(replace(item, user=user))
    committed, _ = quantities.trace(replace(dialogue, turns=tuple(scoped)), turn)
    if (count := committed.get(slot)) is None:
        return ()
    return (Edit(slot, count.value, tuple(i for i in range(len(domain)) if i != count.value), 'lodging_guest_count', count.turn),)


def evidence(dialogue, turn, history, incumbent):
    service = dialogue.service.rsplit('_', 1)[0]
    receipts, extra = {}, {}
    if service == 'Restaurants':
        claims = dining_claims(dialogue, turn, history)
        receipts = dining.booking.evidence(dialogue, turn, history)['reservation'][1]
    elif service == 'Hotels' and 'number_of_rooms' in dialogue.slots:
        claims = rooms.proposals(dialogue, turn, history)['cross_service_clear']
        terminal, receipts = room_route.evidence(dialogue, turn, history, incumbent)
        extra = terminal.get('current_star', {})
    elif service == 'Hotels' and 'number_of_adults' in dialogue.slots:
        claims = guest_claims(dialogue, turn)
    else:
        claims = ()
    return claims, receipts if claims else {}, extra
