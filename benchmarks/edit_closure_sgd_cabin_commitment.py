"""Resolve cabin preferences from explicit search and booking turns."""

import re

from . import edit_closure_sgd_cabin_inquiry as cabin
from .edit_closure_dialogue import ANY


enum, unread = cabin.enum, cabin.unread
preference = unread.preference
MODES = ('flexible_search', 'purchase_cabin', 'cabin_commitment')
PURCHASE = re.compile(r'\b(?:book|buy|purchase|reserve)\b')
SEARCH = re.compile(r'\b(?:find|search|look(?:ing)? for|options?|available|fly|travel|flights?|tickets?)\b')
ANY_CLASS = re.compile(r'\b(?:any|whatever|whichever) (?:type of |kind of )?(?:cabin|(?:seating |flight |ticket )?class)\b')
BLOCK = re.compile(r'\b(?:if|unless|whether|maybe|might|not|never|cancel|instead of|other than)\b')
RECAP = re.compile(r'\b(?:confirm(?:ing)?|verify|recap)\b')
ACK = re.compile(r'^\s*(?:yes|yeah|yep|correct|exactly)\b|'
                 r"^\s*(?:that|it|everything) (?:is|sounds?) (?:good|fine|right|correct|great)\b")
REOPEN_BOOKING = re.compile(r'\b(?:another|different|new) (?:booking|reservation|trip|itinerary)\b')


def request_cabin(clause, labels):
    if not PURCHASE.search(clause) or BLOCK.search(clause):
        return set()
    normalized = PURCHASE.sub('book', clause)
    if re.match(r'^\s*(?:please\s+)?book\b', normalized):
        normalized = 'i want to '+normalized
    elif re.match(r'^\s*(?:can|could|would|will) you\s+book\b', normalized):
        normalized = re.sub(r'^\s*(?:can|could|would|will) you\s+', 'i want you to ', normalized)
    return enum.explicit(normalized, labels, True)


def proposals(dialogue, turn):
    modes = dict.fromkeys(MODES, ())
    slots = [i for i, name in enumerate(dialogue.slots) if name in cabin.CABIN_SLOTS]
    if not dialogue.service.startswith('Flights_') or len(slots) != 1:
        return modes
    slot, = slots
    domain = dialogue.domains[slot]
    if ANY not in domain:
        return modes
    typed = {slot: preference.schema(dialogue)[slot]}
    _, labels, any_code = typed[slot]
    event = latest_purchase = None
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(preference.normalize, (line.user, line.system))
        if enum.RESET.search(user) or preference.REOPEN.search(user) or REOPEN_BOOKING.search(user):
            event = latest_purchase = None
            continue
        clauses = enum.CLAUSES.findall(user)
        prior_event = preference.turn_events(user, system, typed).get(slot)
        clear = any(not BLOCK.search(c) and SEARCH.search(c) and ANY_CLASS.search(c) for c in clauses)
        concrete = set().union(*(request_cabin(c, labels) for c in clauses))
        purchase = any(PURCHASE.search(c) and not BLOCK.search(c) and not enum.UNCOMMITTED.search(c) for c in clauses)
        if purchase:
            latest_purchase = stamp
        if prior_event == 'concrete' or len(concrete) > 1:
            event = None
        if len(concrete) == 1 and not clear:
            value, = concrete
            event = (value, stamp, 'purchase_cabin')
        elif clear or prior_event in ('explicit', 'scoped'):
            event = (any_code, stamp, 'flexible_search')
        elif (latest_purchase is not None and stamp-latest_purchase <= 2 and RECAP.search(system)
              and not enum.UNCOMMITTED.search(system) and ACK.search(user) and not BLOCK.search(user)
              and not enum.OVERRIDE.search(user) and prior_event is None and not unread.alternatives(user, labels)):
            offered = unread.alternatives(system, labels)
            if len(offered) == 1 and (event is None or event[0] != any_code):
                value, = offered
                event = (value, stamp, 'purchase_cabin')
    if event is not None:
        value, stamp, source = event
        prior = (0,) if value == any_code else (0, any_code)
        if turn-stamp <= 2:
            modes[source] = modes['cabin_commitment'] = (unread.Edit(slot, value, prior, source, stamp),)
    return modes
