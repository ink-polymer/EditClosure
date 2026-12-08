"""Ground an explicitly selected carrier in the public sequence of flight offers."""

import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from .edit_closure_sgd_purchase_deferral import carrier_labels, defer_kind, RESTART
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('named_offer', 'resolved_offer', 'purchase_deferral')
CLOCK = r'\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*([ap])\.?m\.?\b'
TIME = re.compile(CLOCK)
DEPARTURE = re.compile(r'\b(?:depart(?:s|ing)?|leave[sd]?|leaving|tak(?:e[sd]?|ing) off)\s+(?:at\s+)?'+CLOCK)
CLAUSE = re.compile(r'[^;!?]+?(?:\.(?=\s+[A-Z]|$)|[;!?]|$)')
CHOICE = re.compile(r"^\s*(?:i think )?(?:i (?:prefer|choose|want|will take|would take|would like|would prefer|would choose)|"
                    r"i'd (?:like|prefer|take)|(?:please )?(?:book|reserve|choose|take)(?: me)?)\s+")
CONTRAST = re.compile(r'\s+(?:over|rather than|instead of)\s+')
ORDINAL = re.compile(r'^(?:the )?(first|second|third|last|latest) (?:flight|one|option|itinerary)\b')
RECENT = re.compile(r'^(?:this|that) (?:flight|one|option|itinerary)\s*$')
NEGATIVE = re.compile(r"\b(?:not|never|either|or|which|whether|other than)\b")
INQUIRY = re.compile(r'^(?:to (?:know|check|see|ask|compare)|information|details|a list)\b')
RESET = re.compile(r'\b(?:new|another|different|separate) (?:trip|search|destination)\b')
RECENT_TURNS = 4


def clock(match):
    hour, minute, period = match.groups()
    return int(hour) % 12 + (12 if period == 'p' else 0), int(minute or 0)


def quoted_offers(raw, labels):
    """Collect ordered offers, or signal an ambiguous mapping."""
    found = []
    for clause in CLAUSE.findall(raw):
        text = itinerary.normalize(clause)
        if (not itinerary.FLIGHT.search(text) or not (itinerary.DETAIL.search(text) or itinerary.CLOCK_TIME.search(text))
                or itinerary.HEDGE.search(itinerary.SUITABILITY.sub('found flights', text))
                or itinerary.NO_OFFER.search(text) or itinerary.OFF_TASK.search(text)):
            continue
        names = itinerary.positive_values(text, labels)
        if len(names) > 1:
            return None
        if not names:
            continue
        value, = names
        # A return departure does not identify the outbound flight.
        outbound = re.split(r'\b(?:return|returning|inbound)\b', text, maxsplit=1)[0]
        times = {clock(match) for match in DEPARTURE.finditer(outbound)}
        found.append((value, next(iter(times)) if len(times) == 1 else None))
    return found


def resolve(user, offers, stamp, labels, aliases):
    match = CHOICE.match(user)
    if match is None or itinerary.RESET.search(user):
        return None
    # The excluded option is evidence about the reference, never a candidate.
    text = re.split(r'[!?]|\.(?=\s|$)', user[match.end():], maxsplit=1)[0].strip()
    target, *excluded = CONTRAST.split(text, maxsplit=1)
    if not target or NEGATIVE.search(target) or INQUIRY.search(target) or itinerary.HEDGE.search(target):
        return None
    offered = {value for value, _, seen in offers if stamp-seen <= RECENT_TURNS}
    names = itinerary.positive_values(target, labels)
    if not names and re.search(r'\b(?:flight|tickets?|itinerary|option)\b', target):
        names = itinerary.positive_values(target, aliases)
    if names:
        return (next(iter(names)), True) if len(names) == 1 and names <= offered else None
    if ordinal := ORDINAL.match(target):
        index = {'first': 0, 'second': 1, 'third': 2, 'last': -1, 'latest': -1}[ordinal[1]]
        if len(offers) >= 2 and index < len(offers) and stamp-offers[index][2] <= RECENT_TURNS:
            return offers[index][0], False
        return None
    if stamp_time := TIME.search(target):
        values = {value for value, time, seen in offers if time == clock(stamp_time) and stamp-seen <= RECENT_TURNS}
        if len(values) == 1:
            return next(iter(values)), False
    if excluded and RECENT.fullmatch(target):
        earlier = ORDINAL.match(excluded[0].strip())
        recent = [value for value, _, seen in offers if seen == stamp]
        if (earlier and earlier[1] == 'first' and len(recent) == 1 and len(offers) >= 2
                and stamp - offers[0][2] <= RECENT_TURNS and offers[0][0] != recent[0]):
            return recent[0], False
    return None


def proposals(dialogue, turn, history):
    updates = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Flights_'):
        return updates
    slots = [i for i, name in enumerate(dialogue.slots) if name in ('airlines', 'airline')]
    if len(slots) != 1:
        return updates
    slot, = slots
    if all(paid == slot for paid, _ in history):
        return updates
    domain = dialogue.domains[slot]
    labels, aliases = carrier_labels(domain)
    offered, accepted = [], None
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        system, user = map(itinerary.normalize, (item.system, item.user))
        if itinerary.OFF_TASK.search(system) or itinerary.NO_OFFER.search(system):
            offered.clear()
            accepted = None
        quotes = quoted_offers(item.system, labels)
        if quotes is None:
            offered.clear()
            accepted = None
        for value, time in quotes or ():
            quote = value, time, stamp
            if not offered or quote[:2] != offered[-1][:2]:
                offered.append(quote)
            else:
                offered[-1] = quote
            if accepted and value != accepted[0]:
                accepted = None
        if itinerary.RESET.search(user) or itinerary.OFF_TASK.search(user) or RESTART.search(user) or RESET.search(user):
            offered.clear()
            accepted = None
            continue
        selected = resolve(user, offered, stamp, labels, aliases)
        if selected:
            value, named = selected
            accepted = value, stamp
            if stamp == turn:
                edit = (Edit(slot, value, (0, 1), 'explicit_offer_reference', stamp),)
                if named:
                    updates['named_offer'] = edit
                updates['resolved_offer'] = updates['purchase_deferral'] = edit
        elif defer_kind(system, user) == 'purchase_only':
            if stamp == turn and accepted and stamp-accepted[1] <= 2:
                value, accepted_at = accepted
                updates['purchase_deferral'] = (Edit(slot, value, (0, 1), 'accepted_offer_before_deferral', accepted_at),)
            accepted = None
        elif itinerary.REJECT.search(user) or itinerary.NEW_OFFER.search(user) or CHOICE.match(user):
            accepted = None
    return updates
