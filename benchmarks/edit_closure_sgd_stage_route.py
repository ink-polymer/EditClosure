"""Separate active user constraints from historical return evidence for one read."""

import re

from . import edit_closure_sgd_channel_dominance as dominance
from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_flight_counts as counts
from . import edit_closure_sgd_party_scope as party


MODES = ('typed_request', 'logged_request', 'accepted_action')
FAMILIES = ('Events', 'Music', 'Homes')
NUMBER = counts.COUNT
CLAUSES = re.compile(r'(?<=[.!?])\s+|;\s*')
AMBIGUOUS = re.compile(r'\b(?:or|if|maybe|unless|between|at (?:least|most)|up to|not (?:want|need|book))\b')
REQUEST = re.compile(r'\b(?:prefer|look(?:ing)?|find|search|want|need|like|love|enjoy|would use|go for|'
                     r'(?:what|how) about|(?:what|something) else|instead|make (?:it|that))\b')
EVENTS = {'music': re.compile(r'\b(?:concerts?|music(?: events?)?)\b'),
          'sports': re.compile(r'\b(?:sports?(?: events?)?|games? events?|baseball|basketball|football|soccer|a match)\b'),
          'theater': re.compile(r'\b(?:theatre|theater) (?:performances?|shows?|productions?|events?)\b')}
EVENT_QUERY = re.compile(r'\b(?:what|which|type|kind|category|interested in)\b[^?.]*\b(?:events?|sports|music)\b')
EVENT_ANY = re.compile(r'\b(?:any (?:type|kind|category) of events? (?:is|would be) fine|'
                       r'(?:do not|don\x27t) care (?:about )?(?:the )?(?:event type|category))\b')
TICKETS = re.compile(rf'\b({NUMBER})\s+(?:(?:[a-z][a-z\x27.-]*\s+){{0,3}})?(?:tickets?|seats?)\b')
BUY = re.compile(r'\b(?:buy|purchase|reserve|book|get|need(?:ing)?|want|like|just|only|'
                 r'(?:make|change) (?:it|that)|can we do|how about)\b')
AMEND_TICKETS = re.compile(rf'\b(?:make|change) (?:it|that)(?: to)? ({NUMBER})\b(?=[,.!?]|\s+please|$)')
REPLACED_TICKETS = re.compile(rf'\binstead of {NUMBER} (?:tickets?|seats?)[, ]+(?:now )?you (?:want|need) ({NUMBER})\b'
                              r'(?=\s*(?:[,.;!?]|tickets?\b|seats?\b|$))')
OTHER_TICKETS = re.compile(r'\b(?:bus|train|flight|airline|movie|cinema|parking|airplane)\b')
RELATIVE = re.compile(r'\b(?:more|extra|additional|fewer) (?:tickets?|seats?)\b')
YEAR = re.compile(r"(?<!\d)(20[0-9]{2}|'[0-9]{2})(?!\d)")
MUSIC_YEAR = re.compile(r'\b(?:release[ds]?|launch(?:ed)?|year|songs?|music|album|from)\b')
PLAY = re.compile(r'\b(?:cast|listen|play(?:ing|ed)?|stream|put (?:it|that|the song) on)\b|^\s*(?:no[, ]+)?on\b')
REFUSE_DEVICE = re.compile(r'\b(?:not|never|rather than|instead of) (?:on |the |my )*'
                           r'(?:tv|television|kitchen|bedroom|patio|living room)\b')
DEVICES = {'tv': re.compile(r'\b(?:tv|television)\b'),
           'kitchen speaker': re.compile(r'\bkitchen (?:speaker|device)\b'),
           'bedroom speaker': re.compile(r'\bbedroom (?:speaker|device)\b'),
           'living room': re.compile(r'\bliving room\b'),
           'kitchen': re.compile(r'\bkitchen\b'), 'patio': re.compile(r'\bpatio\b')}
PROPERTY = {'number_of_beds': re.compile(rf'\b({NUMBER})\s+bed(?:[ -]*rooms?|s?)\b'),
            'number_of_baths': re.compile(rf'\b({NUMBER})\s+bath(?:[ -]*rooms?|s?)\b')}
PROPERTY_SEARCH = re.compile(r'\b(?:locate|(?:are there|do you have) any (?:other )?(?:apartments?|homes?|properties?|houses?))\b')
SEARCH_AGAIN = re.compile(r'\b(?:find|search|look for|play|hear) (?:me )?(?:a )?(?:new|another|different) song\b')
INQUIRY = re.compile(r'\b(?:how many|what year|does it (?:have|include)|the price for|available for)\b')
RECAP = re.compile(r'\b(?:confirm(?:ing)?|verify|you (?:want|would like|will book)|to be clear|'
                   r'i have(?: you down for)? [a-z0-9]+ (?:tickets?|seats?)|'
                   r'is (?:it|that) (?:fine|right|correct))\b')
PURCHASE = re.compile(r'\b(?:purchase|buy|booking|booked|tickets?|reserved)\b')
ACK = re.compile(r"^\s*(?:sure|fine|thank you|perfect|i confirm|that would be fine|that's right|"
                 r"that's good|great[,. ]+that works)\b")


def codes(values, domain):
    return {domain.index(v) for v in values if v in domain[2:]}


def quantities(pattern, text):
    return {counts.absolute(v) for v in pattern.findall(text)}


def named(patterns, text, domain):
    return {k for k, pattern in patterns.items() if k in domain[2:] and pattern.search(text)}


def declarations(dialogue, text, *, offered=False, context=''):
    """Extract typed values. An ambiguous new declaration retires its prior value."""
    output = {}
    for part in CLAUSES.split(text):
        if not part:
            continue
        for slot, (name, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True)):
            if name in ('category', 'event_type'):
                raw = named(EVENTS, part, domain) if (offered or REQUEST.search(part) or EVENT_QUERY.search(context)) else set()
            elif name in ('number_of_seats', 'number_of_tickets'):
                raw = quantities(TICKETS, part) if ((offered or BUY.search(part)) and not OTHER_TICKETS.search(part)) else set()
                if offered and not OTHER_TICKETS.search(part) and (replacement := quantities(REPLACED_TICKETS, part)):
                    raw = replacement
                if not offered and TICKETS.search(context) and not OTHER_TICKETS.search(part):
                    raw.update(quantities(AMEND_TICKETS, part))
                if RELATIVE.search(part) and not offered:
                    output[slot] = set()
                    continue
            elif name == 'year':
                raw = {('20'+value[1:]) if value.startswith("'") else value for value in YEAR.findall(part)} if (
                    offered or MUSIC_YEAR.search(part)) else set()
            elif name in ('playback_device', 'device'):
                raw = named(DEVICES, part, domain) if (offered or PLAY.search(part)) and not REFUSE_DEVICE.search(part) else set()
            elif name in PROPERTY:
                raw = quantities(PROPERTY[name], part) if offered or REQUEST.search(part) or PROPERTY_SEARCH.search(part) else set()
            else:
                continue
            if not raw or (not offered and INQUIRY.search(part)):
                continue
            allowed = codes(raw, domain) if not AMBIGUOUS.search(part) else set()
            if slot in output and output[slot] != allowed:
                output[slot] = set()
            else:
                output[slot] = allowed
    return output


def evidence(dialogue, turn, history):
    family = dialogue.service.rsplit('_', 1)[0]
    if family not in FAMILIES:
        return {}, {}
    active, direct, logged, confirmed = {}, {}, {}, {}
    legal = set(map(tuple, history))
    for at, row in enumerate(dialogue.turns[:turn+1]):
        user, system = map(revisions.preference.normalize, (row.user, row.system))
        spoken = declarations(dialogue, system, offered=True)
        recap = (bool(RECAP.search(system)) or family == 'Music' and bool(PLAY.search(system)))
        agrees = (party.ACK.search(user) or ACK.search(user)) and not revisions._CONFLICT.search(user)
        for slot, name in enumerate(dialogue.slots):
            address = slot, at
            if address not in legal:
                continue
            for known, history_values in ((direct, logged), (active, confirmed)):
                fact = known.get(slot)
                system_values = spoken.get(slot)
                if fact and ((at-fact[1] <= 2 and system_values is None) or system_values == {fact[0]}):
                    history_values[address] = fact[0]
                elif (family == 'Music' and name in ('playback_device', 'device') and PLAY.search(system)
                      and '?' not in system and system_values and len(system_values) == 1 and fact is None):
                    history_values[address], = system_values
        if revisions.numeric.RESET.search(user) or revisions.preference.REOPEN.search(user) or (
                family == 'Music' and SEARCH_AGAIN.search(user)):
            active.clear()
            direct.clear()
        requests = declarations(dialogue, user, context=system)
        if family == 'Events' and EVENT_ANY.search(user):
            for i, name in enumerate(dialogue.slots):
                if name in ('category', 'event_type') and i not in requests:
                    active.pop(i, None)
                    direct.pop(i, None)
        if recap and agrees:
            for slot, values in spoken.items():
                name = dialogue.slots[slot]
                scoped = ((family == 'Music' and name in ('playback_device', 'device')
                           and (PLAY.search(system) or RECAP.search(system) and re.search(r'\bon\b', system)))
                          or (family == 'Events' and name in ('number_of_seats', 'number_of_tickets') and PURCHASE.search(system)))
                if scoped and len(values) == 1 and slot not in requests:
                    value, = values
                    active[slot] = value, at
                    if slot in direct and direct[slot][0] != value:
                        direct.pop(slot)
        for slot, values in requests.items():
            if len(values) == 1:
                value, = values
                direct[slot] = active[slot] = value, at
            else:
                direct.pop(slot, None)
                active.pop(slot, None)
    request = {i: v for i, (v, _) in direct.items() if any(slot == i for slot, _ in history)}
    agreed = {i: v for i, (v, _) in active.items() if any(slot == i for slot, _ in history)}
    return {'typed_request': request, 'logged_request': request, 'accepted_action': agreed}, {
        'typed_request': {}, 'logged_request': logged, 'accepted_action': confirmed}


def routes(tables, grid, history, incumbent, margin, claims, receipts):
    return {m: dominance.choose(tables, grid, history, incumbent, claims.get(m, {}), receipts.get(m, {}), margin)
            for m in MODES}
