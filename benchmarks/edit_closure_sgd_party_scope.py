"""Keep the table party size tied to the booking that introduced it."""

import re

from . import edit_closure_sgd_booking_receipts as booking
from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('direct_count', 'current_recap', 'retain_booking_count', 'partial_recap')
TABLE = re.compile(r'\b(?:table|reserv(?:e|ing|ation)|book(?:ing|ed)?|din(?:e|ing))\b')
RECAP = re.compile(r"\b(?:confirm(?:ing|ation)?|verify|recap|"
                   r"(?:is (?:that|this)|am i|i'm) (?:right|correct))\b|\b(?:correct|right)\s*\?")
PROPOSAL = re.compile(r"\b(?:you (?:want|would like|need)|you'd like|i (?:should|will) book|should i|shall i)\b")
ACK = re.compile(r"^\s*(?:yes|yeah|yep|correct|exactly|that(?: is|'s) (?:right|correct|perfect|fine)|"
                 r"that (?:all )?(?:sounds? (?:fine|great|good)|works?|is (?:fine|perfect)))\b")
HANDOFF = re.compile(r'\b(?:ride|rideshare|taxi|cab|car rental|flight|hotel|driver|pick (?:me|us) up)\b')
NEW_BOOKING = re.compile(r'\b(?:another|new|separate) (?:table|reservation|booking)|'
                         r'\b(?:a different|another) restaurant\b|'
                         r'\bcancel (?:my|our|this) (?:table|reservation|booking)\b')
PARTY_QUESTION = re.compile(r'\b(?:how many (?:people|persons?|guests?|diners?|seats?)|'
                            r'what (?:is|will be) the (?:size of (?:your|the) party|party size)|'
                            r'(?:what|how many) (?:people|persons?|guests?) (?:is|are) (?:it|that) for)\b')
BLOCK = re.compile(r'\b(?:if|unless|whether|maybe|might|or|additional|more people|fewer|rather than|'
                   r'not (?:for|want|need|book|reserve)|not (?:a table|a reservation))\b')
REVISION = re.compile(r"^\s*(?:no|not|actually|wait)\b|\b(?:but|instead|wrong|i meant)\b")
DATE_OR_TIME = re.compile(r'\b(?:on (?:the )?(?:\d{1,2}(?:st|nd|rd|th)?|monday|tuesday|wednesday|thursday|'
                          r'friday|saturday|sunday)|at \d{1,2}(?::\d\d|\s*(?:am|pm))|'
                          r'tomorrow|this (?:week|month)|next (?:week|month)|in the (?:morning|afternoon|evening))\b')
NUMBER = r'(\d+|' + '|'.join(revisions.numeric.CARDINALS) + r')'
AMBIGUOUS_PARTY = re.compile(
    r'\b(?:table for|party of)\s+'+NUMBER+r'\s+or\s+'+NUMBER+r'\b(?!:\d|\s*(?:am|pm)\b)'
)
PARTY_REVISION = re.compile(r'\b(?:just|only|(?:change|set) (?:it|that|the count) to|'
                            r'make (?:it|that)(?: for)?|there (?:are|will be))\s+'
                            +NUMBER+r'\s+(?:people|persons?|guests?|diners?)\b')
FOR = re.compile(r'\bfor\s+' + NUMBER
                 + r'\b(?![.:/\-]\d|\s*(?:am|pm|a\.m\.|p\.m\.)\b)'
                   r'(?=\s*(?:[,.!?]|$)|\s+(?:on|at|today|tomorrow|for (?:that|the)|instead|'
                   r'and (?:at|on)|people|persons?|guests?|diners?)\b)')
SOLO = re.compile(r'\b(?:just|only) for (?:1|one|me|myself)\b|\b(?:one person|for one),?\s+me\b')
REQUEST = re.compile(r'\b(?:i (?:want|need|would like)|we (?:want|need)|there (?:will be|are)|'
                     r'please|book|reserve|make (?:a|the|it)|get (?:a|the)|for my party|'
                     r'(?:that|it|this) (?:will|would|should) be for)\b')


def dining_text(user):
    """Keep the outgoing restaurant clauses when the user asks for transport."""
    kept = []
    for clause, ending in revisions.persistent.clauses(user):
        if handoff := HANDOFF.search(clause):
            cutoff = max((m.start() for m in re.finditer(r'[,;]|\band\b', clause[:handoff.start()])), default=0)
            if cutoff:
                kept.append(clause[:cutoff])
            break
        kept.append(clause + ending)
    return ' '.join(kept)


def party_values(text, *, scoped):
    values = set(booking.party_values(text))
    if scoped:
        values.update(revisions.numeric.CARDINALS.get(v, v) for v in FOR.findall(text))
        values.update(revisions.numeric.CARDINALS.get(v, v) for v in PARTY_REVISION.findall(text))
        if SOLO.search(text):
            values.add('1')
    return values


def proposals(dialogue, turn, history):
    arms = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Restaurants_'):
        return arms
    slots = [i for i, name in enumerate(dialogue.slots) if name in ('party_size', 'number_of_seats')]
    if len(slots) != 1:
        return arms
    slot, = slots
    domain = dialogue.domains[slot]
    booking_active = False
    active = partial_active = pending = None
    direct = recap = None
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        raw, system = map(revisions.preference.normalize, (item.user, item.system))
        user = dining_text(raw)
        direct = recap = None
        if (revisions.numeric.RESET.search(user) or revisions.preference.REOPEN.search(user)
                or NEW_BOOKING.search(user)):
            booking_active = False
            active = partial_active = pending = None
            continue

        dining = bool(TABLE.search(user) or TABLE.search(system))
        booking_active |= dining
        if AMBIGUOUS_PARTY.search(user):
            active = partial_active = pending = None
            continue
        declared = party_values(user, scoped=booking_active)
        if not declared and booking_active and (response := unread.BARE_COUNT.fullmatch(user)) and PARTY_QUESTION.search(system):
            declared = {revisions.numeric.CARDINALS.get(response[1], response[1])}
        owns_party = (REQUEST.search(user) or TABLE.search(user) or SOLO.search(user)
                      or PARTY_REVISION.search(user) or PARTY_QUESTION.search(system))
        if declared and booking_active and owns_party and not BLOCK.search(user):
            pending = None
            if len(declared) != 1 or not declared <= set(domain[2:]):
                active = partial_active = None
                continue
            value, = declared
            direct = (domain.index(value), stamp, 'user_booking_party')
            active = partial_active = direct
            continue
        if declared and booking_active and (BLOCK.search(user) or REVISION.search(user)):
            active = partial_active = pending = None
            continue

        solicits = (TABLE.search(system) and (RECAP.search(system) or (PROPOSAL.search(system) and '?' in system)))
        spoken = party_values(system, scoped=bool(solicits)) if solicits and not BLOCK.search(system) else set()
        value = next(iter(spoken)) if len(spoken) == 1 and spoken <= set(domain[2:]) else None
        accepted = bool(ACK.search(user)) and not (REVISION.search(user) or BLOCK.search(user))
        if value is not None and accepted:
            recap = (domain.index(value), stamp, 'accepted_booking_party')
            active = partial_active = recap
            pending = None
        elif value is not None and DATE_OR_TIME.search(user) and REVISION.search(user) and not declared:
            code = domain.index(value)
            pending = (code, stamp) if active is None or active[0] == code else None
        elif solicits and not spoken and accepted and pending is not None and stamp == pending[1]+1:
            partial_active = (pending[0], stamp, 'confirmed_date_only_revision')
            pending = None
        elif pending is not None:
            pending = None
    for m, witness in zip(MODES, (direct, recap or direct, active, partial_active), strict=True):
        if witness is not None:
            value, stamp, source = witness
            priors = tuple(i for i in range(len(domain)) if i != value)
            arms[m] = (unread.Edit(slot, value, priors, source, stamp),)
    return arms
