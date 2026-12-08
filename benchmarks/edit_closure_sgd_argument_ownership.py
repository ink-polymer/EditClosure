"""Keep a quoted property or an unrelated count out of the user's request."""

import re

from . import edit_closure_sgd_boolean_evidence as boolean
from . import edit_closure_sgd_unread_commitment as unread
from .edit_closure_dialogue import TOKEN


MODES = ('unowned_count', 'property_information', 'both')
COUNT_SLOTS = unread.TRANSACTION_SLOTS | unread.OTHER_QUANTITIES | {'number_of_baths'}
UNITS = {
    'passengers': {'passenger', 'passengers', 'person', 'people', 'adult', 'adults', 'seat', 'seats', 'ticket', 'tickets'},
    'number_of_rooms': {'room', 'rooms', 'bedroom', 'bedrooms'},
    'number_checked_bags': {'bag', 'bags', 'baggage', 'luggage', 'suitcase', 'suitcases'},
}
NUMERAL = r'(?:\d+|' + '|'.join(unread.number.CARDINALS) + r')'
UNRELATED = re.compile(r'\b(' + NUMERAL + r')\s*(?:-| )?\b(?:days?|nights?|weeks?|months?|hours?|minutes?|stars?|dollars?)\b')
VENUE = re.compile(r'\b(?:at|in|on|of) (?:the|this|that|our) (?:hotel|restaurant|property|apartment|house)\b|'
                   r'\b(?:this|that) (?:hotel|restaurant|property|apartment|house)\b')
INQUIRE = re.compile(r'\b(?:tell|let|notify|inform) (?:me|us) (?:know )?(?:if|whether)\b|'
                     r'\b(?:is|are|do|does|has|have|can) (?:it|this|that|the)\b')
SEARCH = re.compile(r'\b(?:find|search|look for|another|different|any other|instead|require|prefer|need|want)\b')
PROPERTY_SLOTS = frozenset(('smoking_allowed', 'has_wifi', 'has_garage', 'in_unit_laundry', 'has_laundry_service',
                            'pets_allowed', 'pets_welcome', 'furnished', 'serves_alcohol', 'has_seating_outdoors',
                            'has_live_music', 'has_vegetarian_options'))


def counts(dialogue, turn, logged):
    prefix = dialogue.turns[:turn+1]
    public = tuple(unread.preference.normalize(t) for line in prefix for t in (line.system, line.user))
    words = {w for text in public for w in TOKEN.findall(text)}
    units = [names | UNITS.get(slot, set()) for slot, names in zip(dialogue.slots, unread.unit_names(dialogue), strict=True)]
    unrelated = {unread.number.CARDINALS.get(v, v) for text in public for v in UNRELATED.findall(text)}
    bound = []
    for slot, domain in enumerate(dialogue.domains):
        hits = {domain[value] for text in public if units[slot]
                for _, value in (unread.recap_count(text, domain, units[slot], dialogue.slots[slot]),)
                if value is not None}
        bound.append(hits)
    edits = []
    for i, (name, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True)):
        if name not in COUNT_SLOTS or name in logged or not units[i] or units[i] & words:
            continue
        other = unrelated.union(*(locations for j, locations in enumerate(bound) if i != j))
        wrong_units = tuple(v for v, text in enumerate(domain[2:], 2) if text.isdecimal() and int(text) >= 2 and text in other)
        if wrong_units:
            edits.append(unread.Edit(i, 0, wrong_units, 'count_without_own_unit', turn))
    return tuple(edits)


def property_information(dialogue, turn, logged):
    anchors = {i: v for i, v in boolean.concepts(dialogue).items()
               if dialogue.slots[i] in PROPERTY_SLOTS and dialogue.slots[i] not in logged}
    if not anchors or not dialogue.service.startswith(('Hotels_', 'Homes_', 'Restaurants_')):
        return ()
    committed = set()
    asked = set()
    prefix = dialogue.turns[:turn+1]
    for item in prefix:
        user = unread.preference.normalize(item.user)
        direct = boolean.assertions(user, anchors)
        committed.update(direct)
        for sentence in boolean.CLAUSES.findall(user):
            if VENUE.search(sentence) is None or INQUIRE.search(sentence) is None or SEARCH.search(sentence):
                continue
            words = boolean.words(sentence)
            asked.update(i for i, names in anchors.items() if boolean.positions(words, names))
    committed.update(boolean.trace(dialogue, turn, confirmed=True))
    return tuple(unread.Edit(i, 0, tuple(range(2, len(dialogue.domains[i]))), 'quoted_property', turn)
                 for i in sorted(asked-committed))


def proposals(dialogue, turn):
    logged = {key for line in dialogue.turns[:turn+1] for key in line.earlier_call}
    numeric = counts(dialogue, turn, logged)
    property_edits = property_information(dialogue, turn, logged)
    return dict(zip(MODES, (numeric, property_edits, numeric+property_edits), strict=True))
