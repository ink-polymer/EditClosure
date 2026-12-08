"""Separate a user's flexible cabin preference from a concrete quoted cabin."""

import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_cabin_commitment as cabin
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('retain_flexible_cabin', 'retain_through_quoted_cabin')
QUOTE = re.compile(r'\b(?:seat(?:ing|s)?|class|cabin|ticket(?:s)?)\b')
OFFER = re.compile(r'\b(?:would|do|will) you (?:like|want|prefer|choose)\b|\b(?:is|would)\b[^.!?]*\b(?:ok(?:ay)?|fine|acceptable|work)\b')
ACK = re.compile(r'^\s*(?:yes|yeah|yep|sure|ok(?:ay)?|correct|exactly)\b')
IN_ANY_CLASS = re.compile(r'\bin (?:any|whichever) (?:cabin|(?:seating |flight |ticket )?class)\b')


def proposals(dialogue, turn):
    proposals = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Flights_'):
        return proposals
    preference, enum = cabin.preference, cabin.enum
    scope = {slot: spec for slot, spec in preference.schema(dialogue).items()
             if dialogue.slots[slot] in cabin.cabin.CABIN_SLOTS}
    if len(scope) != 1:
        return proposals
    slot, = scope
    _, labels, flexible = scope[slot]
    concrete = {code: words for code, words in labels.items() if code != flexible}
    active = quote = None
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(preference.normalize, (line.user, line.system))
        if (enum.RESET.search(user) or preference.REOPEN.search(user) or cabin.REOPEN_BOOKING.search(user)
                or itinerary.OFF_TASK.search(user) or itinerary.OFF_TASK.search(system)):
            active = quote = None
            continue

        event = preference.turn_events(user, system, scope).get(slot)
        open_search = any(IN_ANY_CLASS.search(c) and cabin.SEARCH.search(c) and not cabin.BLOCK.search(c)
                          for c in enum.CLAUSES.findall(user))
        if event in ('explicit', 'scoped') or (event is None and open_search):
            active, quote = stamp, None
            continue
        if active is None:
            continue

        # A later user mention or acceptance of an explicit cabin choice removes the inherited permission.
        asked = any(OFFER.search(c) and QUOTE.search(c) and itinerary.positive_values(c, concrete)
                    for c in re.findall(r'[^.!?]+\?', system))
        if event == 'concrete' or itinerary.positive_values(user, concrete) or (asked and ACK.search(user)):
            active = quote = None
            continue

        quoted = itinerary.positive_values(system, concrete)
        if quoted:
            quote = next(iter(quoted)) if len(quoted) == 1 and QUOTE.search(system) and not asked else None
        elif itinerary.NEW_OFFER.search(system) or itinerary.REJECT.search(user):
            quote = None

    if active is not None:
        proposals[MODES[0]] = (Edit(slot, flexible, (0,), MODES[0], active),)
        if quote is not None:
            proposals[MODES[1]] = (Edit(slot, flexible, (0, quote), MODES[1], active),)
    return proposals
