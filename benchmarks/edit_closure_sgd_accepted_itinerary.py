"""Ground carrier edits in a specifically described and accepted flight."""

import re

import numpy as np

from .edit_closure_sgd_enum_commitment import ASSENT, TOKEN, matches, write_table
from .edit_closure_sgd_count_commitment import RESET
from .edit_closure_sgd_evidence import negatively_mentioned


MODES = ('current_fill', 'followup_fill', 'committed_fill', 'committed_replace', 'bare_assent_fill')
DETAIL = re.compile(r'\b(?:found|available|leav\w*|depart\w*|arriv\w*|cost\w*|priced|stops?|take off)\b')
FLIGHT = re.compile(r'\b(?:flight|flights|airline|airlines|tickets?|outbound)\b')
ALTERNATIVE = re.compile(r'\b(?:either|alternatively|or)\b')
NEW_OFFER = re.compile(r'\b(?:another|different|other|new)\s+(?:flight|itinerary|option)\b')
REJECT = re.compile(r"^\s*(?:no\b|nope\b)|\b(?:won't|don't want|do not want|too expensive|too late|too early)\b")
BOOK_QUESTION = re.compile(r'\b(?:would|do|will) you (?:like|want|wish) to (?:book|buy|purchase|reserve)\b[^?!]*\?')
BOOK_REQUEST = re.compile(r'\b(?:book|buy|purchase|reserve|take|choose) (?:me )?(?:it\b|'
                          r'(?:that|this|these|those|the) (?:one|flight|tickets?|option)\b)')
SUBJECT = r'(?:(?:this|that)(?: (?:flight|one|option|itinerary|ticket))?|it|the flight)'
POSITIVE = re.compile(rf'\b{SUBJECT} (?:(?:really|certainly) )?(?:works?|sounds? (?:good|great|like a plan)|'
                      rf'looks? (?:good|great)|will (?:work|do)|is (?:fine|great|perfect))\b|'
                      rf'\bi (?:like|accept) {SUBJECT}(?:[.!?,]|$| (?:for me|very much)\b)')
HEDGE = re.compile(r'\b(?:if|might|maybe|unless|instead|not sure|not (?:good|fine|great))\b')
SUITABILITY = re.compile(r'\bfound (?:(?:\d+|one|some|a) )?(?:available )?flights? that (?:might|may|could) (?:work|fit|suit)\b')
CLOCK_TIME = re.compile(r'\bat \d{1,2}(?::\d{2})?\s*(?:am|pm)\b')
NO_OFFER = re.compile(r"\b(?:no (?:available )?(?:flights?|tickets?)|not available|nothing available|"
                      r"(?:could not|cannot|couldn't|can't|unable to) find)\b")
OFF_TASK = re.compile(r'\b(?:book|reserve|find) (?:me )?(?:the |a |an |this |that )?'
                      r'(?:hotel|restaurant|rental car|taxi|table|room)\b')


def normalize(text):
    return text.casefold().replace('’', "'")


def positive_values(text, labels):
    _, words, positions = matches(text, labels, longest=True)
    return {value for start, _, value in positions if not negatively_mentioned(words, start)}


def carrier_evidence(dialogue, turn):
    """Carry one uniquely described option through at most two follow-up turns."""
    patches = {mode: {} for mode in MODES}
    slot = next((i for i, name in enumerate(dialogue.slots) if name in ('airlines', 'airline')), None)
    if slot is None or not dialogue.service.startswith('Flights_'):
        return patches
    labels = {i: tuple(TOKEN.findall(x)) for i, x in enumerate(dialogue.domains[slot][2:], 2)}
    option = committed = None
    stamp = -1
    for at, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(normalize, (item.user, item.system))
        values = positive_values(system, labels)
        alternate = NEW_OFFER.search(system)
        if len(values) > 1 or ALTERNATIVE.search(system) or NO_OFFER.search(system) or OFF_TASK.search(system):
            option = committed = None
        elif (len(values) == 1 and FLIGHT.search(system) and (DETAIL.search(system) or CLOCK_TIME.search(system))
              and not HEDGE.search(SUITABILITY.sub('found flights', system))):
            value, = values
            if option != value or alternate:
                committed = None
            option, stamp = value, at
        elif alternate or (values and values != {option}):
            option = committed = None
        rejected = positive_values(user, labels)-{option}
        if RESET.search(user) or REJECT.search(user) or NEW_OFFER.search(user) or OFF_TASK.search(user) or rejected:
            option = committed = None
        if option is None or at-stamp > 2:
            option = committed = None
            continue
        affirmative = ASSENT.search(user)
        acceptance = not HEDGE.search(user) and (POSITIVE.search(user) or BOOK_REQUEST.search(user)
                                                or (affirmative and BOOK_QUESTION.search(system)))
        if acceptance:
            committed = option
        if at != turn:
            continue
        if acceptance and stamp == at:
            patches['current_fill'][slot] = option
        if acceptance:
            patches['followup_fill'][slot] = option
        if committed is not None:
            patches['committed_fill'][slot] = committed
            patches['committed_replace'][slot] = committed
        if acceptance or (affirmative and not HEDGE.search(user)):
            patches['bare_assent_fill'][slot] = option
    return patches


def write_carrier(table, states, patch, mode):
    if not patch:
        return table
    slot, = patch
    updated = write_table(table, states, patch)
    return updated if mode == 'committed_replace' else np.where(states[table, slot] == 0, updated, table)
