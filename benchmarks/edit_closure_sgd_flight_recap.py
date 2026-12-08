"""Ground a cabin repair in the active purchase or confirmed user revision."""

import re

from . import edit_closure_sgd_accepted_itinerary as offer
from . import edit_closure_sgd_cabin_commitment as cabin
from . import edit_closure_sgd_preference_scope as preference
from .edit_closure_sgd_unread_commitment import Edit


MODES = 'confirmed_correction', 'purchase_recap'
PURCHASE = re.compile(
    r'\b(?:can|could|would|will|may) (?:you|i|we)\b[^.!?]*\b(?:book|buy|purchase|reserve)\b'
    r'|\b(?:go ahead|want|need)\b[^.!?]*\b(?:book|buy|purchase|reserve)\b'
)
ASK_PURCHASE = re.compile(
    r'\b(?:shall|should|can|may) i (?:go ahead and )?(?:book|buy|purchase|reserve)\b'
)
RECAP = re.compile(r'\b(?:confirm(?:ing)?|verify|recap)\b')
ACCEPT = re.compile(
    r"^\s*(?:yes\b|yeah\b|yep\b|perfect\b|awesome\b|correct\b|exactly\b|"
    r"that sounds (?:fine|good|great)\b|(?:that|it|everything) (?:is|sounds) (?:right|correct|perfect)\b)"
)
DEFER = re.compile(r'^\s*(?:no\b|nope\b)|\b(?:not now|not right now|not at the moment)\b')
CORRECTION = re.compile(r'^\s*(?:no[, .]+|actually[, ]+|i actually\b)')
UNCERTAIN = re.compile(r'\b(?:if|unless|maybe|whether|might|not sure)\b')


def proposals(dialogue, turn):
    """Treat a quote and a transaction confirmation as different evidence."""
    result = dict.fromkeys(MODES, ())
    typed = {i: t for i, t in preference.schema(dialogue).items()
             if dialogue.slots[i] in cabin.cabin.CABIN_SLOTS}
    if not dialogue.service.startswith('Flights_') or len(typed) != 1:
        return result
    slot, = typed
    _, labels, any_value = typed[slot]
    pending = correction = active = None
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(preference.normalize, (line.user, line.system))
        if offer.OFF_TASK.search(user) or offer.OFF_TASK.search(system):
            pending = correction = active = None
            continue
        if offer.RESET.search(user) or preference.REOPEN.search(user) or offer.NEW_OFFER.search(user):
            pending = correction = active = None
        event = preference.turn_events(user, system, typed).get(slot)
        named = offer.positive_values(user, labels) - {any_value}
        stated = offer.positive_values(system, labels) - {any_value}
        accepts = bool(ACCEPT.search(user)) and not (UNCERTAIN.search(user) or offer.HEDGE.search(user))
        recap = bool(RECAP.search(system)) and not UNCERTAIN.search(system)
        if event in ('explicit', 'scoped'):
            active = any_value
            correction = None
        elif len(named) == 1 and (CORRECTION.search(user) or event == 'concrete'):
            value, = named
            active = value
            correction = (value, stamp) if CORRECTION.search(user) and recap else None
        if DEFER.search(user) or UNCERTAIN.search(user):
            pending = None
        elif (PURCHASE.search(user) or offer.BOOK_REQUEST.search(user)
              or accepts and (offer.BOOK_QUESTION.search(system) or ASK_PURCHASE.search(system))):
            pending = stamp
        if (stamp != turn or not recap or len(stated) != 1 or named - stated
                or event in ('explicit', 'scoped')):
            continue
        value, = stated
        if accepts and correction and correction[0] == value and stamp-correction[1] == 1:
            edit = Edit(slot, value, tuple(i for i in range(len(dialogue.domains[slot])) if i != value),
                        'confirmed_cabin_correction', stamp)
            result['confirmed_correction'] = result['purchase_recap'] = (edit,)
        elif (pending is not None and stamp-pending <= 2 and accepts and pending < stamp
              and active in (None, value)):
            result['purchase_recap'] = (Edit(slot, value, (0,), 'accepted_purchase_cabin', stamp),)
    return result
