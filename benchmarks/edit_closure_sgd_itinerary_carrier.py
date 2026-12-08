"""Propose a closed carrier update from a uniquely grounded public flight offer."""

from dataclasses import replace
import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_booking_quantities as scope
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('accepted', 'accepted_or_finished', 'accepted_or_return', 'combined')
FINISHED = re.compile(r"^(?:(?:i see|okay|ok|great)[,. ]+)?(?:that(?:'s| is) all (?:i|we) need|"
                      r"that will be all)[.! ]*(?:thank you[.! ]*|thanks[.! ]*)?$")
RETURN = re.compile(r'\b(?:round[ -]trip flights?|return flights?|flights? that return)\b')
RETURN_DATE = re.compile(r'\b(?:return(?:ing)? on|return date|(?:round[ -]trip|return) .* on)\b')
REQUEST = re.compile(r'\b(?:need|want|find|look for|how about|will you|can you)\b')


def edit_for(dialogue, turn, slot, mode):
    current = dialogue.turns[turn]
    user = itinerary.normalize(current.user).strip()
    closing = mode in ('accepted_or_finished', 'combined') and FINISHED.fullmatch(user)
    continuation = (mode in ('accepted_or_return', 'combined') and RETURN.search(user)
                    and RETURN_DATE.search(user) and REQUEST.search(user))
    if (closing or continuation) and not (itinerary.REJECT.search(user) or itinerary.HEDGE.search(user)):
        # Keep the original request for the offer guard's rejection, task and
        # named-carrier checks. Only this narrow cue is mapped to assent.
        reply = replace(current, user='That works. '+user)
        dialogue = replace(dialogue, turns=(*dialogue.turns[:turn], reply))
        carriers = itinerary.carrier_evidence(dialogue, turn)
        # A closing remark or an amended itinerary can act only on a concrete
        # current offer. Propagating a weaker cue would require new evidence.
        if not carriers['current_fill']:
            return None
    else:
        carriers = itinerary.carrier_evidence(dialogue, turn)
    value = carriers['committed_fill'].get(slot)
    if value is None:
        return None
    return unread.Edit(slot, value, (0, 1), 'public_itinerary_carrier', turn)


def proposals(dialogue, turn, history):
    edits = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Flights_'):
        return edits
    slots = [i for i, name in enumerate(dialogue.slots) if name in ('airlines', 'airline')]
    if len(slots) != 1:
        return edits
    slot, = slots
    if any(i == slot for i, _ in history):
        return edits
    base = edit_for(dialogue, turn, slot, 'accepted')
    for mode in MODES:
        edit = base or edit_for(dialogue, turn, slot, mode)
        if edit is not None:
            edits[mode] = (edit,)
    return edits


def apply(before, current, grid, paid, protected, edits):
    """Preserve the paid coordinate and the original two-unread-write bound."""
    return scope.apply(before, current, grid, paid, protected, edits)
