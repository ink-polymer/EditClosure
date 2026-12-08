"""Clear a quoted cabin when the user replaces the itinerary search."""

import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_cabin_inquiry as cabin
from . import edit_closure_sgd_purchase_deferral as confirmation
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('new_route', 'rejected_offer_new_route')
ROUTE_SEARCH = re.compile(
    r'\b(?:find|search(?: for)?|look (?:up|for)|get)\b[^.!?;]*\bflights?\b'
    r'[^.!?;]*\b(?:departing from|leaving from|from|to)\s+[a-z][\w -]+')


def proposals(dialogue, turn):
    modes = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Flights_'):
        return modes
    preference = cabin.unread.preference
    scope = {i: spec for i, spec in preference.schema(dialogue).items() if dialogue.slots[i] in cabin.CABIN_SLOTS}
    if len(scope) != 1:
        return modes
    slot, = scope
    _, labels, _ = scope[slot]
    pending = rejected = committed = False
    quoted = None
    cleared = None
    for at, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(preference.normalize, (line.user, line.system))
        explicit = preference.turn_events(user, system, scope).get(slot)
        if explicit or cabin.enum.confirmed(user, system, labels):
            committed = True
            pending = rejected = False
            quoted = cleared = None
            continue
        if pending and cabin._QUOTED_REPLY.search(system) and cabin._CABIN.search(system):
            values = cabin.unread.alternatives(system, labels)
            quoted = next(iter(values)) if len(values) == 1 else None
            rejected = False
        if quoted is not None and itinerary.REJECT.search(user):
            rejected = True
        searches = any(ROUTE_SEARCH.search(clause) and not itinerary.HEDGE.search(clause)
                       for clause in cabin.enum.CLAUSES.findall(user))
        if searches and quoted is not None and not committed:
            cleared = quoted, at, rejected
            quoted = None
            rejected = False
        elif (itinerary.RESET.search(user) or preference.REOPEN.search(user)
              or confirmation.RESTART.search(user) or itinerary.OFF_TASK.search(user)):
            quoted = cleared = None
            rejected = committed = False
        pending = any(clause.endswith('?') and cabin.inquiry(clause, labels)
                      for clause in cabin.enum.CLAUSES.findall(user))
        if pending:
            cleared = None
    if cleared is not None:
        value, at, rejection = cleared
        candidate = (Edit(slot, 0, (value,), 'route_restart_discards_quoted_cabin', at),)
        modes['new_route'] = candidate
        if rejection:
            modes['rejected_offer_new_route'] = candidate
    return modes
