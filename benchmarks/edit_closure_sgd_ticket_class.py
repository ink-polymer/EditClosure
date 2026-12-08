"""Keep a user's explicit ticket class distinct from the class of a quoted offer."""

import re

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_enum_commitment as enum
from . import edit_closure_sgd_preference_scope as preference
from .edit_closure_sgd_unread_commitment import Edit, alternatives


MODES = ('explicit_subtype', 'carry_subtype', 'explicit_and_recap')
CLASSES = ('seating_class', 'flight_class', 'fare_type')
LOOKING = re.compile(r'\b(?:am|are) looking for\b')
TICKET = re.compile(r'\b(?:flight|ticket|tickets|seat|seats|bus|class|cabin)\b')
ASK_INFO = re.compile(r'\b(?:can|could|would) you (?:tell|explain|check|confirm)\b')


def subtypes(labels, value):
    """Find weaker names that are literal subphrases of the chosen class."""
    name = labels[value]
    return tuple(other for other, words in labels.items() if len(words) < len(name)
                 and any(name[start:start+len(words)] == words for start in range(len(name)-len(words)+1)))


def proposals(dialogue, turn):
    edits = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith(('Flights_', 'Buses_')):
        return edits
    typed = {i: rule for i, rule in preference.schema(dialogue).items() if dialogue.slots[i] in CLASSES}
    if len(typed) != 1:
        return edits
    slot, = typed
    _, labels, indifferent = typed[slot]
    held, last_purchase = None, None
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(preference.normalize, (line.user, line.system))
        reset = enum.RESET.search(user) or preference.REOPEN.search(user) or enum.REOPEN.search(user)
        if reset:
            held, last_purchase = None, None
        event = preference.turn_events(user, system, typed).get(slot)
        explicit = set().union(*(enum.explicit(LOOKING.sub('want', clause), labels, True)
                                 for clause in enum.CLAUSES.findall(user)
                                 if not (preference.INQUIRY.search(clause) or ASK_INFO.search(clause))))
        if (event in ('explicit', 'scoped') or len(explicit) > 1
                or (event == 'concrete' and not explicit)):
            held = None
        if (itinerary.BOOK_REQUEST.search(user) and not enum.UNCOMMITTED.search(user)
                and not itinerary.REJECT.search(user) and not (enum.INFORMATION.search(user) or ASK_INFO.search(user))):
            last_purchase = stamp
        if len(explicit) == 1 and event not in ('explicit', 'scoped'):
            value, = explicit
            if value != indifferent:
                held = value, stamp
        if stamp != turn:
            continue
        if held is not None:
            value, reference = held
            weaker = subtypes(labels, value)
            current = stamp == reference
            if weaker and stamp-reference <= 4:
                proposed = (Edit(slot, value, (0, indifferent, *weaker), 'explicit_ticket_class_subtype', reference),)
                if current:
                    edits['explicit_subtype'] = proposed
                edits['carry_subtype'] = proposed
            if current:
                # Supersede a quoted class only when the user supplies one
                # specific value in the same turn. An ordinary quote cannot
                # supersede an earlier explicit value on its own.
                stale = alternatives(system, labels) if TICKET.search(system) else set()
                prior = tuple(sorted({0, indifferent, *weaker, *stale}-{value}))
                edits['explicit_and_recap'] = (Edit(slot, value, prior, 'explicit_ticket_class', stamp),)
            else:
                edits['explicit_and_recap'] = edits['carry_subtype']
        # A booking recap can fill a blank. It must agree with any current
        # user choice, and an acceptance is required after the prior request.
        if (not edits['explicit_and_recap'] and last_purchase is not None and 0 < stamp-last_purchase <= 2
                and event is None):
            named = enum.confirmed(user, system, labels)
            if len(named) == 1:
                value, = named
                if value != indifferent and (held is None or held[0] == value):
                    edits['explicit_and_recap'] = (Edit(slot, value, (0,), 'accepted_booking_class', stamp),)
    return edits
