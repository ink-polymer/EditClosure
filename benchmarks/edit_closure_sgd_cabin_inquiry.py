"""Keep a quoted cabin separate from a passenger's requested cabin."""

import re

from . import edit_closure_sgd_enum_commitment as enum
from . import edit_closure_sgd_unread_commitment as unread
from .edit_closure_dialogue import TOKEN


MODES = ('matching_reply', 'matching_question', 'persistent_question')
CABIN_SLOTS = frozenset(('flight_class', 'seating_class'))
_CABIN = re.compile(r'\b(?:class|cabin|seats?|tickets?|fare)\b')
_PROPERTY_QUESTION = re.compile(r'\b(?:what|which) (?:cabin|(?:seating |flight |cabin )?class)\b')
_IS_QUOTED = re.compile(r'\b(?:is|was|would) (?:it|this|that|the (?:flight|ticket|fare))\b|'
                        r'\b(?:it|this|that) (?:would be|is|was|will be)\b')
_PREFERENCE_ASK = re.compile(r'\b(?:which|what) (?:cabin|class)\b.*\b(?:prefer|want|need|like|choose)\b|'
                             r'\b(?:prefer|want|need|rather fly)\b.*\b(?:class|cabin)\b')
_QUOTED_REPLY = re.compile(r'\b(?:it|this|that|the (?:flight|ticket|fare)) (?:is|will be|was|has)\b|'
                           r"\b(?:it|that|this)'s (?:an? |in )?\b")
_UNSPECIFIED = re.compile(r'\b(?:any (?:cabin|class)|(?:cabin|class) (?:does not|doesn\x27t) matter|'
                          r'no (?:cabin|class) preference)\b')


def inquiry(clause, labels):
    if _PROPERTY_QUESTION.search(clause) and not enum.explicit(clause, labels, longest=True):
        return True
    return bool(_CABIN.search(clause) and _IS_QUOTED.search(clause)
                and not enum.explicit(clause, labels, longest=True))


def proposals(dialogue, turn, history):
    rules = {mode: [] for mode in MODES}
    slots = [i for i, name in enumerate(dialogue.slots) if name in CABIN_SLOTS]
    if not dialogue.service.startswith('Flights_') or len(slots) != 1:
        return rules
    slot, = slots
    if any(i == slot for i, _ in history):
        return rules
    labels = {i: tuple(TOKEN.findall(value)) for i, value in enumerate(dialogue.domains[slot][2:], 2)}
    evidence, pending = {}, False
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(unread.preference.normalize, (item.user, item.system))
        asked_preference = _PREFERENCE_ASK.search(system)
        if (_UNSPECIFIED.search(user) or enum.confirmed(user, system, labels) or enum.RESET.search(user)
                or enum.explicit(user, labels, longest=True)):
            return rules
        if pending and _QUOTED_REPLY.search(system) and _CABIN.search(system):
            for value in unread.alternatives(system, labels):
                evidence[value] = (stamp, True)
        pending = False
        for clause in enum.CLAUSES.findall(user):
            values = unread.alternatives(clause, labels)
            if clause.endswith('?') and not asked_preference and inquiry(clause, labels):
                pending = True
                for value in values:
                    if value not in evidence or not evidence[value][1]:
                        evidence[value] = (stamp, False)
            elif values:
                return rules
    for mode in MODES:
        prior = tuple(sorted(v for v, (stamp, reply) in evidence.items()
                             if (mode != 'matching_reply' or reply) and (mode == 'persistent_question' or turn-stamp <= 2)))
        if prior:
            rules[mode] = [unread.Edit(slot, 0, prior, 'cabin_offer_inquiry', turn)]
    return rules
