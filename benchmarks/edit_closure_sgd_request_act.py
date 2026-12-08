"""Distinguish explicit slot requests from questions about a system offer."""

import re

from . import edit_closure_sgd_boolean_evidence as boolean
from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_enum_commitment as enum
from .edit_closure_dialogue import TOKEN
from .edit_closure_sgd_quantity_scope import normalize_intent


earlier, persistent, preference = revisions.earlier, revisions.persistent, revisions.preference
MODES = ('typed_requests', 'offer_information', 'combined')
_ACTION = re.compile(r'^\s*(?:can|could|would|will) you (?:please )?'
                     r'(?:find|look for|search for|recommend|book|reserve|show me)\b')
_INFO_PREFIX = re.compile(r'\b(?:tell me|check|see|find out) (?:if|whether|what|how)\b')
_CABIN_SCOPE = re.compile(r'^\s+(?:class|fare|seats?|tickets?|flights?|booking)\b')
_OFFER_QUESTION = re.compile(r'^\s*(?:(?:is|was) (?:it|this|that) for|did you (?:say|find|offer|mean))\b')
_OFFER_ANSWER = re.compile(r"^\s*(?:no[\s,.!]+)?(?:it|this|that)(?: is|'s| was) for\b")


def action_request(clause):
    request = _ACTION.sub('i want', clause, count=1)
    if request != clause and not enum.UNCOMMITTED.search(clause) and not _INFO_PREFIX.search(clause):
        return request
    return None


def typed_requests(dialogue, turn):
    """Ground action questions in the same request semantics as declaratives."""
    user = normalize_intent(dialogue.turns[turn].user)
    if enum.RESET.search(user) or preference.REOPEN.search(user):
        return []
    concepts = boolean.concepts(dialogue)
    votes = {}
    for clause, _ in persistent.clauses(user):
        request = action_request(clause)
        if request is None:
            continue
        for i, value in boolean.assertions(request, concepts).items():
            votes.setdefault(i, set()).add(dialogue.domains[i].index(str(value).lower()))
        for i, name in enumerate(dialogue.slots):
            if name not in earlier.PREFERENCE_SLOTS:
                continue
            domain = dialogue.domains[i]
            labels = {v: tuple(TOKEN.findall(word)) for v, word in enumerate(domain[2:], 2)}
            tokens, words, matches = enum.matches(request, labels, longest=True)
            for start, stop, value in matches:
                if not enum.POLARITY.intersection(words[:start]) and _CABIN_SCOPE.match(request[tokens[stop-1].end():]):
                    votes.setdefault(i, set()).add(value)

    result = []
    for i, values in votes.items():
        if len(values) != 1:
            continue
        value, = values
        domain = dialogue.domains[i]
        # The strongest allowed correction beyond a blank is a strict suffix of a scoped label.
        label = domain[value].split()
        prior = (0, *(j for j, other in enumerate(domain[2:], 2)
                      if len(other.split()) < len(label) and label[-len(other.split()):] == other.split()))
        result.append(earlier.Edit(i, value, prior, 'typed_request', turn))
    return result


def offer_information(dialogue, turn, addresses):
    """Remove a contradicted quantity from an offer clarification without ownership."""
    names = earlier.unit_names(dialogue)
    readable = {i for i, _ in addresses}
    typed = [(i, name, domain, unit) for i, (name, domain, unit) in
             enumerate(zip(dialogue.slots, dialogue.domains, names, strict=True))
             if unit and name in earlier.TRANSACTION_SLOTS | earlier.OTHER_QUANTITIES and i not in readable]
    if not typed:
        return []
    statement_units = frozenset().union(*names)
    owned, pending, information = set(), {}, {}
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        user, system = normalize_intent(line.user), preference.normalize(line.system)
        if enum.RESET.search(user) or preference.REOPEN.search(user):
            owned.clear()
            pending.clear()
            information.clear()
            continue
        clauses = tuple(persistent.clauses(user))
        system_words = set(TOKEN.findall(system))
        query = {}
        for i, name, domain, unit in typed:
            spoken, offered = earlier.recap_count(system, domain, unit, name)
            if i in pending and _OFFER_ANSWER.search(system) and offered is not None and offered != pending[i]:
                information[i] = (tuple(sorted({pending[i], offered})), stamp)
            if (earlier.BARE_COUNT.fullmatch(user) and earlier.ASK_COUNT.search(system)
                    and unit & system_words):
                owned.add(i)
            if spoken and earlier.RECAP.search(system) and earlier.ACCEPTANCE.search(user):
                owned.add(i)
            for clause, mark in clauses:
                mentioned, value = earlier.recap_count(clause, domain, unit, name)
                if mark == '?' and _OFFER_QUESTION.search(clause):
                    if value is not None:
                        query.setdefault(i, set()).add(value)
                    continue
                request = action_request(clause)
                direct, _ = revisions.user_event(request or clause, mark, domain, unit, name, statement_units)
                if direct or (mentioned and mark != '?' and not persistent._INFO.search(clause)):
                    owned.add(i)
        pending = {i: next(iter(v)) for i, v in query.items() if len(v) == 1}
    return [earlier.Edit(i, 0, prior, 'offer_clarification', stamp) for i, (prior, stamp) in information.items()
            if i not in owned]


def proposals(dialogue, turn, addresses):
    requests = typed_requests(dialogue, turn)
    info = offer_information(dialogue, turn, addresses)
    return dict(zip(MODES, (requests, info, [*requests, *info]), strict=True))
