"""Ground a stored SGD value in the public text that preceded its API snapshot."""

from dataclasses import replace
import re

import numpy as np

from .benchmark_edit_closure_sgd_read_conditional import witnesses
from .benchmark_edit_closure_sgd_slot_posterior import ACCOUNT_NAMES, accounts
from .edit_closure_dialogue import TOKEN
from .edit_closure_sgd_compound_units import evidence as compound_evidence
from .edit_closure_sgd_numeric_grounding import CARDINALS, numeric_evidence, slot_units


QUESTION = re.compile(r'[^.!?]+\?')
COUNT_QUERY = re.compile(r'\b(?:how many|number of)\b')
ANSWER = re.compile(r'(?:(?:for|just|only|i (?:need|want|have)) )?(\w+)(?:,? (?:please|thanks|thank you))?')
CONFIRMED = re.compile(r'\b(?:booked|reserved|confirmed|arranged|registered)\b')
MODAL = re.compile(r"\b(?:if|would|could|might|not|never)\b|n['’]t\b")
CLAUSE = re.compile(r'.+?(?:[!?]+|\.(?=\s|$)|$)')
INFORMATION = re.compile(r'^(?:how (?:much|many)|what (?:is|are|does|do)|(?:can|could|may|should|would|will) (?:i|we|it)|'
                        r'(?:do|does|did|is|are|was|were) (?:i|we|it|there|this|that))\b')
ACTION = re.compile(r'^(?:can|could|may|would) (?:i|we) (?:book|reserve|have|get|make|request)\b')
MODES = ('before_call', 'directional', 'question_answer', 'system_confirmation')


def answer_value(dialogue, paid, turn):
    """Bind a bare count only when the last system question names one count slot."""
    line = dialogue.turns[turn]
    queries = QUESTION.findall(line.system.casefold())
    if len(queries) != 1 or not COUNT_QUERY.search(queries[0]):
        return None
    words = set(TOKEN.findall(queries[0]))
    matching = [i for i, (name, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True))
                if words & slot_units(name, domain)]
    if matching != [paid]:
        return None
    # Preserve punctuation that could turn a range or a follow-up into a bare count.
    answer = ANSWER.fullmatch(line.user.casefold().strip().rstrip('.!'))
    if answer is None:
        return None
    token = CARDINALS.get(answer[1], answer[1])
    domain = dialogue.domains[paid]
    return domain.index(token)-2 if token in domain[2:] else None


def historical_masks(dialogue, paid, stamp, turn):
    if not 0 <= stamp <= turn or turn >= len(dialogue.turns):
        raise ValueError('The log witness used an address outside the causal prefix')
    domain = dialogue.domains[paid]
    before = np.zeros(len(domain)-2, dtype=bool)
    if stamp:
        before = witnesses(dialogue, stamp-1)[paid][2:, 0] > 0.
    scoped = before.copy()
    if stamp and dialogue.slots[paid] in ACCOUNT_NAMES:
        collisions = sum(name in ACCOUNT_NAMES for name in dialogue.slots) > 1
        if collisions:
            user, _ = accounts(dialogue, stamp-1)[paid]
            scoped[:] = False
            if user is not None:
                values, _, direct = user
                if direct and len(values) == 1:
                    value, = values
                    if value in domain[2:]:
                        scoped[domain.index(value)-2] = True
    bridged = scoped.copy()
    reply = answer_value(dialogue, paid, stamp-1) if stamp else None
    if reply is not None:
        bridged[:] = False
        bridged[reply] = True
    # This utterance is visible at the decision and comes from the system side
    # of the snapshot. It may explicitly confirm the preceding API action.
    confirmed = bridged.copy()
    text = dialogue.turns[stamp].system.casefold()
    if slot_units(dialogue.slots[paid], domain) and CONFIRMED.search(text) and not MODAL.search(text) and '?' not in text:
        empty = replace(dialogue.turns[stamp], user='', reference=(), earlier_call={})
        spoken = witnesses(replace(dialogue, turns=(empty,)), 0)[paid][2:, 2] > 0.
        if spoken.sum() == 1 and (not confirmed.any() or np.array_equal(confirmed, spoken)):
            confirmed = spoken
    return before, scoped, bridged, confirmed


def request_text(text):
    clauses = tuple(match[0].strip() for match in CLAUSE.finditer(text))
    return ' '.join(c for c in clauses if not (c.endswith('?') and INFORMATION.search(c.casefold()) and not ACTION.search(c.casefold())))


def terminal_bindings(dialogue, turn, *, only_requests=False):
    """Extract direct current user assertions separately from a historical witness."""
    line = dialogue.turns[turn]
    latest = replace(line, user=request_text(line.user) if only_requests else line.user, system='', reference=(), earlier_call={})
    local = replace(dialogue, turns=(latest,))
    direct = compound_evidence(local, 0, numeric_evidence(local, 0))
    values = {}
    for i, table in enumerate(direct):
        if table is None:
            continue
        indices = np.flatnonzero(table[:, 0] > 0.)
        if len(indices) == 1:
            values[i] = int(indices[0])
    expanded = values.copy()
    for i, (user, _) in accounts(local, 0).items():
        if user is None:
            continue
        candidates, _, directional = user
        if directional and len(candidates) == 1:
            value, = candidates
            domain = dialogue.domains[i]
            if value in domain[2:]:
                expanded[i] = domain.index(value)
    for i in range(len(dialogue.slots)):
        value = answer_value(dialogue, i, turn)
        if value is not None:
            expanded[i] = value+2
    return values, expanded


def enforce(menu, original, weight, bindings, *, require_prior=False):
    """Condition the exact existing decoder on uniquely witnessed terminal bindings."""
    if not bindings:
        return original
    columns, values = zip(*bindings.items(), strict=True)
    matches = np.all(menu.states[:, columns] == values, axis=1)
    if not matches.any() or require_prior and not matches[menu.prior.argmax()]:
        return original
    compatible = np.flatnonzero(matches)
    mixture = weight[:, None]*menu.conditional[:, compatible] + (1.-weight[:, None])*menu.prior[compatible]
    selected = compatible[mixture.argmax(axis=1)]
    return np.where(matches[original], original, selected)
