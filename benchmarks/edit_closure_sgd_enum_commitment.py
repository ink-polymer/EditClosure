"""Apply explicit, scoped categorical commitments to closed response tables."""

import re

import numpy as np

from .edit_closure_dialogue import TOKEN
from .edit_closure_sgd_count_commitment import OVERRIDE, RESET
from .edit_closure_sgd_evidence import negatively_mentioned


SLOTS = frozenset(('seating_class', 'flight_class', 'fare_type', 'airlines', 'airline'))
CLAUSES = re.compile(r'[^,;.!?]+[.!?]?')
REQUEST = re.compile(r'\b(?:want|prefer|choose|need|switch|change|select|book|travel|fly|take|use|request)\b')
UNCOMMITTED = re.compile(r'\b(?:or|if|whether|unless|maybe|might|possibly|except)\b')
INFORMATION = re.compile(r'^\s*(?:is|are|do|does|what|which|who|where|when|how)\b')
POLARITY = frozenset(('no', 'not', 'never', 'without'))
RECAP = re.compile(r'\b(?:(?:please|kindly|can you|could you|need to|need you to|to) (?:confirm|verify)\b'
                   r'|(?:confirm|verify) (?:that|the|these|your)\b)')
ASSENT = re.compile(r"^\s*(?:yes\b|yeah\b|yep\b|correct\b|exactly\b|that(?: is|'s) (?:correct|right)\b)")
REOPEN = re.compile(r'\b(?:new|another|different)\s+(?:flight|trip|ticket|bus|booking|reservation)\b')


def matches(text, labels, *, longest):
    tokens = tuple(TOKEN.finditer(text))
    words = tuple(token.group() for token in tokens)
    found = []
    for value, phrase in labels.items():
        width = len(phrase)
        if width:
            found.extend((i, i+width, value) for i in range(len(words)-width+1) if words[i:i+width] == phrase)
    if longest:
        found = [hit for hit in found if not any(a <= hit[0] and hit[1] <= b and (a, b) != hit[:2]
                                                for a, b, _ in found)]
    return tokens, words, found


def explicit(text, labels, longest):
    candidates = set()
    for clause in CLAUSES.findall(text):
        if INFORMATION.search(clause) or UNCOMMITTED.search(clause):
            continue
        tokens, words, items = matches(clause, labels, longest=longest)
        for start, _, value in items:
            before = clause[:tokens[start].start()]
            if (REQUEST.search(before) and not POLARITY.intersection(words[:start])
                    and not negatively_mentioned(words, start)):
                candidates.add(value)
    return candidates


def confirmed(user, system, labels):
    if not ASSENT.search(user) or OVERRIDE.search(user) or not RECAP.search(system) or UNCOMMITTED.search(system):
        return set()
    _, words, items = matches(system, labels, longest=True)
    proposed = {v for start, _, v in items if not negatively_mentioned(words, start)}
    _, _, said = matches(user, labels, longest=True)
    if {v for _, _, v in said} - proposed:
        return set()
    return proposed


def recent_commitment(dialogue, turn, user, system, labels):
    if turn == 0 or OVERRIDE.search(user) or REOPEN.search(user):
        return None, False
    previous = dialogue.turns[turn-1].user.casefold().replace('’', "'")
    previous = re.sub(r"n['’]t\b", ' not', previous)
    if RESET.search(previous):
        return None, False
    values = explicit(previous, labels, True)
    if len(values) != 1:
        return None, False
    inherited, = values
    _, _, now = matches(user, labels, longest=True)
    _, system_words, offered = matches(system, labels, longest=True)
    if (any(v != inherited for _, _, v in (*now, *offered))
            or any(negatively_mentioned(system_words, start) for start, _, _ in offered)):
        return None, False
    return inherited, bool(offered) and not UNCOMMITTED.search(system)


def commitments(dialogue, turn):
    item = dialogue.turns[turn]
    user = item.user.casefold().replace('’', "'")
    user = re.sub(r"n['’]t\b", ' not', user)
    system = item.system.casefold().replace('’', "'")
    arms = {m: {} for m in ('literal', 'longest', 'recap', 'carry', 'echo')}
    if RESET.search(user):
        return arms
    for slot, (name, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True)):
        if name not in SLOTS:
            continue
        labels = {i: tuple(TOKEN.findall(value)) for i, value in enumerate(domain[2:], 2)}
        literal = explicit(user, labels, False)
        longest = explicit(user, labels, True)
        if len(literal) == 1:
            arms['literal'][slot], = literal
        if len(longest) == 1:
            arms['longest'][slot], = longest
            arms['carry'][slot] = arms['echo'][slot] = arms['longest'][slot]
        elif not longest:
            prior, echoed = recent_commitment(dialogue, turn, user, system, labels)
            if prior is not None:
                arms['carry'][slot] = prior
                if echoed:
                    arms['echo'][slot] = prior
        recap = longest if longest else confirmed(user, system, labels)
        if len(recap) == 1:
            arms['recap'][slot], = recap
    return arms


def write_table(table, states, patch):
    """Apply a partial overwrite in the original ordered Cartesian state space."""
    if not patch:
        return table
    lookup = {tuple(state): i for i, state in enumerate(states)}
    mapped = {}
    for source in np.unique(table):
        state = states[source].copy()
        for slot, target in patch.items():
            state[slot] = target
        mapped[source] = lookup.get(tuple(state), source)
    return np.asarray([mapped[i] for i in table], dtype=table.dtype)
