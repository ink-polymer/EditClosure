"""Scope scalar mentions to their schema slot before ranking SGD states."""

import numpy as np

from . import edit_closure_sgd_evidence as legacy
from .edit_closure_dialogue import NUMBER_WORDS, TOKEN


GENERIC = frozenset(('number', 'of', 'the', 'in', 'for', 'count', 'total', 'minimum', 'maximum', 'size'))
LINKS = frozenset(('of', 'is', 'are'))
MODIFIERS = frozenset(('double', 'single', 'separate', 'additional', 'more', 'extra', 'hotel'))
ALTERNATIVES = frozenset(('and', 'or', 'to', 'through'))
CARDINALS = {name: str(i) for i, name in enumerate(NUMBER_WORDS)}


def slot_units(slot, domain):
    if len(domain) < 3 or not all(v.isascii() and v.isdecimal() and len(v) <= 2 for v in domain[2:]):
        return frozenset()
    stems = set(TOKEN.findall(slot.casefold())) - GENERIC
    return frozenset(form for noun in stems for form in (noun, noun + 's', noun.removesuffix('s')))


def explicit_unit(text, tokens, words, position, units):
    """Recognize a count with a neighboring unit or a unit followed by a count."""
    number = tokens[position]
    if ((number.start() >= 2 and text[number.start() - 1] == '.' and text[number.start() - 2].isdigit())
            or (text[number.end():number.end() + 1] == '.' and text[number.end() + 1:number.end() + 2].isdigit())):
        return False
    for step in (1, 2):
        right = position + step
        if right < len(words) and words[right] in units and (step == 1 or words[position + 1] in MODIFIERS):
            between = text[number.end():tokens[right].start()]
            if all(ch.isalpha() or ch.isspace() or ch == '-' for ch in between):
                return True
        left = position - step
        if left >= 0 and words[left] in units and (step == 1 or words[position - 1] in LINKS):
            between = text[tokens[left].end():number.start()]
            if (step == 2 or ':' in between or '=' in between) and all(
                ch.isalpha() or ch.isspace() or ch in ':=' for ch in between
            ):
                return True
    return False


def bound_number(text, tokens, words, position, units):
    if explicit_unit(text, tokens, words, position, units):
        return True
    # Let both ends of “one or two rooms” reach the ambiguity check.
    if position + 2 < len(words) and words[position + 1] in ALTERNATIVES:
        end = position + 2
        joiner = text[tokens[position].end():tokens[end].start()].strip()
        if joiner != words[position + 1]:
            return False
    elif position + 1 < len(words) and text[tokens[position].end():tokens[position + 1].start()].strip() == '-':
        end = position + 1
    else:
        return False
    return (words[end].isdigit() or words[end] in CARDINALS) and explicit_unit(text, tokens, words, end, units)


def numeric_evidence(dialogue, turn):
    units = tuple(slot_units(slot, values) for slot, values in zip(dialogue.slots, dialogue.domains, strict=True))
    answers = tuple(None if not unit else np.zeros((len(domain), 5))
                    for domain, unit in zip(dialogue.domains, units, strict=True))
    for table, domain, unit in zip(answers, dialogue.domains, units, strict=True):
        if table is None:
            continue
        indices = {label: i for i, label in enumerate(domain[2:], 2)}
        for i, step in enumerate(dialogue.turns[:turn + 1]):
            weight = 1. / (1. + turn - i)
            for side, line in enumerate((step.user, step.system)):
                text = line.casefold()
                if not text:
                    continue
                tokens = tuple(TOKEN.finditer(text))
                words = tuple(t.group() for t in tokens)
                latest = {CARDINALS.get(word, word): p for p, word in enumerate(words)
                          if (word.isdigit() or word in CARDINALS) and bound_number(text, tokens, words, p, unit)}
                positive, negative = [], []
                for label, found in latest.items():
                    value = indices.get(label)
                    if not side and legacy.negatively_mentioned(words, found):
                        if value is not None:
                            table[value, 4] = weight
                            negative.append(value)
                    else:
                        if not side and value is not None:
                            table[value, 4] = 0.
                        positive.append(value)
                if positive or any(table[v, 0] > 0 for v in negative):
                    table[:, 2 * side:2 * side + 2] = 0.
                if len(positive) == 1 and positive[0] is not None:
                    (value,) = positive
                    table[:, 2 * side + 1] = weight
                    table[value, 2 * side:2 * side + 2] = weight, 0.
    return answers


def protects(states, frozen, proposed, numeric, *, require_system=False):
    """Keep a frozen value backed by an unambiguous numeric user statement."""
    for slot in np.flatnonzero(states[frozen] != states[proposed]):
        table = numeric[slot]
        if table is None:
            continue
        old = table[states[frozen, slot]]
        if old[0] > 0. and (not require_system or old[2] > 0.):
            return True
    return False
