"""Track typed count commitments using only text available at each decision or log stamp."""

import re

import numpy as np

from .edit_closure_dialogue import TOKEN
from .edit_closure_sgd_conditioned_selection import expected, supported_states
from .edit_closure_sgd_evidence import negatively_mentioned
from .edit_closure_sgd_numeric_grounding import CARDINALS, bound_number, slot_units


AFFIRM = re.compile(r'^\s*(?:yes|ye|yeah|yep|correct|exactly|that(?: is|\x27s) (?:right|correct|perfect))\b', re.I)
OVERRIDE = re.compile(r"\b(?:but|however|actually|instead|change|cancel|wrong|no|not|rather|don't)\b", re.I)
RESET = re.compile(r'\b(?:start over|forget (?:that|it|the (?:order|booking|reservation))|never mind|cancel (?:it|everything|the (?:order|booking|reservation)))\b', re.I)
RELATIVE = frozenset(('additional', 'extra', 'more', 'fewer', 'less'))
CONDITIONAL = frozenset(('if', 'might', 'maybe', 'unless'))
MODES = ('confirmed_terminal', 'literal_terminal', 'confirmed_terminal_and_log', 'literal_terminal_and_log',
         'literal_new_forecast_old_guard')


def units(dialogue):
    result = tuple(slot_units(slot, domain) for slot, domain in zip(dialogue.slots, dialogue.domains, strict=True))
    # The Events schema defines this slot as the count of event tickets to find.
    if dialogue.service.rsplit('_', 1)[0] == 'Events' and 'number_of_seats' in dialogue.slots:
        q = dialogue.slots.index('number_of_seats')
        result = tuple(u | {'ticket', 'tickets'} if i == q and u else u for i, u in enumerate(result))
    return result


def utterance_counts(text, domain, names):
    text = text.casefold()
    tokens = tuple(TOKEN.finditer(text))
    words = tuple(m.group() for m in tokens)
    positive, negative = set(), set()
    relative = False
    for i, word in enumerate(words):
        if not (word.isdecimal() or word in CARDINALS) or not bound_number(text, tokens, words, i, names):
            continue
        value = CARDINALS.get(word, word)
        seen = negative if negatively_mentioned(words, i) else positive
        seen.add(value)
        relative |= bool(RELATIVE.intersection(words[max(0, i-1):i+3]))
    if not positive and not negative:
        return False, None
    if relative or CONDITIONAL.intersection(words) or len(positive) != 1 or positive & negative:
        return True, None
    value, = positive
    return True, domain.index(value) if value in domain[2:] else None


def trace(dialogue, stop):
    """Each log stamp precedes that turn's user reply. An assent only uses its own system turn."""
    if not 0 <= stop < len(dialogue.turns):
        raise ValueError('Count evidence must stop within the public prefix')
    names = units(dialogue)
    user = {}
    system = {}
    history = []

    def supported():
        candidates = {i: u for i, (u, t) in user.items()
                      if u is not None and (i not in system or system[i][1] < t or system[i][0] == u)}
        agreement = {i: u for i, u in candidates.items() if i in system and system[i][0] == u}
        return agreement, candidates

    typed = [(i, d, u) for i, (d, u) in enumerate(zip(dialogue.domains, names, strict=True)) if u]
    for t, line in enumerate(dialogue.turns[:stop+1]):
        literal_system = {}
        for i, domain, slot_names in typed:
            known, value = utterance_counts(line.system, domain, slot_names)
            if known:
                system[i] = value, 2*t
                if value is not None:
                    literal_system[i] = value
        history.append(supported())
        if RESET.search(line.user):
            user.clear()
            system.clear()
            literal_system.clear()
        affirms = AFFIRM.search(line.user) and not OVERRIDE.search(line.user)
        for i, domain, slot_names in typed:
            known, value = utterance_counts(line.user, domain, slot_names)
            if known:
                user[i] = value, 2*t+1
            elif affirms and i in literal_system:
                user[i] = literal_system[i], 2*t+1
    return supported(), history


def scoped(states, original, bindings):
    scope = original.copy()
    for slot, value in bindings.items():
        scope &= states[:, slot] == value
    return scope if scope.any() else original


def log_support(anchors, support, history, mode):
    result = []
    for (slot, (stamp, *_)), choice in zip(anchors, support, strict=True):
        value = history[stamp][mode].get(slot)
        if value is not None:
            result.append(np.arange(2, len(choice)+2) == value)
        else:
            result.append(choice)
    return result


def decisions(states, scope, supports, tables, laws, anchors, terminal, history, baseline, old_guard, rate, margin):
    patterns = ((0, False), (1, False), (0, True), (1, True))
    candidates = {}
    evidence = []
    for (mode, reshape_log), name in zip(patterns, MODES[:4], strict=True):
        possible = scoped(states, scope, terminal[mode])
        logs = log_support(anchors, supports, history, mode) if reshape_log else supports
        values = np.asarray([expected(channel, table, support, joint, independent, possible, rate)
                             for (channel, joint, independent), table, support in zip(laws, tables, logs, strict=True)])
        retained = supported_states(tables[baseline], logs[baseline], possible)
        outcomes = [supported_states(table, support, possible) for table, support in zip(tables, logs, strict=True)]
        allowed = [retained <= candidate for candidate in outcomes]
        gain = (values[:, 1:]-values[baseline, 1:]).min(axis=1)
        permitted = {name: allowed}
        if name == MODES[3]:
            permitted[MODES[-1]] = old_guard
        for key, guard in permitted.items():
            eligible = np.where(guard, gain, -np.inf)
            q = int(eligible.argmax())
            candidates[key] = q if eligible[q] > margin else baseline
            evidence.append((possible, logs, guard, gain))
    return candidates, evidence
