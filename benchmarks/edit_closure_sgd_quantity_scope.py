"""Admit unread quantity edits only while the supporting request is in scope."""

from dataclasses import replace
import re

import numpy as np

from . import edit_closure_sgd_count_revisions as revision
from . import edit_closure_sgd_interval_route as interval


MODES = ('default_one', 'open_default_one', 'later_corroboration', 'open_or_corroborated')
ROUTES = ('all_states', 'explicit_default_scope', 'corroborated_scope')
earlier, persistent = revision.earlier, revision.persistent
_QUANTIFIER = re.compile(r'\b(?:at least|at most|as many as|up to|more than|less than|between|minimum|maximum)\b')
_FINAL = re.compile(r'\b(?:booked|reserved|purchased|confirmed|completed|successfully (?:bought|scheduled))\b')
_CONFIRMATION = re.compile(r'\b(?:confirm|recap|verify|that is correct|for a total of|in total)\b')
_FUTURE_INTENT = re.compile(r"\b(i|we)(?:'ll| will| would| am going to| are going to)\s+"
                            r"(?:(only|just|actually)\s+)?(?:be\s+)?(need|want)(?:ing)?\b")


def normalize_intent(text):
    return _FUTURE_INTENT.sub(lambda m: ' '.join(piece for piece in m.groups() if piece),
                             revision.preference.normalize(text))


def supports(dialogue, turn):
    """Use current explicit requests and later public same-unit evidence."""
    normalized = replace(dialogue, turns=tuple(replace(t, user=normalize_intent(t.user)) for t in dialogue.turns[:turn+1]))
    directed, active, *_ = revision.trace(normalized, turn)
    units = earlier.unit_names(dialogue)
    default, opened, verified = [], [], []
    for slot, claim in directed.items():
        if active.get(slot) != claim:
            continue
        domain, name = dialogue.domains[slot], dialogue.slots[slot]
        count = str(domain[claim.value])
        user = revision.preference.normalize(dialogue.turns[claim.turn].user)
        if _QUANTIFIER.search(user):
            continue
        corroborated, completed = False, False
        latest = claim.value
        for line in dialogue.turns[claim.turn + 1:turn + 1]:
            system = revision.preference.normalize(line.system)
            known, value = earlier.recap_count(system, domain, units[slot], name)
            if known:
                latest = value
                corroborated = value == claim.value and bool(_CONFIRMATION.search(system))
            if '?' not in system and earlier.TRANSACTION.search(system) and _FINAL.search(system):
                completed = True
        if latest != claim.value:
            continue
        if corroborated:
            verified.append(earlier.Edit(slot, claim.value, tuple(range(2, len(domain))), claim.source, claim.turn))
        if '1' in domain[2:] and count.isdecimal() and int(count) > 1:
            edit = earlier.Edit(slot, claim.value, (domain.index('1'),), claim.source, claim.turn)
            default.append(edit)
            if not completed:
                opened.append(edit)
    return dict(zip(MODES, (default, opened, verified, [*opened, *verified]), strict=True))


def responses(before, frozen, states, paid, protected, proposed):
    """Extend the frozen response only where it did not already write a slot."""
    updated = earlier.apply(before, states, paid, protected, proposed)
    return np.where(frozen == before, updated, frozen)


def choose_routes(tables, dimensions, reference, claims, margin):
    """Certify switches for all responses, conditional on any declared exact counts."""
    supports = tuple(np.ones(len(t), dtype=bool) for t in tables)
    bounds = interval.bounds(tables, supports, reference)
    by_state = np.transpose(np.unravel_index(bounds.states, dimensions))
    constraints = ((), claims['default_one'], claims['later_corroboration'])
    result = {}
    for method, scope in zip(ROUTES, constraints, strict=True):
        compatible = np.ones(len(by_state), dtype=bool)
        for i, value in scope:
            compatible &= by_state[:, i] == value
        if (method != 'all_states' and not scope) or not compatible.any():
            result[method] = reference
            continue
        weight = compatible / compatible.sum()
        advantage = .75*(bounds.clean @ weight) + bounds.expected_noise_gain(weight)
        result[method] = interval.select(advantage, bounds.lower(compatible), reference, margin)
    return result
