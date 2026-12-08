"""Construct and rank legal single-slot alternatives to a frozen response."""

from dataclasses import dataclass

import numpy as np

from .edit_closure_sgd_boolean_evidence import words


@dataclass(frozen=True)
class Alternatives:
    response: np.ndarray
    state: np.ndarray
    features: np.ndarray


def mentions(dialogue, turn):
    """The most recent visible exact mention per concrete value and speaker."""
    targets = {words(value) for domain in dialogue.domains for value in domain[2:]}
    widths = {len(t) for t in targets if t}
    latest = {}
    for t, line in enumerate(dialogue.turns[:turn+1]):
        for person, text in enumerate((line.user, line.system)):
            tokens = words(text)
            for n in widths:
                for j in range(len(tokens)-n+1):
                    candidate = tokens[j:j+n]
                    if candidate in targets:
                        latest[person, candidate] = t
    return latest


def alternatives(dialogue, turn, posterior, grid, original, published, paid, protected, heard):
    """Emit a sparse table of closed states and public ranking features."""
    dimensions = tuple(map(len, dialogue.domains))
    if published.shape != original.shape or len(published) != dimensions[paid]-2:
        raise ValueError('Response table does not match its paid field')
    frozen, before = grid[published], grid[original]
    changed = (frozen != before).sum(axis=1)
    paid_values = np.arange(2, dimensions[paid])
    paid_probability = posterior[paid][paid_values]
    if (frozen[:, paid] != before[:, paid]).any() or (changed > 2).any():
        raise ValueError('The inherited decoder exceeded the edit or read budget')
    responses, states, features = [], [], []
    for slot, domain in enumerate(dialogue.domains):
        if slot == paid:
            continue
        p = posterior[slot]
        ranking = np.argsort(-p, kind='stable')
        top, second = ranking[:2]
        user = np.array([heard.get((0, words(v)), -1) if j > 1 else -1 for j, v in enumerate(domain)])
        system = np.array([heard.get((1, words(v)), -1) if j > 1 else -1 for j, v in enumerate(domain)])
        candidates = {top, second, *np.flatnonzero((user == turn) | (system == turn))}
        if slot in protected:
            candidates.intersection_update((protected[slot],))
        prior = frozen[:, slot]
        rest = changed - (before[:, slot] != prior)
        boolean = set(domain[2:]) == {'true', 'false'}
        numeric = all(v.isdecimal() for v in domain[2:])
        for value in sorted(candidates):
            group = np.flatnonzero((prior != value) & (rest + (before[:, slot] != value) <= 2))
            if not len(group):
                continue
            actual = frozen[group].copy()
            actual[:, slot] = value
            old = prior[group]
            fixed = (p[value], p[top]-p[second], value == top, value == second,
                     user[value] >= 0, user[value] == turn, system[value] >= 0, system[value] == turn,
                     value == 0, value == 1, boolean, numeric, slot in protected, np.log1p(len(domain)))
            features.append(np.column_stack((
                *[np.full(len(group), value) for value in fixed], p[old], p[value]-p[old],
                user[old] >= 0, system[old] >= 0, old == 0, old == 1,
                before[group, slot] == prior[group], changed[group], paid_probability[group],
                paid_values[group] == frozen[group, paid],
            )).astype(np.float32))
            responses.append(group)
            states.append(np.ravel_multi_index(actual.T, dimensions))
    if not features:
        return Alternatives(np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty((0, 24), dtype=np.float32))
    return Alternatives(np.concatenate(responses), np.concatenate(states), np.concatenate(features))


def winning_rows(response, scores):
    """Choose each branch's highest expected improvement, breaking ties stably."""
    order = np.lexsort((-scores, response))
    return order[np.r_[True, response[order[:-1]] != response[order[1:]]]] if len(order) else order
