"""Protect clean answers when moving a single read to another address."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Requirements:
    states: np.ndarray
    clean: np.ndarray
    quotas: np.ndarray


def support_mask(states, slot, support, *, persistent):
    """Use a visible value or a compatible persistence hypothesis for each state."""
    if len(support) == 0:
        raise ValueError('A read alphabet must be nonempty')
    visible = support if support.any() else np.ones_like(support)
    possible = np.broadcast_to(visible[:, None], (len(support), len(states))).copy()
    if persistent:
        guesses = states[:, slot]-2
        printable = (guesses >= 0) & (guesses < len(support))
        compatible = printable & visible[np.clip(guesses, 0, len(support)-1)]
        columns = np.flatnonzero(compatible)
        possible[:, columns] = False
        possible[guesses[columns], columns] = True
    return possible


def requirements(incumbent, old_support, scope, alphabet):
    """Retain every credible state's clean success and exact uniform-noise quota."""
    states, counts = np.unique(incumbent, return_counts=True)
    credible = scope[states]
    states, counts = states[credible], counts[credible]
    if len(states) != old_support.shape[1] or len(incumbent) != old_support.shape[0]:
        raise ValueError('Support columns must follow the protected terminal states')
    can_succeed = ((incumbent[:, None] == states) & old_support).any(axis=0)
    quotas = (counts*alphabet+len(incumbent)-1)//len(incumbent)
    return Requirements(states, can_succeed, quotas)


def certified(table, new_support, required, *, protect_noise):
    hits = table[:, None] == required.states
    clean = np.all(~new_support | hits, axis=0)
    return bool(np.all(~required.clean | clean)
                and (not protect_noise or np.all(hits.sum(axis=0) >= required.quotas)))


def allocate(candidate, new_support, required, scores, pool, *, protect_noise):
    """Optimize an additive forecast subject to the clean and quota constraints."""
    if not (np.array_equal(pool, np.unique(pool)) and scores.shape == (len(candidate), len(pool))):
        raise ValueError('The score columns must be distinct terminal states in sorted order')
    forced = new_support & required.clean[None, :]
    if np.any(forced.sum(axis=1) > 1):
        return None
    slots = np.flatnonzero(forced.any(axis=1))
    outcome = pool[scores.argmax(axis=1)]
    if len(slots):
        outcome[slots] = required.states[forced[slots].argmax(axis=1)]
    if protect_noise:
        free = np.flatnonzero(~forced.any(axis=1))
        protected_hits = (outcome[slots, None] == required.states).sum(axis=0)
        demand = np.maximum(required.quotas-protected_hits, 0)
        if demand.sum() > len(free):
            return None
        obligations = np.repeat(required.states, demand)
        if len(obligations):
            columns = np.searchsorted(pool, obligations)
            opportunity_cost = scores[free].max(axis=1)[:, None]-scores[free[:, None], columns]
            rows, edges = linear_sum_assignment(opportunity_cost)
            outcome[free[rows]] = obligations[edges]
    assert certified(outcome, new_support, required, protect_noise=protect_noise)
    return outcome
