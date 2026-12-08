"""Reallocate the responses of a fixed read while certifying clean hits and noise quotas."""

import numpy as np

from .edit_closure_sgd_clean_transport import Requirements, allocate, support_mask


MODES = ('visible_role', 'persistent_role', 'visible_confirmed', 'persistent_confirmed',
         'visible_protect_all', 'persistent_protect_all')


def protection(states, table, slot, support, scope, *, persistent, all_clean=False):
    """A row is fixed only if it can already be correct for a protected state."""
    emitted, counts = np.unique(table, return_counts=True)
    quotas = counts*scope[emitted]
    active = np.ones(len(emitted), dtype=bool) if all_clean else scope[emitted]
    protected = emitted[active]
    possible = support_mask(states[protected], slot, support, persistent=persistent)
    fixed = possible & (table[:, None] == protected)
    return Requirements(protected, np.ones(len(protected), dtype=bool), quotas[active]), fixed


def optimize(table, required, fixed, score, pool):
    answer = allocate(table, fixed, required, score, pool, protect_noise=True)
    if answer is None:
        raise ValueError('The original response table must satisfy its own same-address constraints')
    return answer


def realized_protection(states, slot, support, scope, target, reply, *, persistent):
    possible = support_mask(states[[target]], slot, support, persistent=persistent)
    return bool(scope[target]), bool(possible[reply, 0])
