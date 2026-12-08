"""Preserve supported clean outcomes while protecting jointly confirmed states."""

import numpy as np

from .edit_closure_sgd_noise_allocation import allocation, common_clean_state


def confirmed_values(tables):
    bindings = {}
    for i, table in enumerate(tables):
        # The first two rows are the absent and unresolved symbols.
        user = np.flatnonzero(table[2:, 0] > 0.) + 2
        system = np.flatnonzero(table[2:, 2] > 0.) + 2
        if len(user) == len(system) == 1 and user[0] == system[0] and table[user[0], 4] < table[user[0], 0]:
            bindings[i] = int(user[0])
    return bindings


def credible_states(states, explicit, confirmed):
    scope = explicit.copy()
    for i, value in confirmed.items():
        scope &= states[:, i] == value
    # Disagreeing evidence provides no additional restriction.
    return scope if scope.any() else explicit


def select(picks, supports, credible, baseline, rate, margin, *, allow_switch):
    anchor = picks[baseline]
    supported = supports[baseline]
    if not supported.any():
        return baseline, anchor, 0., None
    clean = np.bincount(anchor[supported], minlength=len(credible))*credible
    if not clean.any():
        return baseline, anchor, 0., None
    favored = int(clean.argmax())
    chosen = baseline, anchor, 0., favored
    fixed = common_clean_state(anchor, supported)
    base_count = np.count_nonzero(anchor == favored)
    order = range(len(picks)) if allow_switch and fixed == favored else (baseline,)
    for q in order:
        answer, support = picks[q], supports[q]
        if q != baseline and common_clean_state(answer, support) != fixed:
            continue
        candidate = allocation(answer, support, anchor, credible, favored)
        if candidate is None:
            continue
        count = np.count_nonzero(candidate == favored)
        gain = rate*(count*len(anchor)-base_count*len(answer))/(len(answer)*len(anchor))
        if gain > margin and (gain, q == baseline, -q) > (chosen[2], chosen[0] == baseline, -chosen[0]):
            chosen = q, candidate, float(gain), favored
    return chosen
