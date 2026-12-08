"""Reallocate putative noise-only responses without changing supported clean reads."""

import numpy as np

from .edit_closure_sgd_clean_agreement import common_clean_state


def allocation(answer, support, baseline, credible, shared):
    """Return a feasible decoder maximizing the shared state's uniform response mass."""
    if not support.any():
        support = np.ones_like(support, dtype=bool)
    if not credible[shared]:
        return None
    size = len(credible)
    fixed = np.bincount(answer[support], minlength=size)
    old = np.bincount(baseline, minlength=size)
    quota = np.where(credible, (len(answer)*old+len(baseline)-1)//len(baseline), 0)
    needed = np.maximum(quota-fixed, 0)
    free = np.flatnonzero(~support)
    if needed.sum() > len(free):
        return None
    result = answer.copy()
    obtainable = free.copy()
    # Reserve only the required mass for other states, preferring an existing decode.
    for state in np.flatnonzero(needed):
        if state == shared:
            continue
        keep = obtainable[result[obtainable] == state][:needed[state]]
        obtainable = obtainable[~np.isin(obtainable, keep)]
        deficit = needed[state]-len(keep)
        result[obtainable[:deficit]] = state
        obtainable = obtainable[deficit:]
    result[obtainable] = shared
    assert np.array_equal(result[support], answer[support])
    count = np.bincount(result, minlength=size)
    assert np.all(count[credible]*len(baseline) >= old[credible]*len(answer))
    return result


def select(picks, supports, credible, baseline, rate, margin, addresses=None):
    """Compare existing clean-equivalent addresses with an integer statewise guarantee."""
    anchor = picks[baseline]
    shared = common_clean_state(anchor, supports[baseline])
    chosen = baseline, anchor, 0.
    if shared is None or not credible[shared]:
        return chosen, ()
    order = range(len(picks)) if addresses is None else addresses
    base_count = np.count_nonzero(anchor == shared)
    feasible = []
    for q in order:
        answer, support = picks[q], supports[q]
        if common_clean_state(answer, support) != shared:
            continue
        candidate = allocation(answer, support, anchor, credible, shared)
        if candidate is None:
            continue
        feasible.append(q)
        new_count = np.count_nonzero(candidate == shared)
        gain = rate*(new_count*len(anchor)-base_count*len(answer))/(len(answer)*len(anchor))
        if gain > margin and (gain, q == baseline, -q) > (chosen[2], chosen[0] == baseline, -chosen[0]):
            chosen = q, candidate, float(gain)
    return chosen, tuple(feasible)
