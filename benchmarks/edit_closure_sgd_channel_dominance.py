"""Compare one-read branches under every declared SGD noise channel."""

import numpy as np

from .edit_closure_noisy_dialogue import SCENARIOS


EPS = 1e-12


def channel_bounds(hits, observation):
    """Return target-wise extrema over possible factual read values."""
    indices = slice(None) if observation is None else [observation-2]
    factual = hits[indices].astype(float)
    rotated = np.roll(hits, -1, axis=0)[indices]
    uniform = hits.mean(axis=0, keepdims=True)
    expected = np.stack([(1.-rate)*factual+rate*(rotated if kind == 'shift' else uniform)
                         for _, rate, kind in SCENARIOS])
    return expected.min(axis=1), expected.max(axis=1)


def choose(tables, states, history, incumbent, terminal, receipts, margin):
    """Maximize the mean worst-case IID-25 gain after certifying every channel."""
    if not terminal:
        return incumbent
    fixed = np.asarray(tables[incumbent])
    invariant = tuple((i, value if isinstance(value, tuple) else (value,)) for i, value in terminal.items())
    iid25 = next(i for i, (name, _, _) in enumerate(SCENARIOS) if name == 'iid25')
    for address, response in zip(history, tables, strict=True):
        observed = receipts.get(tuple(address))
        if observed is not None and not 2 <= observed < len(response)+2:
            raise ValueError('A receipt must belong to its original return alphabet')
    best, maximum = incumbent, margin
    for q, response in enumerate(tables):
        if q == incumbent or np.array_equal(fixed, response):
            continue
        targets = np.union1d(fixed, response)
        compatible = np.ones(len(targets), dtype=bool)
        for i, allowed in invariant:
            compatible &= np.isin(states[targets, i], allowed)
        targets = targets[compatible]
        if not len(targets):
            continue
        _, old_max = channel_bounds(fixed[:, None] == targets, receipts.get(tuple(history[incumbent])))
        new_min, _ = channel_bounds(np.asarray(response)[:, None] == targets, receipts.get(tuple(history[q])))
        delta = new_min-old_max
        if (delta < -EPS).any():
            continue
        gain = float(delta[iid25].mean())
        if gain > maximum+EPS:
            best, maximum = q, gain
    return best
