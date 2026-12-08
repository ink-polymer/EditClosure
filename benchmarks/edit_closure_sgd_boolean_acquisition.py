"""Forecast single-read accuracy after a public terminal-state edit."""

from collections import Counter

import numpy as np
from scipy.optimize import minimize_scalar


ARMS = ('unchanged_forecast', 'transported_mean', 'transported_consensus', 'transported_guarded')


def edit_map(states, scope, claims, turn):
    """Apply the frozen guarded Boolean policy to the whole closed state space."""
    active = {i: c.value for i, c in claims.items() if c.turn == turn or c.source == 'answer'}
    if not active:
        return np.arange(len(states))
    eligible = states[scope]
    patched = states.copy()
    for slot, value in active.items():
        column = eligible[:, slot]
        if not (column == column[0]).all() or column[0] == value:
            patched[:, slot] = value
    index = {tuple(state): i for i, state in enumerate(states)}
    return np.asarray([index.get(tuple(state), i) for i, state in enumerate(patched)])


def expectation(laws, table, mapping):
    """Return accuracy with the original and the pushed-forward joint law."""
    rows = np.arange(len(table))
    unchanged = laws[:, rows, table].sum(axis=1)
    matches = table[:, None] == mapping[None, :]
    transported = np.sum(laws * matches, axis=(1, 2))
    return np.stack((unchanged, transported))


def fit_weight(services, target_probability):
    """Estimate a shared transport weight using service-balanced terminal log loss."""
    probability = np.asarray(target_probability)
    if np.array_equal(probability[:, 0], probability[:, 1]):
        return 0.
    sizes = Counter(services)
    weights = np.asarray([1. / (len(sizes) * sizes[s]) for s in services])

    def loss(weight):
        mass = (1.-weight)*probability[:, 0]+weight*probability[:, 1]
        return float(-weights@np.log(mass))

    maximum = 1.-1e-9
    fit = minimize_scalar(loss, bounds=(0., maximum), method='bounded', options={'xatol': 1e-12})
    if not fit.success:
        raise ValueError(f'Terminal transport calibration failed: {fit.message}')
    return float(min((0., fit.x, maximum), key=loss))


def select(forecast, incumbent, supported, weight, margin):
    ordinary = forecast[:, 0]-forecast[incumbent, 0]
    transported = (1.-weight)*ordinary+weight*(forecast[:, 1]-forecast[incumbent, 1])
    consensus = np.minimum(ordinary.min(axis=1), transported.min(axis=1))
    allowed = np.asarray([supported[incumbent] <= other for other in supported])
    values = (ordinary.mean(axis=1), transported.mean(axis=1), consensus, np.where(allowed, consensus, -np.inf))
    chosen = {}
    for mode, advantage in zip(ARMS, values, strict=True):
        q = int(advantage.argmax())
        chosen[mode] = q if advantage[q] > margin else incumbent
    return chosen, allowed.tolist()
