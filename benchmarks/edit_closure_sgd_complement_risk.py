"""Keep excluded terminal states in the one-read switch calculation."""

import numpy as np

from .edit_closure_sgd_conditioned_selection import state_payoffs
from .edit_closure_sgd_scope_calibration import mass, posterior


MODES = ('full_state_forecast', 'calibrated_state_forecast', 'public_response_bound', 'legal_response_bound')


def partition(original, refined):
    if not refined.any() or (refined & ~original).any():
        raise ValueError('Count evidence must refine the original nonempty state scope')
    return np.where(refined, 0, np.where(original, 1, 2))


def clean_bounds(table, responses, size, rate):
    """Lower and upper per-state correctness over every clean response in the supplied set."""
    supported = table[responses] if responses.any() else table
    possible = np.bincount(supported, minlength=size)
    noise = rate*np.bincount(table, minlength=size)/len(table)
    return noise+(1.-rate)*(possible == len(supported)), noise+(1.-rate)*(possible > 0)


def outside_bound(tables, supports, size, base, rate):
    """Subtract the best possible incumbent from the worst candidate response, state by state."""
    bounds = [clean_bounds(t, u, size, rate) for t, u in zip(tables, supports, strict=True)]
    change = np.asarray([low-bounds[base][1] for low, _ in bounds])
    change[base] = 0.  # Both sides use the same read and decoder when no switch is made.
    return change


def selection(group, x, priors, weights, channels, tables, supports, guard, base, rate, margin):
    steps = np.asarray([state_payoffs(k, t, s, rate) for k, t, s in zip(channels, tables, supports, strict=True)])
    delta = steps-steps[base]
    legal = [np.ones(len(t), dtype=bool) for t in tables]
    envelopes = [outside_bound(tables, masks, len(group), base, rate) for masks in (supports, legal)]
    scores = [[] for _ in MODES]
    original, fitted = [], []
    for p, beta in zip(priors, weights, strict=True):
        sums = mass(p, group)
        calibrated = posterior(sums, x, beta)
        revised = p*(np.divide(calibrated, sums, out=np.zeros_like(sums), where=sums > 0.))[group]
        original.append(sums)
        fitted.append(calibrated)
        scores[0].append((delta @ p).min(axis=1))
        scores[1].append((delta @ revised).min(axis=1))
        inside = group == 0
        primary = (delta[:, :, inside] @ revised[inside]).min(axis=1)
        for options, bound in zip(scores[2:], envelopes, strict=True):
            options.append(primary+bound[:, ~inside] @ revised[~inside])
    forecast = np.asarray(scores).min(axis=1)
    selected = {}
    for m, values in zip(MODES, forecast, strict=True):
        eligible = np.where(guard, values, -np.inf)
        q = int(eligible.argmax())
        selected[m] = q if eligible[q] > margin else base
    return selected, forecast, np.asarray(original), np.asarray(fitted)
