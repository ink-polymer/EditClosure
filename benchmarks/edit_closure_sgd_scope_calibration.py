"""Calibrate the states excluded by explicit and jointly confirmed constraints."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


BUCKETS = ('confirmed', 'outside_confirmation', 'outside_explicit_binding')
MODES = ('uncalibrated_scope_mass', 'calibrated_scope_mass', 'calibrated_scope_mass_guard', 'worst_excluded_state')
RIDGE = .01


def buckets(explicit, confirmed):
    if explicit.shape != confirmed.shape or not confirmed.any() or np.any(confirmed & ~explicit):
        raise ValueError('The confirmed and explicit scopes must be nested and nonempty')
    return np.where(confirmed, 0, np.where(explicit, 1, 2))


def mass(prior, group):
    return np.bincount(group, weights=prior, minlength=len(BUCKETS))


def posterior(entering, x, weights):
    logits = np.full_like(entering, -np.inf, dtype=float)
    np.log(entering, out=logits, where=entering > 0.)
    logits[..., 1:] += x @ weights
    return softmax(logits, axis=-1)


def fit(entering, features, known, importance):
    x = np.asarray(features)
    counts = np.asarray(entering)
    y = np.eye(len(BUCKETS))[known]
    w = np.asarray(importance)/np.sum(importance)
    if (counts[np.arange(len(counts)), known] <= 0.).any():
        raise ValueError('The fitted state law excludes a supervised evidence bucket')
    offsets = np.full_like(counts, -np.inf, dtype=float)
    np.log(counts, out=offsets, where=counts > 0.)
    size = (x.shape[1], len(BUCKETS)-1)

    def objective(vector):
        beta = vector.reshape(size)
        z = offsets.copy()
        z[:, 1:] += x @ beta
        normalized = logsumexp(z, axis=1)
        value = w @ (normalized-z[np.arange(len(z)), known])+.5*RIDGE*(vector @ vector)
        gradient = x.T @ ((softmax(z, axis=1)-y)[:, 1:]*w[:, None])+RIDGE*beta
        return float(value), gradient.ravel()

    result = minimize(objective, np.zeros(np.prod(size)), jac=True, method='L-BFGS-B')
    if not result.success:
        raise ValueError(f'Evidence calibration failed: {result.message}')
    return result.x.reshape(size)


def gains(payoffs, laws, group, features, weights, anchor):
    """Compare addresses with the same terminal-state law for each pair."""
    delta = np.asarray(payoffs)-payoffs[anchor]
    unchanged, calibrated, pessimistic = [], [], []
    for initial, model in zip(laws, weights, strict=True):
        original = mass(initial, group)
        learnt = posterior(original, features, model)
        means = []
        worst = []
        for i, weight in enumerate(original):
            within = group == i
            if not weight:
                empty = np.zeros(delta.shape[:2])
                means.append(empty)
                worst.append(empty)
            else:
                values = delta[:, :, within]
                central = values @ (initial[within]/weight)
                means.append(central)
                worst.append(central if i == 0 else values.min(axis=2))
        means = np.stack(means, axis=-1)
        unchanged.append(means @ original)
        calibrated.append(means @ learnt)
        pessimistic.append(np.stack(worst, axis=-1) @ learnt)
    min_before = np.concatenate(unchanged, axis=1).min(axis=1)
    min_after = np.concatenate(calibrated, axis=1).min(axis=1)
    min_worst = np.concatenate(pessimistic, axis=1).min(axis=1)
    return min_before, min_after, min_worst


def select(values, eligible, baseline, margin):
    before, after, worst = values
    rows = (before, after, np.where(eligible, after, -np.inf), np.where(eligible, worst, -np.inf))
    result = {}
    for mode, row in zip(MODES, rows, strict=True):
        q = int(row.argmax())
        result[mode] = q if row[q] > margin else baseline
    return result
