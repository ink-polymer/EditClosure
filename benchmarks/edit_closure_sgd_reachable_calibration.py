"""Calibrate terminal probabilities at the resolution needed to choose a read."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .edit_closure_sgd_conditioned_selection import state_payoffs, supported_states


ARMS = ('censored_mean', 'censored_guarded')
EPS = 1e-12
RIDGE = .01


@dataclass(frozen=True)
class Projection:
    states: np.ndarray
    masses: np.ndarray
    features: np.ndarray
    payoffs: np.ndarray
    supported: tuple

    def target(self, state):
        found = np.flatnonzero(self.states == state)
        return int(found[0]) if len(found) else len(self.states)


def project(tables, supports, noisy, joint, original, scope, rate):
    """Collect one group per emitted state and pool zero-payoff states."""
    emitted = np.unique(np.concatenate(tables))
    profiles = np.stack([state_payoffs(k, t, h, rate)[:, emitted]
                         for k, t, h in zip(noisy, tables, supports, strict=True)])
    count = np.stack([np.bincount(t, minlength=len(joint))[emitted]/len(t) for t in tables])
    clean = (profiles[:, 0] - rate*count)/(1.-rate)
    restricted = (profiles[:, 1] - rate*count)/(1.-rate)
    public = tuple(supported_states(t, h, scope) for t, h in zip(tables, supports, strict=True))
    p = joint[emitted]
    nonemitted = np.ones(len(joint), dtype=bool)
    nonemitted[emitted] = False
    # Terminal evidence stays soft, including in the pooled class.
    outside_weight = float(joint[nonemitted].sum())
    outside = np.zeros(10)
    if outside_weight > 0.:
        for j, mask in enumerate((original, scope)):
            outside[j+1] = joint[nonemitted & mask].sum()/outside_weight
    active = np.column_stack((np.ones(len(emitted)), original[emitted], scope[emitted],
                               np.log(np.maximum(EPS, p)), count.mean(axis=0), count.max(axis=0),
                               clean.mean(axis=0), clean.max(axis=0),
                               restricted.mean(axis=0), restricted.max(axis=0)))
    return Projection(emitted, np.r_[p, outside_weight], np.vstack((active, outside)),
                      np.pad(profiles, ((0, 0), (0, 0), (0, 1))), public)


def loss_and_gradient(beta, features, log_masses, starts, labels, weights, rows):
    logits = log_masses+features@beta
    scale = np.maximum.reduceat(logits, starts)
    exp = np.exp(logits-scale[rows])
    total = np.add.reduceat(exp, starts)
    risk = weights@(np.log(total)+scale-logits[labels])+.5*RIDGE*(beta@beta)
    delta = exp/total[rows]*weights[rows]
    delta[labels] -= weights
    return risk, features.T@delta+RIDGE*beta


def fit(records):
    groups, projections, targets = zip(*records, strict=True)
    services, counts = np.unique(groups, return_counts=True)
    per_service = dict(zip(services, counts, strict=True))
    weights = np.asarray([1./per_service[g] for g in groups])
    weights /= weights.sum()
    widths = np.asarray([len(p.masses) for p in projections])
    starts = np.r_[0, widths.cumsum()[:-1]]
    labels = starts+targets
    features = np.concatenate([p.features for p in projections], axis=0)
    masses = np.concatenate([p.masses for p in projections])
    assert np.all(masses[labels] > 0.)
    with np.errstate(divide='ignore'):
        log_masses = np.log(masses)
    rows = np.repeat(np.arange(len(starts)), widths)
    optimized = minimize(loss_and_gradient, np.zeros(features.shape[1]), jac=True, method='L-BFGS-B',
                         args=(features, log_masses, starts, labels, weights, rows),
                         options={'gtol': 1e-8, 'ftol': 1e-12})
    if not optimized.success or not np.isfinite(optimized.fun):
        raise ValueError(f'Terminal probability fit failed: {optimized.message}')
    return optimized.x


def probabilities(projected, beta):
    visible = projected.features@beta
    with np.errstate(divide='ignore'):
        logits = np.log(projected.masses)+visible
    weighted = np.exp(logits-logits.max())
    return weighted/weighted.sum()


def choose(projected, probability, incumbent, margin):
    forecast = projected.payoffs @ probability
    contrast = forecast-forecast[incumbent]
    safe = np.asarray([projected.supported[incumbent] <= options for options in projected.supported])
    selectors = (contrast.mean(axis=1), np.where(safe, contrast.min(axis=1), -np.inf))
    choices = {}
    for mode, score in zip(ARMS, selectors, strict=True):
        best = int(score.argmax())
        choices[mode] = best if score[best] > margin else incumbent
    return choices, forecast
