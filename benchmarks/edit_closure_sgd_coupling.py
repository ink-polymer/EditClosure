"""Marginal-preserving categorical tree couplings for closed SGD states."""

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax, xlogy


TYPES = ('boolean', 'enum', 'numeric')
TYPE_PAIRS = tuple((a, b) for i, a in enumerate(TYPES) for b in TYPES[i:])
KINDS = ('present', 'mode')
EPS = np.finfo(float).tiny
RIDGE = .02
TEMPERATURE = .03


def binary_joint(a, b, log_odds):
    """Solve the fixed-margin two-by-two table and its derivative in log odds."""
    a, b, log_odds = np.broadcast_arrays(a, b, log_odds)
    a, b = np.clip(a, 0., 1.), np.clip(b, 0., 1.)
    flip_a, flip_b = a > .5, b > .5
    a, b = np.where(flip_a, 1. - a, a), np.where(flip_b, 1. - b, b)
    direction = np.where(flip_a ^ flip_b, -1., 1.)
    odds = np.exp(direction * log_odds)
    offset = 1. + (odds - 1.) * (a + b)
    numerator = 2. * odds * a * b
    root = np.sqrt(np.maximum(0., offset**2 - 2. * (odds - 1.) * numerator))
    joint = np.clip(numerator / (offset + root), 0., np.minimum(a, b))
    cells = np.stack((1. - a - b + joint, b - joint, a - joint, joint), axis=-1)
    # The odds derivative is the harmonic combination of the cells and vanishes on the boundary.
    bound = cells.min(axis=-1)
    ratio = np.divide(bound[..., None], cells, out=np.ones_like(cells), where=cells > 0.)
    slope = bound / ratio.sum(axis=-1)
    permutation = np.arange(4) ^ (2 * flip_a + flip_b)[..., None]
    return np.take_along_axis(cells, permutation, axis=-1), slope


def membership(p, kind):
    values = np.arange(len(p))
    return values > 0 if kind == 'present' else values == p.argmax()


def pair_context(type_names, posterior, age, explicit, names, vocabulary, i, j):
    types = tuple(sorted((type_names[i], type_names[j])))
    paired = names[i, j]
    a, b = posterior[i].max(), posterior[j].max()
    strength = min(a, b)
    common = (1., strength, abs(a - b), min(age[i], age[j]), abs(age[i] - age[j]),
              float(explicit[i]) + explicit[j], *(float(types == key) for key in TYPE_PAIRS))
    return (*common, *(float(paired == key) for key in vocabulary))


def fit_odds(a, b, target, x, weight, service, ridge=RIDGE):
    """Fit log odds from the original paired slot labels, with partial pooling."""
    start = np.zeros(x.shape[1])
    independent, _ = binary_joint(a, b, 0.)
    row = np.arange(len(a))
    sign = np.where(target % 3 == 0, 1., -1.)
    old = np.log(np.maximum(independent[row, target], EPS))

    def objective(theta):
        argument = np.tanh((x @ theta) / 4.)
        cells, slope = binary_joint(a, b, 4. * argument)
        selected = np.maximum(cells[row, target], EPS)
        excess = np.bincount(service, weights=(old - np.log(selected)) * weight)
        influence = softmax(excess / TEMPERATURE)[service]
        residual = -weight * influence * sign * (slope / selected) * (1. - argument**2)
        loss = TEMPERATURE * (logsumexp(excess / TEMPERATURE) - np.log(len(excess)))
        return loss + .5 * ridge * (theta @ theta), x.T @ residual + ridge * theta

    result = minimize(objective, start, jac=True, method='L-BFGS-B', options={'maxiter': 150})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f'SGD odds calibration failed: {result.message}')
    return result.x, float(result.fun)


def edge_factor(a, b, bit_a, bit_b, log_odds):
    """Lift a binary association to categorical values sharing the same group."""
    margin_a, margin_b = a[bit_a].sum(), b[bit_b].sum()
    target, _ = binary_joint(margin_a, margin_b, log_odds)
    base, _ = binary_joint(margin_a, margin_b, 0.)
    ratio = np.divide(target, base, out=np.ones_like(target), where=base > 0.)
    select = 2 * bit_a[:, None] + bit_b[None, :]
    info = float(xlogy(target, ratio).sum())
    return ratio[select], info


@lru_cache(maxsize=32)
def state_grid(dimensions):
    return np.indices(dimensions, dtype=np.int16).reshape(len(dimensions), -1).T


def tree_law(posterior, edges):
    """The maximum-info spanning forest keeps every input marginal exact."""
    states = state_grid(tuple(map(len, posterior)))
    mass = np.prod([p[states[:, i]] for i, p in enumerate(posterior)], axis=0)
    groups = list(range(len(posterior)))
    picked = []
    for i, j, factor, info, kind in sorted(edges, key=lambda edge: (-edge[3], edge[0], edge[1], edge[4])):
        if groups[i] == groups[j] or info <= 1e-14:
            continue
        mass *= factor[states[:, i], states[:, j]]
        old, new = groups[j], groups[i]
        groups = [new if g == old else g for g in groups]
        picked.append((i, j, kind))
    np.testing.assert_allclose(mass.sum(), 1., atol=1e-11, rtol=0.)
    for i, p in enumerate(posterior):
        np.testing.assert_allclose(np.bincount(states[:, i], weights=mass, minlength=len(p)), p, atol=1e-11, rtol=0.)
    return states, mass, picked


def pairs(dialogue):
    service = dialogue.service.rsplit('_', 1)[0]
    return {(i, j): (service, *sorted((dialogue.slots[i], dialogue.slots[j])))
            for i, j in combinations(range(len(dialogue.slots)), 2)}
