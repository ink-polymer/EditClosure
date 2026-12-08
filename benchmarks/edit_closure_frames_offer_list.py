"""Source marginals for a mixture of ordered historical offers and free references."""

import numpy as np
from scipy.optimize import linear_sum_assignment


COMPONENTS = ('free', 'ascending', 'consecutive', 'descending')


def prefix_products(w):
    """Mass ending at each possible offer, with strictly increasing positions."""
    forward = w.copy()
    for i in range(1, len(w)):
        forward[i] *= np.r_[0., np.cumsum(forward[i - 1][:-1])]
    return forward


def components(w):
    """Unnormalized mass and per-position class mass for each list family."""
    k, n = w.shape
    norm = w.sum(axis=1)
    z = norm.prod()
    out = [(z, w * (z / norm)[:, None])]
    real = w[:, 1:]  # Class zero represents a current or unavailable referent.
    for kind in COMPONENTS[1:]:
        mass = np.zeros_like(w)
        if k < n:
            if kind == 'consecutive':
                starts = np.arange(n - k)
                idx = starts + np.arange(k)[:, None]
                weights = real[np.arange(k)[:, None], idx].prod(axis=0)
                mass[np.arange(k)[:, None], 1 + idx] = weights
            else:
                order = real if kind == 'ascending' else real[:, ::-1]
                forward = prefix_products(order)
                backward = prefix_products(order[::-1, ::-1])[::-1, ::-1]
                joint = np.divide(forward * backward, order, out=np.zeros_like(order), where=order > 0)
                mass[:, 1:] = joint if kind == 'ascending' else joint[:, ::-1]
        out.append((mass[0].sum(), mass))
    return out


def admissible(y):
    d = np.diff(y)
    known = min(y) > 0
    return np.array([True, known and np.all(d > 0), known and np.all(d == 1),
                     known and np.all(d < 0)])


def fit(rows):
    ratios = []
    for _, ids, p, ys in rows:
        assert list(ids) == sorted(ids) and ids[0] == 0
        y = [ids.index(f) for f in ys]
        zs = np.array([z for z, _ in components(np.asarray(p))])
        if zs[1] > 0:
            ratios.append(admissible(y) / zs)
    # One pseudo-observation per mixture component keeps the free model available.
    likelihood = np.array(ratios)
    weights = np.full(len(COMPONENTS), 1 / len(COMPONENTS))
    for _ in range(10000):
        responsibility = likelihood * weights
        updated = 1 + (responsibility / responsibility.sum(axis=1, keepdims=True)).sum(axis=0)
        updated /= updated.sum()
        if np.max(abs(updated - weights)) < 1e-10:
            return updated
        weights = updated
    raise ValueError('Mixture likelihood did not converge')


class OfferList:
    def __init__(self, p, weights):
        self.p = np.asarray(p, dtype=float)
        np.testing.assert_allclose(self.p.sum(axis=1), 1.)
        c = components(self.p)
        zs = np.array([z for z, _ in c])
        active = weights * (zs > 0)
        self.scale = np.divide(active / active.sum(), zs, out=np.zeros_like(zs), where=zs > 0)
        self.prior = sum(s * m for s, (_, m) in zip(self.scale, c, strict=True))

    def condition(self, link, column, multiplier):
        # A single response is one likelihood multiplier on one membership event.
        # Other positions can change solely through their correlation with that event.
        w = self.p.copy()
        w[link, column] *= multiplier
        result = sum(s * m for s, (_, m) in zip(self.scale, components(w), strict=True))
        return result / result[0].sum()


def gated(marginals, start, *, before=None, distinct=True):
    """Maximize expected source hits subject to the original per-link switch margin."""
    k, n = marginals.shape
    gain = marginals - marginals[np.arange(k), start, None]
    allowed = gain > .25
    if before is not None:
        allowed &= before - before[np.arange(k), start, None] <= .25
    allowed[:, 0] = False
    allowed[np.arange(k), start] = True
    expected = marginals.copy()
    expected[:, 0] = 0.  # Unscored null labels earn no source hits.
    scores = np.where(allowed, expected, -np.inf)
    if not distinct:
        return scores.argmax(axis=1)
    assert len([v for v in start if v]) == len({v for v in start if v})
    slots = np.column_stack([scores[:, 1:], np.repeat(scores[:, :1], k, axis=1)])
    _, picked = linear_sum_assignment(slots, maximize=True)
    return np.where(picked < n - 1, picked + 1, 0)


def choose_predicate(model, start, indices, sensors, column):
    best = None
    for sensor in sensors:
        if sensor.test.link not in indices:
            continue
        i = indices.index(sensor.test.link)
        p = model.prior[i, column]
        phit = p * sensor.hit_source + (1 - p) * sensor.miss_source
        post = [model.condition(i, column, sensor.factor(hit)) for hit in (False, True)]
        score = 0.
        for mass, marginal in zip((1 - phit, phit), post, strict=True):
            proposed = gated(marginal, start, before=model.prior)
            metric = marginal.copy()
            metric[:, 0] = 0.
            ix = np.arange(len(indices))
            score += mass * (metric[ix, proposed] - metric[ix, start]).sum()
        if best is None or score > best[0]:
            best = score, sensor, post
    return best
