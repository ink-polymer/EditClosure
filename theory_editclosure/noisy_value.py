"""Exact reference implementation for overwrite-state observation value."""

from bisect import bisect_right
from fractions import Fraction


def state_model(prior, keep, writes):
    p, w = (tuple(map(Fraction, vec)) for vec in (prior, writes))
    k = Fraction(keep)
    if not p or len(p) != len(w):
        raise ValueError('Prior and writes must share a nonempty domain')
    if not 0 <= k <= 1 or min(*p, *w) < 0 or sum(p) != 1 or sum(w) + k != 1:
        raise ValueError('Invalid probability mass')
    return p, k, w


def distribution(values):
    result = tuple(map(Fraction, values))
    if not result or min(result) < 0 or sum(result) != 1:
        raise ValueError('Invalid probability distribution')
    return result


def model(prior, keep, writes, background):
    p, k, w = state_model(prior, keep, writes)
    q = distribution(background)
    if len(q) != len(p):
        raise ValueError('Replacement noise requires a shared input and output domain')
    return p, k, w, q


def upper_envelope(slopes, intercepts):
    """Increasing-slope lines and breakpoints for binary-search evaluation."""
    best = {}
    for slope, intercept in zip(slopes, intercepts, strict=True):
        best[slope] = max(best.get(slope, intercept), intercept)
    hull, thresholds = [], []
    for slope, intercept in sorted(best.items()):
        while hull:
            prev_slope, prev_intercept = hull[-1]
            start = (prev_intercept-intercept)/(slope-prev_slope)
            if not thresholds or start > thresholds[-1]:
                break
            hull.pop()
            thresholds.pop()
        if hull:
            thresholds.append(start)
        hull.append((slope, intercept))
    return hull, thresholds


def sparse_background_value(prior, keep, writes, background, mixture, residual):
    """Score a channel Q(y|i)=mixture[i]*background[y]+residual[i].get(y,0)."""
    p, k, w = state_model(prior, keep, writes)
    q = distribution(background)
    u = tuple(map(Fraction, mixture))
    if len(p) != len(u) or len(p) != len(residual) or any(not 0 <= a <= 1 for a in u):
        raise ValueError('Invalid background weights or residual row count')
    slopes = [k*x*a for x, a in zip(p, u, strict=True)]
    common = sum(x*a for x, a in zip(p, u, strict=True))
    masses = [b*common for b in q]
    for i, row in enumerate(residual):
        weight = Fraction(0)
        for y, value in row.items():
            term = Fraction(value)
            if type(y) is not int or not 0 <= y < len(q) or term < 0:
                raise ValueError('Invalid sparse residual')
            weight += term
            masses[y] += p[i]*term
        if weight+u[i] != 1:
            raise ValueError('Observation mass does not normalize')
    lines, switches = upper_envelope(slopes, w)
    best = [Fraction(0)]*len(q)
    for y, (mass, b) in enumerate(zip(masses, q, strict=True)):
        if mass:
            theta = b/mass
            slope, intercept = lines[bisect_right(switches, theta)]
            best[y] = mass*(intercept+slope*theta)
    for i, row in enumerate(residual):
        for y, term in row.items():
            current = masses[y]*w[i]+slopes[i]*q[y]+k*p[i]*Fraction(term)
            best[y] = max(best[y], current)
    return max(r+k*x for r, x in zip(w, p, strict=True)), sum(best)


def replacement_value(prior, keep, writes, background, noise):
    """Return baseline accuracy and Bayes accuracy after a replacement-channel read."""
    p, k, w, q = model(prior, keep, writes, background)
    eps = Fraction(noise)
    if not 0 <= eps <= 1:
        raise ValueError('Replacement probability outside [0, 1]')
    mu = [r+k*x for r, x in zip(w, p, strict=True)]
    baseline = max(mu)
    if k == 0 or eps == 1:
        return baseline, baseline
    top_write = max(w)
    if eps == 0:
        return baseline, sum(x*max(top_write, r+k) for x, r in zip(p, w, strict=True))
    return sparse_background_value(p, k, w, q, (eps,)*len(p), [{i: 1-eps} for i in range(len(p))])


def zero_value_noise(prior, keep, writes, background):
    """Smallest replacement probability for which reading cannot improve MAP."""
    p, k, w, q = model(prior, keep, writes, background)
    mu = [r+k*x for r, x in zip(w, p, strict=True)]
    j0 = max(range(len(p)), key=mu.__getitem__)
    threshold = Fraction(0)
    for y, (x, background_mass) in enumerate(zip(p, q, strict=True)):
        reference = w[j0]+k*(y == j0)
        for j, term in enumerate(w):
            a = x*(term+k*(y == j)-reference)
            b = background_mass*(mu[j0]-mu[j])
            if a > 0:
                threshold = max(threshold, a/(a+b))
    return threshold
