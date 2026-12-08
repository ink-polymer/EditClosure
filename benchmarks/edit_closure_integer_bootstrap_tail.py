"""Certify bootstrap tails using exact integer counts and conservative bounds."""

from collections import Counter
from functools import lru_cache
from math import comb, gcd, isqrt

import numpy as np


UPPER_SCALES = (4, 20, 100, 500)


@lru_cache(maxsize=256)
def nonpositive_integer_draws(totals):
    """Count integer bootstrap sums at most zero with a truncated polynomial."""
    n = len(totals)
    if not n:
        raise ValueError('At least one dialogue total is required')
    origin = min(totals)
    if origin >= 0:
        return totals.count(0)**n
    if max(totals) <= 0:
        return n**n
    upper_degree = -origin*n
    # Every coefficient in the full power is bounded by n**n. Store
    # each coefficient in a byte-aligned block large enough to stop carries.
    block = (n*(n-1).bit_length()+8)//8
    footprint = (upper_degree+1)*block
    if footprint > 250_000:
        # For a sparse polynomial the packed power may be large even when its
        # coefficients can be streamed cheaply. If B=A**n, A B'=n A' B.
        hist = Counter(value-origin for value in totals)
        constant = hist.pop(0)
        terms = [(d, a) for d, a in sorted(hist.items()) if d <= upper_degree]
        if not terms:
            return constant**n
        width = terms[-1][0]+1
        if width*block > 1_000_000 or upper_degree*len(terms)*block > 30_000_000:
            return None
        window = [0]*width
        total = window[0] = constant**n
        for j in range(1, upper_degree+1):
            numerator = sum(((n+1)*d-j)*a*window[(j-d)%width] for d,a in terms if d<=j)
            coeff, remainder = divmod(numerator, j*constant)
            if remainder or coeff < 0:
                raise ArithmeticError("Invalid integer bootstrap coefficient")
            window[j%width] = coeff
            total += coeff
        return total
    polynomial = sum(count << (8*block*(value-origin)) for value, count in Counter(totals).items()
                     if value-origin <= upper_degree)
    mask = (1 << (8*footprint))-1
    product, remaining = 1, n
    while remaining:
        if remaining & 1:
            product = (product*polynomial) & mask
        remaining >>= 1
        if remaining:
            polynomial = (polynomial*polynomial) & mask
    encoded = memoryview(product.to_bytes(footprint, 'little'))
    return sum(int.from_bytes(encoded[i:i+block], 'little') for i in range(0, footprint, block))


def reduced_lattice(numerators):
    divisor = gcd(*numerators)
    return tuple(sorted(n//divisor for n in numerators)) if divisor else (0,)*len(numerators)


def integer_lattice(totals):
    """Rescale finite dialogue totals to integers without rounding or changing signs."""
    ratios = [float(value).as_integer_ratio() for value in totals]
    denominator = max(d for _, d in ratios)
    return reduced_lattice([n*(denominator//d) for n, d in ratios])


def upper_lattice(ratios, scale):
    """Round each scaled dialogue total upward before reducing its lattice."""
    return reduced_lattice([-(-n*scale//d) for n, d in ratios])


def sparse_nonpositive_lower_bound(totals, stop_after):
    """Count a subset of nonpositive draws by their number of nonzero clusters."""
    n = len(totals)
    counts = Counter(totals)
    zero = counts.pop(0, 0)
    active = n - zero
    favorable = zero**n
    if not counts or not zero or favorable >= stop_after:
        return favorable
    low, high = min(counts), max(counts)
    # Disjoint strata k contribute a rigorous lower bound even if the search
    # stops early. This handles sparse counts that defeat the full lattice DP.
    polynomial = np.array([1], dtype=object)
    max_k = min(n, active + 8*(isqrt(active)+1))
    work = 0
    for k in range(1, max_k+1):
        work += len(polynomial)*len(counts)
        width = len(polynomial)+high-low
        if work > 3_000_000 or width > 20_000:
            break
        nxt = np.zeros(width, dtype=object)
        for value, multiplicity in counts.items():
            offset = value-low
            nxt[offset:offset+len(polynomial)] += polynomial*multiplicity
        polynomial = nxt
        stop = min(width, max(0, 1-k*low))
        favorable += int(sum(polynomial[:stop])) * comb(n,k) * zero**(n-k)
        if favorable >= stop_after:
            break
    return favorable


def guard_integer_tail(units, copy_labels, bands, family):
    """Reject a signed Monte Carlo endpoint contradicted by the exact tail."""
    n = len(units)
    draws = n**n
    for contrast, metric in np.argwhere((bands[..., 1] > 0.) | (bands[..., 2] < 0.)):
        lower = bands[contrast, metric, 1] > 0.
        signed = units[:, contrast, metric] if lower else -units[:, contrast, metric]
        if not ((signed < 0.).any() and (signed > 0.).any() and np.isfinite(signed).all()):
            continue
        # Unlabeled-only replicas produce a zero sum and have no COPY metric.
        excluded = int(np.count_nonzero(copy_labels == 0))**n if metric == 1 else 0
        valid_draws = draws - excluded
        multiplier = 40*family
        events = nonpositive_integer_draws(integer_lattice(signed))
        if events is None:
            # A nonpositive sum after upward rounding is also nonpositive
            # before rounding. Counts thus remain lower bounds on the tail.
            ratios = [float(value).as_integer_ratio() for value in signed]
            events = excluded
            for scale in UPPER_SCALES:
                bound = nonpositive_integer_draws(upper_lattice(ratios, scale))
                if bound is not None and (bound-excluded)*multiplier > valid_draws:
                    events = bound
                    break
            if (events-excluded)*multiplier <= valid_draws:
                threshold = excluded + valid_draws//multiplier + 1
                for scale in (4, 8, 16, 32):
                    lattice = upper_lattice(ratios, scale)
                    # The full DP already covers exact feasible lattices.
                    bound = nonpositive_integer_draws(lattice)
                    if bound is None:
                        bound = sparse_nonpositive_lower_bound(lattice, threshold)
                    if bound >= threshold:
                        events = bound
                        break
        if (events-excluded)*multiplier > valid_draws:
            bands[contrast, metric, 1 if lower else 2] = 0.
    return bands
