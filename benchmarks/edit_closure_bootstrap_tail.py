"""Compute paired bootstrap bounds and guard their signs."""

from collections import Counter
from fractions import Fraction

import numpy as np


def guard_zero(rows, differences, bands, family):
    """Widen a bound if a provable tail probability includes zero.

    Differences have axes frame, contrast and metric. A bootstrap replicate
    that draws only nonpositive dialogue totals cannot be positive. For COPY,
    exclude draws with no labeled endpoint when bounding this probability.
    """
    dialogue_ids = {}
    units = []
    copy_counts = []
    for row, difference in zip(rows, differences, strict=True):
        key = row['key'][0]
        if key not in dialogue_ids:
            dialogue_ids[key] = len(units)
            units.append(np.zeros_like(difference))
            copy_counts.append(0)
        index = dialogue_ids[key]
        units[index] += difference
        copy_counts[index] += row.get('endpoints', 0)
    totals = np.asarray(units)
    n = len(totals)
    no_denominator = np.zeros(differences.shape[2])
    if len(no_denominator) == 2:
        no_denominator[1] = (np.count_nonzero(np.asarray(copy_counts) == 0)/n)**n

    nonpositive = (totals <= 0.).mean(axis=0)**n - no_denominator
    nonnegative = (totals >= 0.).mean(axis=0)**n - no_denominator
    tail = .025/family
    guarded = bands.copy()
    lower, upper = nonpositive > tail, nonnegative > tail
    guarded[..., 1][lower] = np.minimum(guarded[..., 1][lower], 0.)
    guarded[..., 2][upper] = np.maximum(guarded[..., 2][upper], 0.)
    return guarded


def exact_interval(cluster, sample_width, family):
    """Exact percentile interval of the paired cluster bootstrap for equal cluster sizes."""
    choices = Counter(cluster)
    sampled = Counter({0: 1})
    for _ in cluster:
        next_counts = Counter()
        for total, n in sampled.items():
            for value, m in choices.items():
                next_counts[total+value] += n*m
        sampled = next_counts
    scale = 100./(len(cluster)*sample_width)
    total = len(cluster)**len(cluster)

    def quantile(q):
        cumulative = 0
        for value, count in sorted(sampled.items()):
            cumulative += count
            if cumulative*q.denominator >= q.numerator*total:
                return value*scale
        raise ValueError('Incomplete bootstrap distribution')

    tail = Fraction(1, 40*family)
    return [sum(cluster)*scale, quantile(tail), quantile(1-tail)]
