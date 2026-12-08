"""Finite-alphabet bounds for switching a frozen one-read response table."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Bounds:
    states: np.ndarray
    clean: np.ndarray
    counts: np.ndarray
    sizes: np.ndarray
    reference: int

    def lower(self, scope, *, clean_only=False):
        """Return masks for weak dominance over the reference, state by state."""
        difference = self.clean[:, scope]
        if not clean_only:
            # Common positive denominator 4 L_q L_b at a 25% uniform replacement rate.
            reference_size = self.sizes[self.reference]
            scale = self.sizes[:, None] * reference_size
            counts = self.counts[:, scope]
            difference = 3 * scale * difference + counts * reference_size - counts[self.reference] * self.sizes[:, None]
        result = (difference >= 0).all(axis=1)
        result[self.reference] = True
        return result

    def expected_noise_gain(self, probability):
        frequency = self.counts/self.sizes[:, None]
        return (frequency-frequency[self.reference])@probability/4


def bounds(tables, supports, reference):
    """Compare the worst new clean receipt with the best old clean receipt for each state."""
    if not 0 <= reference < len(tables) or len(tables) != len(supports):
        raise ValueError('Each candidate must specify a legal table and receipt support')
    states = np.unique(np.concatenate(tables))
    sizes, minimum, maximum, counts = [], [], [], []
    for table, support in zip(tables, supports, strict=True):
        if len(table)==0 or len(table)!=len(support) or support.dtype!=bool:
            raise ValueError('A receipt support must match the nonempty response alphabet')
        mask = support if support.any() else np.ones_like(support)
        hits = table[:, None]==states
        clean = hits[mask]
        sizes.append(len(table))
        minimum.append(clean.all(axis=0))
        maximum.append(clean.any(axis=0))
        counts.append(hits.sum(axis=0))
    worst = np.asarray(minimum, dtype=int)-np.asarray(maximum[reference], dtype=int)
    worst[reference] = 0
    return Bounds(states, worst, np.stack(counts), np.asarray(sizes), reference)


def select(advantages, eligible, reference, margin):
    scores = np.where(eligible, advantages, -np.inf)
    q = int(scores.argmax())
    return q if scores[q]>margin else reference
