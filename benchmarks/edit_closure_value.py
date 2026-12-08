"""Exact belief and observation value for independent finite overwrite updates."""
import numpy as np


def advance(prior, keep, writes):
    """Writes contain unconditional action mass and sum to 1 - keep."""
    return keep * prior + writes


def compose(earlier_keep, earlier_writes, later_keep, later_writes):
    """Compose the two updates in chronological order."""
    return earlier_keep * later_keep, advance(earlier_writes, later_keep, later_writes)


def observation_value(prior, keep, writes):
    """Expected gain in next-query MAP accuracy, relative to no observation."""
    before = float(advance(prior, keep, writes).max())
    if keep == 0:
        return 0.
    after = float(prior @ np.maximum(float(writes.max()), writes + keep))
    return max(0., (after - before) / before)


def posterior_after_read(size, value, keep, writes):
    """A truthful read of the previous slot value followed by the current edit."""
    if not 0 <= value < size or writes.shape != (size,):
        raise ValueError('Read or write outside slot domain')
    after = writes.copy()
    after[value] += keep
    return after


def observation_value_enumerated(prior, keep, writes):
    before = float(advance(prior, keep, writes).max())
    total = sum(weight * float(posterior_after_read(len(prior), value, keep, writes).max())
                for value, weight in enumerate(prior))
    return max(0., (total - before) / before)
