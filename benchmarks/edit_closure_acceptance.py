"""Score candidate repairs by separate benefit and harm relative to the same read."""

import numpy as np

from .benchmark_edit_closure_copy_rank import RATE


def paired_bounds(outcome):
    """Bound paired repair and corruption over a potentially grouped replacement alphabet."""
    clean_weight = 1.-RATE if outcome.clean is not None else 0.
    clean = outcome.exact >= 1.-RATE-1e-12 if clean_weight else np.zeros(len(outcome.exact), dtype=bool)
    weight = outcome.weight-clean_weight
    noisy = np.clip(outcome.exact-clean_weight*clean, 0., weight)
    wins = clean_weight*(~clean[0] & clean[1:]) + np.maximum(noisy[1:]-noisy[0], 0.)
    harm = clean_weight*(clean[0] & ~clean[1:]) + np.minimum(noisy[0], weight-noisy[1:])
    return wins, harm, clean


def evidence(rows):
    """Extract slot-wise support from the frozen open candidate feature layout."""
    if rows.ndim != 2 or rows.shape[1] != 72:
        raise ValueError('Unexpected open-candidate feature schema')
    changed = rows[:, 5:10] > 0
    slots = rows[:, 22:].reshape(-1, 5, 10)
    paid = (slots[:, :, 2] > 0) & (slots[:, :, 3] > 0)
    witnessed = (slots[:, :, 8] > 0) | (slots[:, :, 9] > 0)
    public_span = slots[:, :, 6]
    previous_span = slots[:, :, 7]
    supported = paid | (witnessed & (public_span >= .45))
    strong_old = (slots[:, :, 5] >= .6) | (previous_span >= .72)
    return changed, paid, witnessed, public_span, previous_span, supported, strong_old


def model_inputs(rows):
    change, paid, witness, span, previous, support, old = evidence(rows)
    return np.column_stack((rows, (change & paid).sum(axis=1), (change & witness).sum(axis=1),
                            (change & support).sum(axis=1), (change & old).sum(axis=1),
                            ((span-previous)*change).sum(axis=1)))


def eligible(rows, mode):
    change, paid, witness, span, _, support, old = evidence(rows)
    if mode == 'any':
        return np.ones(len(rows), dtype=bool)
    if mode == 'witness':
        return np.all(~change | support, axis=1)
    if mode == 'protect':
        return np.all(~change | ~old | (paid & witness) | (witness & (span >= .85)), axis=1)
    if mode == 'paid':
        return np.all(~change | paid, axis=1)
    raise ValueError(f'Unknown evidence rule {mode}')


def choose(rows, estimates, settings):
    if len(rows) == 0 or settings[0] == 'retain':
        return 0
    family, gate, penalty, margin = settings
    boost, gain, harm = estimates.T
    conservative = gain-penalty*harm
    if family == 'margin':
        merit = boost
    elif family == 'paired':
        merit = conservative
    else:
        merit = np.minimum(boost, conservative)
    values = np.where(eligible(rows, gate), merit, -np.inf)
    best = int(values.argmax())
    return best+1 if values[best] > margin else 0
