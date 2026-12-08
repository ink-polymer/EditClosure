"""Choose one historical field using public bank-phase response tables."""

import numpy as np

from . import edit_closure_sgd_booking_receipts as booking


MODES = ('before_closure', 'after_closure_exact', 'after_closure_ambiguous')


def choose(original, revised, grid, history, incumbent, claim, receipts, margin):
    """Apply the same read criterion before and after the supported slot write."""
    choices = dict.fromkeys(MODES, incumbent)
    if claim is None or all(np.array_equal(a, b) for a, b in zip(original, revised, strict=True)):
        return choices
    exact = {claim.slot: claim.value}
    ambiguous = {claim.slot: tuple(sorted({claim.value, *claim.prior}))}
    choices['before_closure'] = booking.decide(original, grid, history, incumbent, margin, exact, receipts)
    choices['after_closure_exact'] = booking.decide(revised, grid, history, incumbent, margin, exact, receipts)
    choices['after_closure_ambiguous'] = booking.decide(revised, grid, history, incumbent, margin, ambiguous, receipts)
    return choices
