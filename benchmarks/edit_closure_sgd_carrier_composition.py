"""Compose a witnessed carrier write with an existing independent slot edit."""

import numpy as np

from . import edit_closure_sgd_carrier_intent as carrier
from . import edit_closure_sgd_unread_commitment as unread
from . import edit_closure_sgd_unread_requests as requests


def proposals(dialogue, turn, history):
    if not dialogue.service.startswith('Flights_') or 'airlines' not in dialogue.slots:
        return []
    slot = dialogue.slots.index('airlines')
    if any(i == slot for i, _ in history):
        return []
    accepted = [*requests.carrier(dialogue, turn), *carrier.proposals(dialogue, turn, history)['agreement']]
    return accepted if len({edit.value for edit in accepted}) == 1 else []


def compose(before, frozen, grid, paid, protected, edits):
    if not edits:
        return frozen
    proposed = unread.apply(frozen, grid, paid, protected, edits)
    existing = grid[before] != grid[frozen]
    additional = grid[frozen] != grid[proposed]
    # A second edit must preserve the first one, including within a noise branch.
    disjoint = ~(existing & additional).any(axis=1)
    allowed = (existing.sum(axis=1) == 1) & (additional.sum(axis=1) == 1) & disjoint & ~additional[:, paid]
    return np.where(allowed, proposed, frozen)
