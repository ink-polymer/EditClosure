"""Compose training-selected SGD updates on one concrete read branch at a time."""

from dataclasses import dataclass

import numpy as np

from . import edit_closure_sgd_booking_quantities as closure
from . import edit_closure_sgd_cabin_alternatives as cabin
from . import edit_closure_sgd_carrier_handoff as carrier
from . import edit_closure_sgd_party_scope as party
from . import edit_closure_sgd_passenger_readout as passenger
from . import edit_closure_sgd_stage_route as stage


@dataclass(frozen=True)
class Selection:
    cabin: str
    carrier: str
    party: str
    passenger: str
    route: str
    margin: float


@dataclass(frozen=True)
class Evidence:
    edits: tuple
    passenger: tuple
    terminal: dict
    receipts: dict

    def __bool__(self):
        return bool(self.edits or self.passenger[1] or self.terminal)


def evidence(dialogue, turn, history, selected):
    """Collect public typed facts before simulating any observed return."""
    edits = ()
    passengers = (None, {}, ())
    terminal, receipts = {}, {}
    if dialogue.service.startswith('Flights_'):
        edits = (cabin.proposals(dialogue, turn, history)[selected.cabin]
                 + carrier.proposals(dialogue, turn, history)[selected.carrier])
        slot, readings, _ = passenger.scope(dialogue, turn, history)
        passengers = (slot, {t: value for t, value in readings.items() if value is not None}, ())
    elif dialogue.service.startswith('Restaurants_'):
        edits = party.proposals(dialogue, turn, history)[selected.party]
    elif dialogue.service.rsplit('_', 1)[0] in stage.FAMILIES:
        constraints, readings = stage.evidence(dialogue, turn, history)
        terminal, receipts = constraints[selected.route], readings[selected.route]
    return Evidence(edits, passengers, terminal, receipts)


def compose(visible, turn, history, grid, original, anchors, protected, incumbent, selected, facts):
    """Build a closed response table at each legal address before selecting one."""
    if not facts:
        return incumbent, original
    updates = list(original)
    if facts.edits:
        if len({edit.slot for edit in facts.edits}) != len(facts.edits):
            raise ValueError('Two admitted rules attempted to edit the same slot')
        for edit in facts.edits:
            updates = [closure.apply(a, t, grid, paid, protected, (edit,))
                       for a, t, (paid, _) in zip(anchors, updates, history, strict=True)]
    patched = updates
    if facts.passenger[1]:
        patched = passenger.tables(visible, turn, history, grid, updates, anchors, protected,
                                   facts.passenger)[selected.passenger]
    declared = {edit.slot for edit in facts.edits}
    for q, (paid, stamp) in enumerate(history):
        base, written, final, anchor = (grid[tab[q]] for tab in (original, updates, patched, anchors))
        changed = base != written
        if changed[:, paid].any() or not set(np.flatnonzero(changed.any(axis=0))) <= declared:
            raise ValueError('A closed edit changed an unauthorized coordinate')
        readout = written != final
        if readout.any():
            if (paid != facts.passenger[0] or stamp not in facts.passenger[1]
                    or not readout[:, paid].any() or np.any(readout.sum(axis=1) != readout[:, paid])):
                raise ValueError('An admitted passenger read changed an unrelated coordinate')
            observations = np.arange(2, len(final)+2)
            if (np.any(final[readout[:, paid], paid] != observations[readout[:, paid]])
                    or np.any(final[readout[:, paid], paid] != facts.passenger[1][stamp])):
                raise ValueError('The paid branch used a value other than its corroborated single return')
        comparison = anchor.copy()
        comparison[:, paid] = final[:, paid]
        if (np.any((comparison != final).sum(axis=1) > 2)
                or any(np.any((base[:, i] != final[:, i]) & (final[:, i] != v)) for i, v in protected.items())):
            raise ValueError('The cumulative closed update exceeded the original budget')
    chosen = stage.dominance.choose(patched, grid, history, incumbent, facts.terminal, facts.receipts, selected.margin)
    return chosen, patched
