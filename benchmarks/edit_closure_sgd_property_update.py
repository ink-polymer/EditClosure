"""Apply current property constraints to a closed, single-read response menu."""

from dataclasses import replace

from . import edit_closure_sgd_booking_quantities as closure
from . import edit_closure_sgd_channel_dominance as route
from . import edit_closure_sgd_property_quantity as property_quantity


MODES = ('logged_write', 'revised_write', 'revised_route_only', 'revised_write_and_route')
FIELDS = frozenset(('number_of_beds', 'number_of_baths'))


def evidence(dialogue, turn, history, window):
    if not dialogue.service.startswith('Homes_'):
        return {}, {}, {}
    logged, receipts = property_quantity.evidence(dialogue, turn, history)[window]
    logged = {i: v for i, v in logged.items() if dialogue.slots[i] in FIELDS}
    receipts = {q: v for q, v in receipts.items() if dialogue.slots[q[0]] in FIELDS}
    if not receipts:
        return logged, {}, receipts
    turns = tuple(replace(line, user=property_quantity.normalize(line.user)) for line in dialogue.turns[:turn+1])
    visible = replace(dialogue, turns=turns)
    directed, active, *_ = property_quantity.quantity.revisions.trace(visible, turn)
    revised = {i: fact.value for i, fact in directed.items() if active.get(i) == fact and fact.turn == turn
               and fact.source == 'explicit_user'
               and any(slot == i and stamp <= fact.turn and value != fact.value for (slot, stamp), value in receipts.items())
               and i not in logged}
    return logged, revised, receipts


def results(domains, grid, history, original, tables, protected, incumbent, facts, turn, margin):
    logged, revised, receipts = facts
    scopes = (logged, logged | revised)
    responses = []
    for scope in scopes:
        edits = [closure.unread.Edit(i, value, tuple(range(len(domains[i]))), 'property_quantity', turn)
                 for i, value in scope.items()]
        response = [closure.apply(before, current, grid, slot, protected, edits)
                    for before, current, (slot, _) in zip(original, tables, history, strict=True)]
        responses.append(response)
    first, second = responses
    allowed = {i: v for i, v in scopes[-1].items() if protected.get(i, v) == v}
    old_route = route.choose(tables, grid, history, incumbent, allowed, receipts, margin)
    new_route = route.choose(second, grid, history, incumbent, allowed, receipts, margin)
    return dict(zip(MODES, ((first, incumbent), (second, incumbent), (tables, old_route), (second, new_route)), strict=True))
