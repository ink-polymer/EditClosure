"""Recover an endpoint source from an already-bound venue with the same name."""

from . import edit_closure_postread_source as prior
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS
from .edit_closure_open_replan import materialize, opening


def agrees(a, b, aliases):
    return a not in NULLS and b not in NULLS and (
        a.replace(' ', '') == b.replace(' ', '') or aliases and prior.related(a, b))


def apply(event, original, request, fields, lines, *, aliases=False):
    if request is None:
        return original
    stamp, named = request
    plan = original
    shown = plan.render(materialize(plan.world, event.field, event.response))
    for role, expected in enumerate(named, 3):
        raw = materialize(plan.world, event.field, event.response)
        if isinstance(plan.world.plan[role], tuple) or not agrees(shown[role], expected, aliases):
            continue
        peer = 7-role
        if agrees(shown[role], shown[peer], aliases):
            continue
        venues = [i for i, value in enumerate(shown[:3]) if agrees(shown[role], value, aliases)]
        if len(venues) != 1:
            continue
        slot, = venues
        bound_value = raw[slot]
        possible = [q for q in fields if q[0] == slot and q[1] <= stamp and
                    prior.route.names.mentions(lines[q[1]], bound_value) and
                    (q != event.field or event.response == bound_value)]
        if not possible:
            continue
        live = plan.world.plan[slot]
        address = live if live in possible else max(possible, key=lambda q: q[1])
        data = list(zip(plan.world.plan, raw, strict=True))
        data[role] = address, bound_value
        rebound = prior.route.public.closed(event, data)
        if rebound is None or opening(rebound) not in (None, event.field):
            continue
        actual = materialize(rebound, event.field, event.response)
        display = tuple((i, a, b) for i, (a, b) in enumerate(zip(actual, shown, strict=True)) if a != b)
        candidate = AliasedWorld(rebound, display)
        if candidate.render(actual) == shown:
            plan = candidate
    before, after = (prior.route.public.source_signature(p.world) for p in (original, plan))
    if any(a >= 0 and a != b for a, b in zip(before, after, strict=True)):
        raise ValueError('An already assigned COPY class changed')
    return plan
