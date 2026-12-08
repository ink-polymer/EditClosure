"""Restore both COPY endpoints from a witnessed route after a single read."""

from . import edit_closure_postread_source as witness
from . import edit_closure_route_fragment as route
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS
from .edit_closure_open_replan import materialize, opening
from .edit_closure_transport_intent import STATION_QUERY, VEHICLE_INFO


def evidence(prefix, fields, lines, extractor):
    request = route.detect(prefix, fields, lines, extractor)
    if request is None or request.inferred:
        return None
    user = next(text for t, user, text in prefix if t == request.stamp and user)
    if STATION_QUERY.search(user) and not VEHICLE_INFO.search(user):
        return None
    if any(len({q[0] for q in e.addresses}) != 1 for e in (request.origin, request.destination)):
        return None
    return request


def observe(plan, event):
    return plan.render(materialize(plan.world, event.field, event.response))


def admissible(plan, event, venues, evidence):
    values = observe(plan, event)
    return (values[:3] == venues and opening(plan.world) in (None, event.field) and
            all(plan.world.plan[i] in proof.addresses and witness.same_name(values[i], proof.surface)
                for i, proof in enumerate(evidence, 3)))


def bind_public_paid(event, plan, role, name, offered, line):
    """Keep a closed name when the addressed turn explicitly supplies it and the read disagrees."""
    if offered != name or not witness.route.names.mentions(line, name):
        return None
    if witness.route.names.mentions(line, event.response):
        return None
    raw = list(materialize(plan.world, event.field, event.response))
    shown = list(plan.render(raw))
    occupied = [i for i, atom in enumerate(plan.world.plan) if atom == event.field and i != role]
    if any(not witness.same_name(raw[i], name) for i in occupied):
        return None
    output = shown[role] if witness.same_name(shown[role], name) else name
    raw[role] = raw[occupied[0]] if occupied else name
    shown[role] = output
    plan_atoms = tuple(event.field if i == role else a for i, a in enumerate(plan.world.plan))
    world = witness.route.public.closed(event, tuple(zip(plan_atoms, raw, strict=True)))
    if world is None or opening(world) == event.field:
        return None
    aliases = tuple((i, a, b) for i, (a, b) in enumerate(zip(raw, shown, strict=True)) if a != b)
    return AliasedWorld(world, aliases)


def candidates(event, plan, role, proof, lines, same_values, offers):
    before = observe(plan, event)
    current, name = before[role], proof.surface
    unchanged = witness.same_name(current, name)
    if unchanged and plan.world.plan[role] in proof.addresses:
        return (plan,)
    if same_values and not unchanged:
        return ()
    if not unchanged and current not in NULLS and not any(witness.same_name(current, v)
                                                         for v in (*before[:3], before[7-role], event.response)):
        return ()
    changes = []
    for q in sorted(proof.addresses, key=lambda q: q[1], reverse=True):
        if q == event.field and not witness.same_name(event.response, name):
            revised = bind_public_paid(event, plan, role, name, offers.get(q), lines[q[1]]) if offers else None
        elif unchanged:
            revised = witness.rebind(event, plan, role, q)
        else:
            revised = witness.route_binding(event, plan, role, q, name, lines)
        if revised is None or opening(revised.world) not in (None, event.field):
            continue
        shown = observe(revised, event)
        if shown[:3] == before[:3] and (not same_values or shown == before):
            changes.append(revised)
    return changes


def apply(event, original, request, lines, *, same_values, offers=None):
    if request is None:
        return original
    pair = (request.origin, request.destination)
    before = observe(original, event)
    if admissible(original, event, before[:3], pair):
        return original
    for a, b in ((3, 4), (4, 3)):
        for first in candidates(event, original, a, pair[a-3], lines, same_values, offers):
            for second in candidates(event, first, b, pair[b-3], lines, same_values, offers):
                if admissible(second, event, before[:3], pair):
                    return second
    return original
