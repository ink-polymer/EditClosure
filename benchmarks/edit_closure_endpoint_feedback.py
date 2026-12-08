"""Recover a shared venue from an independently witnessed route endpoint."""

from . import edit_closure_shared_read_repair as shared
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_open_replan import materialize, opening


def witness(paid, request, fields, lines, options):
    """Return one role and name with positive text at the route and the paid address."""
    if request is None or paid[1] >= request[0]:
        return None
    stamp, endpoints = request
    exact = shared.route.route.names.mentions
    paid_line = lines[paid[1]]
    proofs = []
    for i, name in enumerate(endpoints):
        if not (exact(paid_line, name) and exact(lines[stamp], name) and not exact(paid_line, endpoints[1-i])):
            continue
        types = {q[0] for q in fields if q[1] < stamp and exact(lines[q[1]], name)}
        if types != {paid[0]} or any(not shared.compatible(name, n) for n in options):
            continue
        if shared.route.route.guard.name_witness(lines, name):
            proofs.append((i+3, name))
    return proofs[0] if len(proofs) == 1 else None


def apply(event, plan, proof, lines, *, independent_only=True, bind=False):
    """Use a surviving endpoint to correct a venue, optionally closing its literal COPY."""
    if proof is None or plan.world.plan[event.field[0]] != event.field:
        return plan
    role, name = proof
    atom = plan.world.plan[role]
    before = plan.render(materialize(plan.world, event.field, event.response))
    if before[role] != name or atom == event.field or (independent_only and atom != name):
        return plan

    repaired = shared.apply(event, plan, name, lines, include_open=True)
    if not bind or atom != name:
        return repaired
    raw = materialize(repaired.world, event.field, event.response)
    if raw[event.field[0]] != name or raw[role] != name:
        return repaired
    if event.response != name and shared.route.route.names.mentions(lines[event.field[1]], event.response):
        return repaired
    bindings = list(zip(repaired.world.plan, raw, strict=True))
    bindings[role] = event.field, name
    linked = shared.route.route.public.closed(event, bindings)
    if linked is None:
        return repaired
    result = AliasedWorld(linked, repaired.renderings)
    assert opening(linked) in (None, event.field)
    assert result.render(materialize(linked, event.field, event.response)) == repaired.render(raw)
    return result
