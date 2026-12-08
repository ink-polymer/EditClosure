"""Transfer the named endpoint witness to native English COPY plans."""

from . import edit_closure_postread_source as prior
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS
from .edit_closure_open_replan import materialize
from .edit_closure_spokenwoz_directional import role_facts
from .results.edit_closure_spokenwoz_directional_20261125.named import names_only


def commitment(prefix, places):
    return names_only(role_facts(prefix, places), places)


def exact_addresses(name, stamp, q_list, lines, vocab):
    domain = {i for i, names in enumerate(vocab) if name in names}
    legal = tuple(q for q in q_list if q[1] <= stamp and (not domain or q[0] in domain)
                  and prior.route.names.mentions(lines[q[1]], name))
    if len({q[0] for q in legal}) != 1:
        return ()
    return tuple(sorted(legal, key=lambda q: -q[1]))


def literal(event, plan, role, name):
    raw = materialize(plan.world, event.field, event.response)
    bindings = list(zip(plan.world.plan, raw, strict=True))
    bindings[role] = name, name
    closed = prior.route.public.closed(event, bindings)
    return AliasedWorld(closed, plan.renderings) if closed is not None else None


def apply(event, original, evidence, fields, lines, vocab, *, fill=False):
    """Bind or fill one named endpoint while preserving existing source classes."""
    users, systems = evidence
    plan = original
    before = plan.render(materialize(plan.world, event.field, event.response))
    if not any(x not in NULLS for x in before):
        return original
    for offset, fact in enumerate(systems):
        if fact is None:
            continue
        role, peer = offset+3, 4-offset
        name = fact.token
        user = users[offset]
        state = plan.render(materialize(plan.world, event.field, event.response))
        if isinstance(plan.world.plan[role], tuple) or prior.same_name(state[peer], name):
            continue
        if user and user.domain is None and not prior.same_name(user.token, name):
            continue
        old = state[role]
        match = prior.same_name(old, name)
        if not (match or fill and old in NULLS):
            continue
        if not match and user is None and state[peer] in NULLS:
            # A concrete system proposal with no corroboration is insufficient to open a route.
            continue
        q_list = exact_addresses(name, fact.stamp, fields, lines, vocab)
        proposed = []
        for q in q_list:
            if q == event.field and not prior.same_name(event.response, name):
                continue
            picked = (prior.rebind(event, plan, role, q) if match
                      else prior.route_binding(event, plan, role, q, name, lines))
            if picked is not None:
                proposed.append(picked)
        if not match:
            written = literal(event, plan, role, name)
            if written is not None:
                proposed.append(written)
        for candidate in proposed:
            values = candidate.render(materialize(candidate.world, event.field, event.response))
            if ((match and values[role] != old) or (not match and values[role] != name)
                    or any(a != b for i, (a, b) in enumerate(zip(values, state, strict=True)) if i != role)):
                continue
            plan = candidate
            break
    first = prior.route.public.source_signature(original.world)
    after = prior.route.public.source_signature(plan.world)
    if any(a >= 0 and a != b for a, b in zip(first, after, strict=True)):
        raise ValueError('The directional extension would change an established source')
    return plan
