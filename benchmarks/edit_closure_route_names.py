"""Separate route binding evidence from the names displayed by each slot."""

from dataclasses import replace
from itertools import product

from . import edit_closure_route_resilience as route
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS, canonical
from .edit_closure_open_replan import materialize


public, prior = route.public, route.prior
ARMS = ('preserve_names', 'bind_display_alias', 'paid_anchor', 'paid_anchor_and_alias', 'grounded_venue')


def mentions(line, name):
    return name not in NULLS and prior.history.positive_mention(line, name)


def specific_route(row, original, paired, addresses, lines):
    """A short request cannot displace a more specific, grounded endpoint name."""
    before = prior.previous.post.bindings(row, original)
    after = prior.previous.post.bindings(row, paired)
    current = public.output_function(before, row)
    slots = []
    protected = []
    for role, (prior_link, proposed, names) in enumerate(zip(before[3:], after[3:], addresses, strict=True), 3):
        address, value = proposed
        old_address, _ = prior_link
        old = current[role]
        shortening = (bool(names) and address in names and prior_link != proposed and old is not None
                      and prior.directed.prefix_match(value, old))
        if not shortening:
            slots.append((proposed, prior_link) if proposed != prior_link else (prior_link,))
            continue
        available = tuple((h, old) for h in names if mentions(lines.get(h[1], ''), old))
        if available or (isinstance(old_address, tuple) and mentions(lines.get(old_address[1], ''), old)):
            slots.append((*available, prior_link))
            protected.append(role)
        else:
            slots.append((proposed, prior_link))
    if not protected:
        return paired
    best, rank = original, 0
    for endpoints in product(*slots):
        edits = sum(a != b for a, b in zip(before[3:], endpoints, strict=True))
        if edits <= rank:
            continue
        bindings = (*before[:3], *endpoints)
        closed = public.closed(row, bindings)
        if closed is not None:
            shadow = public.output_function(bindings, row)
            if any(shadow[i] != current[i] for i in (*range(3), *protected)):
                raise ValueError('Preserved endpoint names changed during closure')
            best, rank = closed, edits
    return best


def compatible_spelling(observed, name):
    """Recognize existing spelling variants or reorderings of the same words."""
    if observed is None or observed in NULLS or name in NULLS:
        return False
    a, b = observed.split(), name.split()
    return route.plausible_name(observed, name) or (len(a) >= 3 and sorted(a) == sorted(b))


def protect_read(observed, route_name, field_text):
    """A witnessed name or a compatible reading is grounds to keep the venue surface."""
    if observed is None or observed in NULLS:
        return False
    return (mentions(field_text, observed) or compatible_spelling(observed, route_name)
            or (min(len(observed.split()), len(route_name.split())) >= 2
                and (prior.directed.prefix_match(observed, route_name) or prior.directed.prefix_match(route_name, observed))))


def alias_read(case, before, slot, name):
    """Use the observed spelling as the one assignment for a pair of display names."""
    observed = case.response
    if not compatible_spelling(observed, name) or observed == name:
        return AliasedWorld(before, ())
    if (case.alternatives not in ((), (observed,)) or case.clean not in (None, observed)):
        raise ValueError('A read-dependent alias requires one concrete observation')
    state = materialize(before, case.field, observed)
    bindings = list(zip(before.plan, state, strict=True))
    venue = case.field[0]
    if state[venue] != observed or before.plan[venue] != case.field or state[slot] != name:
        return AliasedWorld(before, ())
    bindings[slot] = case.field, observed
    closed = public.closed(case, bindings)
    if closed is None:
        return AliasedWorld(before, ())
    rendered = AliasedWorld(closed, ((slot, observed, name),))
    if rendered.render(materialize(closed, case.field, observed)) != state:
        raise ValueError('A spelling alias changed the decoded state')
    return rendered


def residual(row, handled):
    alternatives = tuple(v for v in row.alternatives if v not in handled)
    clean = row.clean if row.clean not in handled else None
    weight = prior.paid.RATE * len(alternatives) / row.alphabet + (1. - prior.paid.RATE) * (clean is not None)
    return replace(row, alternatives=alternatives, clean=clean, weight=weight)


def naming_cases(row, control, request, addresses, prefix, lines):
    """Yield weighted one-read outcomes with plain and alias-preserving plans."""
    if request is None:
        plain = AliasedWorld(control, ())
        yield row, plain, plain
        return
    paired = route.replan(row, control, request, addresses, 'both_witnessed')
    paired = specific_route(row, control, paired, addresses, lines)
    source = route.infer_paid(row, paired, request, addresses, prefix)
    joint = route.infer_paid(row, paired, request, addresses, prefix, joint=True)
    if source == joint:
        plain = AliasedWorld(source, ())
        yield row, plain, plain
        return
    slot, = (i for i in (3, 4) if joint.plan[i] == row.field and source.plan[i] != row.field)
    name = request[1][slot - 3]
    field_text = lines.get(row.field[1], '')
    clean = row.clean
    alternatives = frozenset(row.alternatives)
    handled = set()
    for value in dict.fromkeys((*row.alternatives, clean)):
        if not protect_read(value, name, field_text):
            continue
        case = prior.paid.subcase(row, value, alternatives)
        plain = AliasedWorld(source, ())
        yield case, plain, alias_read(case, source, slot, name)
        handled.add(value)
    remaining = residual(row, handled)
    if remaining.weight:
        plain = AliasedWorld(joint, ())
        yield remaining, plain, plain


def anchored_peer(case, plan, role, names, addresses, lines):
    """Use a paid endpoint to adjudicate the other endpoint and its venue."""
    if plan.renderings or not addresses[1 - role] or case.response != names[role]:
        return plan
    world = plan.world
    current = materialize(world, case.field, case.response)
    endpoint, counterpart = 3 + role, 4 - role
    address, name = world.plan[counterpart], names[1 - role]
    if current[counterpart] == name or address not in addresses[1 - role]:
        return plan
    domain, stamp = address
    bindings = list(zip(world.plan, current, strict=True))
    if any(atom == case.field and value != case.response for atom, value in bindings):
        return plan
    bindings[endpoint] = case.field, case.response
    bindings[counterpart] = address, name
    if world.plan[domain] == address:
        bindings[domain] = address, name
    for i in (domain, counterpart):
        old = current[i]
        if bindings[i][1] != old and any(t >= stamp and mentions(f' {line} '.replace(f' {name} ', ' '), old)
                                          for t, line in lines.items()):
            return plan
    closed = public.closed(case, bindings)
    return AliasedWorld(closed, ()) if closed is not None else plan


def display_paid_endpoint(case, plan, role, names, addresses):
    """Render a compatible paid spelling as the explicit route name for its endpoint."""
    if plan.renderings or not addresses[1 - role] or not compatible_spelling(case.response, names[role]):
        return plan
    slot = 3 + role
    state = materialize(plan.world, case.field, case.response)
    if (plan.world.plan[slot] != case.field or state[slot] != case.response or state[slot] == names[role]
            or state[4 - role] != names[1 - role]):
        return plan
    return AliasedWorld(plan.world, ((slot, case.response, names[role]),))


def grounded_venue(case, plan, request, addresses, lines):
    """Correct an unsupported venue assignment when both field lines name its route endpoint."""
    if request is None or plan.renderings:
        return plan
    before = prior.previous.post.bindings(case, plan.world)
    values = public.output_function(before, case)
    bindings = list(before)
    for role, (name, witnesses) in enumerate(zip(request[1], addresses, strict=True), 3):
        address, _ = before[role]
        if address not in witnesses or values[role] != name:
            continue
        domain = address[0]
        venue, old = before[domain]
        if (venue not in witnesses or values[domain] == name or (venue, old) in before[3:]
                or any(t >= venue[1] and mentions(text, old) for t, text in lines.items())):
            continue
        bindings[domain] = venue, name
    if bindings == list(before):
        return plan
    closed = public.closed(case, bindings)
    return AliasedWorld(closed, ()) if closed is not None else plan


def cases(row, control, request, addresses, prefix):
    """Score one read with independently witnessed venue and route spellings."""
    lines = {t: canonical(text) for t, _, text in prefix}
    field_text = lines.get(row.field[1], '')
    roles = ()
    if request is not None and row.field[1] < request[0]:
        names = request[1]
        roles = tuple(i for i in range(2) if mentions(field_text, names[i])
                      and not prior.text.witness.contains(field_text, names[1 - i]))
    for case, plain, aliased in naming_cases(row, control, request, addresses, prefix, lines):
        if len(roles) != 1:
            yield case, plain, aliased, aliased, aliased, grounded_venue(case, aliased, request, addresses, lines)
            continue
        role = roles[0]
        handled = set()
        alternatives = frozenset(case.alternatives)
        for observed in dict.fromkeys((*case.alternatives, case.clean)):
            if not compatible_spelling(observed, names[role]):
                continue
            event = prior.paid.subcase(case, observed, alternatives)
            anchored = anchored_peer(event, aliased, role, names, addresses, lines)
            rendered = display_paid_endpoint(event, anchored, role, names, addresses)
            if (anchored, rendered) != (aliased, aliased):
                yield event, plain, aliased, anchored, rendered, grounded_venue(event, rendered, request, addresses, lines)
                handled.add(observed)
        remaining = residual(case, handled)
        if remaining.weight:
            yield remaining, plain, aliased, aliased, aliased, grounded_venue(remaining, aliased, request, addresses, lines)
