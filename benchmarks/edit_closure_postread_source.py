"""Rebind COPY sources after one observation while preserving displayed slot values."""

from .edit_closure_act_alias_guard import alias, route
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS
from .edit_closure_open_replan import materialize, opening
from .edit_closure_venue_alias_catalog import licensed, related


def witnesses(prefix, fields, lines, extractor):
    by_time = {t: {r[0] for r in extractor.mentions(text) if route.names.mentions(lines[t], r[0])}
               for t, _, text in prefix}
    return {q: by_time[q[1]] for q in fields}


def evidence(role, value, route_name, peer, addresses, lines, lookup, catalog, vocab):
    """Use slot-specific aliases and positive local witness evidence."""
    trusted = {i for i, names in enumerate(vocab) if value in names or route_name in names}
    supported = []
    target = {v for v in (value, route_name) if v and v not in NULLS}
    for q in addresses:
        domain, stamp = q
        line = lines[stamp]
        if peer not in NULLS and route.witness.witness.contains(line, peer):
            continue
        strength = 2 if any(route.names.mentions(line, name) for name in target) else 0
        if not strength and any((licensed(catalog, role, surface) in target or licensed(catalog, domain, surface) in target)
                                for surface in lookup[q]):
            strength = 1
        if strength:
            supported.append((q, strength, trusted == {domain}))
    return supported


def rebind(event, plan, role, address):
    """Use only the current response, an already assigned value or a public name."""
    raw = materialize(plan.world, event.field, event.response)
    visible = plan.render(raw)
    atoms = list(plan.world.plan)
    if atoms[role] == address:
        return plan
    values = {atom: value for atom, value in zip(atoms, raw, strict=True) if isinstance(atom, tuple)}
    value = values.get(address, event.response if address == event.field else visible[role])
    if address == event.field and value != event.response:
        return None
    if value != visible[role] and not related(value, visible[role]):
        return None
    atoms[role] = address
    raw = tuple(value if i == role else name for i, name in enumerate(raw))
    world = route.public.closed(event, tuple(zip(atoms, raw, strict=True)))
    if world is None:
        return None
    edits = tuple((i, a, b) for i, (a, b) in enumerate(zip(raw, visible, strict=True)) if a != b)
    revised = AliasedWorld(world, edits)
    if revised.render(materialize(world, event.field, event.response)) != visible:
        raise ValueError('COPY rebind altered the five displayed values')
    return revised


def candidates(event, plan, role, request, fields, lines, lookup, catalog, vocab):
    original = plan.world.plan[role]
    raw = materialize(plan.world, event.field, event.response)
    visible = plan.render(raw)
    value, peer = visible[role], visible[7 - role]
    if value in NULLS:
        return []
    named_route = request is not None and (value == request[1][role - 3] or related(value, request[1][role - 3]))
    route_name = request[1][role - 3] if named_route else None
    addresses = tuple(q for q in fields if not named_route or q[1] <= request[0])
    proofs = evidence(role, value, route_name, peer, addresses, lines, lookup, catalog, vocab)
    classes = {q[0] for q, _, _ in proofs}
    anchored = {q[0] for q, _, typed in proofs if typed}
    old_read_dependency = original == event.field and opening(plan.world) == event.field
    choices = []
    for address, strength, typed in proofs:
        if isinstance(original, tuple) and address[0] == original[0]:
            continue
        revised = rebind(event, plan, role, address)
        if revised is None:
            continue
        agree = visible[address[0]] == value or related(visible[address[0]], value)
        replacement = (isinstance(original, tuple) and original[0] != address[0])
        trustworthy = named_route and typed and agree and not any(q[0] == original[0] for q, _, _ in proofs) if replacement else True
        if address == event.field and raw[role] != event.response and value != event.response:
            continue
        # Open branches are evaluated after conditioning on their sole response.
        postread = len(classes) == 1 or (len(anchored) == 1 and typed)
        static = postread and not old_read_dependency and address != event.field and strength == 2
        choices.append((revised, (int(typed), int(agree), strength, address[1]), (static and not replacement,
                        postread and not replacement, postread and trustworthy)))
    return choices


def apply(event, plan, request, fields, lines, lookup, catalog, vocab):
    """Select three policies and expose the grounded candidate panel for diagnostics."""
    current = [plan, plan, plan]
    supported = []
    for i in (3, 4):
        pool = candidates(event, plan, i, request, fields, lines, lookup, catalog, vocab)
        supported.append({route.public.source_signature(item.world)[i - 3] for item, _, _ in pool}
                         | {route.public.source_signature(plan.world)[i - 3]})
        for mode, old in enumerate(current):
            available = pool if old == plan else candidates(event, old, i, request, fields, lines, lookup, catalog, vocab)
            eligible = [(key, revised) for revised, key, flags in available if flags[mode]]
            if eligible:
                current[mode] = max(eligible, key=lambda option: option[0])[1]
    return current, supported


def same_name(a, b):
    return a not in NULLS and b not in NULLS and (a == b or alias(a, b) or alias(b, a) or related(a, b))


def route_binding(event, plan, role, address, name, lines):
    raw = list(materialize(plan.world, event.field, event.response))
    shown = list(plan.render(raw))
    atoms = list(plan.world.plan)
    occupied = [i for i, atom in enumerate(atoms) if atom == address and i != role]
    if address == event.field and not same_name(event.response, name) and route.guard.name_witness(lines, event.response):
        return None
    occupied_value = raw[occupied[0]] if occupied else None
    if occupied and not same_name(occupied_value, name):
        if any(i != address[0] for i in occupied) or route.guard.name_witness(lines, occupied_value):
            return None
        for i in occupied:
            raw[i] = shown[i] = name
    resolved = occupied_value if occupied and same_name(occupied_value, name) else name
    if address == event.field and same_name(event.response, name) and not occupied:
        resolved = event.response
    atoms[role], raw[role] = address, resolved
    if not same_name(shown[role], name):
        shown[role] = name
    world = route.public.closed(event, tuple(zip(atoms, raw, strict=True)))
    if world is None:
        return None
    edits = tuple((i, a, b) for i, (a, b) in enumerate(zip(raw, shown, strict=True)) if a != b)
    result = AliasedWorld(world, edits)
    if result.render(materialize(world, event.field, event.response)) != tuple(shown):
        raise ValueError('An address change violated the planned shared-value update')
    return result


def restore(event, plan, request, fields, lines, lookup, catalog, vocab, *, typed_peer=False):
    """Restore one endpoint using a causal route and corroboration of its peer."""
    if request is None:
        return plan
    stop, names = request
    if names[0] == names[1]:
        return plan
    history = tuple(q for q in fields if q[1] <= stop)
    for role, name in enumerate(names, 3):
        raw = materialize(plan.world, event.field, event.response)
        state = plan.render(raw)
        other_role = 7 - role
        other = names[other_role - 3]
        old = state[role]
        original = plan.world.plan[role]
        if (not same_name(state[other_role], other)
                or (same_name(old, name) and isinstance(original, tuple))
                or any(t > stop and route.names.mentions(line, old) for t, line in lines.items()
                       if not route.names.mentions(line, name))):
            continue
        pool = evidence(role, name, name, other, history, lines, lookup, catalog, vocab)
        if typed_peer:
            permitted = {q for q, _, _ in pool}
            pool.extend((q, 2, True) for q in history if q not in permitted and route.names.mentions(lines[q[1]], name)
                        and name in vocab[q[0]] and not any(name in v for i, v in enumerate(vocab) if i != q[0]))
        types = {q[0] for q, _, _ in pool}
        if len(types) != 1:
            continue
        chosen_type, = types
        if (isinstance(original, tuple) and original[0] != chosen_type
                and not same_name(old, state[other_role])
                and route.guard.name_witness(lines, old)):
            continue
        for address, _, _ in sorted(pool, key=lambda x: (x[1], x[0][1]), reverse=True):
            recovered = route_binding(event, plan, role, address, name, lines)
            if recovered is not None:
                plan = recovered
                break
    return plan
