"""Jointly repair a venue and route source when the old name lacks public support."""

from . import edit_closure_alias_bindings as alias
from .edit_closure_entities import canonical


copy, public = alias.copy, alias.public
prior = copy.prior


def replan(row, world, prefix, evidence, proofs):
    turn = prefix[-1][0]
    request = prior.directed.witness.request(prior.route.taxi_prefix(prefix), turn)
    if request is None:
        return world
    _, endpoints = request
    visible = tuple(canonical(line) for _, _, line in prefix)
    original = prior.previous.post.bindings(row, world)
    proposed = []
    for role, name in enumerate(endpoints):
        if original[3 + role] != (name, name):
            continue
        candidates = []
        for address, flags in proofs[role].items():
            if address == row.field or address[1] >= turn or not flags & copy.OPEN_ALIAS:
                continue
            slot = address[0]
            owner, old = original[slot]
            if owner != address or sum(atom == address for atom, _ in original) != 1:
                continue
            if any(prior.history.positive_mention(line, old) for line in visible):
                continue
            _, _, offered = evidence[address]
            if sum(prior.alias.near_alias(v, name) for v in offered) == 1:
                candidates.append((role, address, name))
        if len(candidates) == 1:
            proposed.append(candidates[0])
    if not proposed or len({address for _, address, _ in proposed}) != len(proposed):
        return world
    updated = list(original)
    for role, address, name in proposed:
        updated[address[0]] = updated[3 + role] = address, name
    result = public.closed(row, updated)
    if result is None or public.output_function(updated, row)[3:] != public.output_function(original, row)[3:]:
        raise ValueError('Joint alias repair failed closure or changed an endpoint name')
    return result
