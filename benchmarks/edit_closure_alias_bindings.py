"""Keep one historical assignment and render its witnessed alias at an endpoint."""

from dataclasses import dataclass

from . import edit_closure_copy_provenance as copy
from .edit_closure_open_replan import materialize


public = copy.public
ARMS = ('offered_alias', 'route_confirmed_alias')


@dataclass(frozen=True)
class AliasedWorld:
    world: object
    renderings: tuple

    def render(self, answer):
        names = list(answer)
        for slot, original, alternative in self.renderings:
            if names[slot] != original:
                raise ValueError('An endpoint alias lost its original assignment')
            names[slot] = alternative
        return tuple(names)

    def output_function(self, row):
        bindings = copy.prior.previous.post.bindings(row, self.world)
        return self.render(public.output_function(bindings, row))

    def score(self, row, sources):
        targets = list(row.reference)
        for slot, original, alternative in self.renderings:
            targets[slot] = {original} if alternative in targets[slot] else set()
        accuracy = public.class_success(self.world, row.field, targets, row.alternatives, row.clean, row.alphabet)
        picked = public.source_signature(self.world)
        return accuracy, row.weight * sum(p == t and t >= 0 for p, t in zip(picked, sources, strict=True))


def candidate_aliases(row, world, evidence, proofs):
    """Require the field to already hold the exact positively offered spelling."""
    frozen = copy.prior.previous.post.bindings(row, world)
    proposals = []
    occupied = dict((address, name) for address, name in frozen[:3] if isinstance(address, tuple))
    for slot, choices in enumerate(proofs, 3):
        atom, name = frozen[slot]
        matching = []
        if isinstance(atom, str) and atom == name:
            for address, flags in choices.items():
                if address == row.field or not flags & copy.OPEN_ALIAS or address not in occupied:
                    continue
                _, _, offered = evidence[address]
                original = occupied[address]
                if original in offered and copy.prior.alias.near_alias(original, name):
                    matching.append((address, original, name))
        proposals.append(matching[0] if len(matching) == 1 else None)
    return tuple(proposals)


def apply(row, world, proposals, route_names=None):
    """Compose closed address bindings with display forms witnessed in dialogue."""
    bindings = copy.prior.previous.post.bindings(row, world)
    original_output = public.output_function(bindings, row)
    bound = list(bindings)
    rendered = []
    if len({item[0] for item in proposals if item is not None}) < sum(item is not None for item in proposals):
        return AliasedWorld(world, ())
    for role, item in enumerate(proposals):
        if item is None:
            continue
        address, original, alternative = item
        if route_names is not None and alternative != route_names[role]:
            continue
        slot = 3 + role
        if (address == row.field or bindings[slot] != (alternative, alternative)
                or (address, original) not in bindings[:3]
                or not copy.prior.alias.near_alias(original, alternative)):
            raise ValueError('Alias proposal conflicts with an existing endpoint or venue')
        bound[slot] = address, original
        rendered.append((slot, original, alternative))
    if not rendered:
        return AliasedWorld(world, ())
    closed = public.closed(row, bound)
    if closed is None:
        raise ValueError('The canonical aliases did not form a closed world')
    plan = AliasedWorld(closed, tuple(rendered))
    if plan.output_function(row) != original_output:
        raise ValueError('Alias rendering changed a symbolic output')
    if row.clean is not None and plan.render(materialize(closed, row.field, row.clean)) != materialize(world, row.field, row.clean):
        raise ValueError('Alias rendering changed the clean output')
    return plan
