"""Use witnessed training aliases to build and render closed venue candidates."""

from .edit_closure_act_alias_guard import route
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_open_replan import materialize
from .edit_closure_venue_alias_catalog import licensed, related


def normalize(event, plan, lines, catalog):
    """Keep the underlying assignment and address when a slot has a learned display name."""
    raw = materialize(plan.world, event.field, event.response)
    display = plan.render(raw)
    edits = []
    for i, (base, surface) in enumerate(zip(raw, display, strict=True)):
        target = licensed(catalog, i, surface)
        if (target is None or not related(base, target) or not route.guard.name_witness(lines, surface)
                or route.names.route.TIME_TAIL.sub('', target) != target):
            target = surface
        if base != target:
            edits.append((i, base, target))
    return AliasedWorld(plan.world, tuple(edits))


def addressed(prefix, fields, lines, extractor, models, catalog):
    """Rank venue names after requiring a unique legal source for the visible surface."""
    names, matrix = extractor.features(prefix)
    candidates = [[], []]
    at = {}
    for domain, model in enumerate(models):
        vocab = extractor.venue_counts[domain]
        p = model.predict_proba(matrix)[:, 1]
        options = [[], []]
        for index, surface in enumerate(names):
            target = licensed(catalog, domain, surface)
            if surface not in vocab and target not in vocab:
                continue
            if surface not in at:
                at[surface] = tuple(q for q in reversed(fields) if route.names.mentions(lines[q[1]], surface))
            addresses = at[surface]
            if {address[0] for address in addresses} != {domain} or not route.guard.name_witness(lines, surface):
                continue
            legal = tuple(sorted(addresses, key=lambda q: -q[1]))
            if surface in vocab:
                options[0].append((p[index], surface, legal))
            final = target if target in vocab else surface
            options[1].append((p[index], final, legal))
        for group, choices in zip(candidates, options, strict=True):
            if choices:
                _, name, legal = min(choices, key=lambda q: (-q[0], -q[2][0][1], q[1]))
                group.append((domain, name, legal))
    return tuple(tuple(group) for group in candidates), names
