"""Conserve supported spellings when stronger route bindings use an alias."""

from . import edit_closure_act_route as route
from . import edit_closure_paid_spelling as spelling
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS
from .edit_closure_open_replan import materialize


def alias(a, b):
    if a in NULLS or b in NULLS:
        return False
    if a != b and route.names.route.TIME_TAIL.sub('', a) == b:
        return False
    short, long = sorted((a.split(), b.split()), key=len)
    prefix = 2 <= len(short) < len(long) and short == long[:len(short)]
    return prefix or spelling.nearby_name(a, b) or route.guard.share_name_anchors(a, b) or route.names.compatible_spelling(a, b)


def conserve(event, original, updated):
    if original == updated:
        return original
    old = original.render(materialize(original.world, event.field, event.response))
    new = updated.render(materialize(updated.world, event.field, event.response))
    wanted = tuple(a if a != b and alias(a, b) else b for a, b in zip(old, new, strict=True))
    if wanted == new:
        return updated
    atoms = tuple(original.world.plan[i] if value != new[i] and not isinstance(atom, tuple) else atom
                  for i, (atom, value) in enumerate(zip(updated.world.plan, wanted, strict=True)))
    assignments = {}
    for i, atom in enumerate(atoms):
        if not isinstance(atom, tuple):
            continue
        value = wanted[i]
        if i < 3 and atom in assignments and assignments[atom] != value:
            return original
        assignments.setdefault(atom, value)
    bindings, rendered = [], []
    for i, atom in enumerate(atoms):
        value = assignments[atom] if isinstance(atom, tuple) else wanted[i]
        bindings.append((atom, value))
        if value != wanted[i]:
            if i < 3 or not alias(value, wanted[i]):
                return original
            rendered.append((i, value, wanted[i]))
    corrected = route.public.closed(event, bindings)
    if corrected is None:
        return original
    a, b = route.public.source_signature(original.world), route.public.source_signature(corrected)
    if any(v >= 0 and v != w for v, w in zip(a, b, strict=True)):
        return original
    plan = AliasedWorld(corrected, tuple(rendered))
    if plan.render(materialize(corrected, event.field, event.response)) != wanted:
        raise ValueError('Alias preservation changed an unrelated protected output')
    return plan
