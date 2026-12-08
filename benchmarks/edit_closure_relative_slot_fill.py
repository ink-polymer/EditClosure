"""Fill an empty relative venue slot using a witnessed cross-domain anchor."""

from . import edit_closure_venue_relations as relations
from .benchmark_edit_closure_public_bindings import closed
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS, VENUES, canonical
from .edit_closure_open_replan import materialize, opening
from .edit_closure_route_pair_binding import observe


EMPTY = {'', 'none', 'not mentioned'}
MIN_CONFIDENCE = .65  # The threshold of the existing named-anchor decoder.


def leading_anchor(current, names, evidence, role):
    cue = relations.LOCATION.search(current)
    if cue is None:
        return None
    after = canonical(current[cue.end():])
    choices = [slot for slot, value in enumerate(names[:3]) if slot != role and value not in NULLS
               and (after == value or after.startswith(value+' ')) and value in evidence[slot]]
    return choices[0] if len(choices) == 1 else None


def public_requests(prefix, extractor, model):
    if not prefix or not prefix[-1][1]:
        return {}
    return {role: value for role, value in relations.predict(prefix, extractor, model).items()
            if value[0] >= MIN_CONFIDENCE}


def apply(event, plan, prefix, fields, predictions, legacy, *, exact_witness):
    """Use the read response only through the already materialized one-read plan."""
    if not predictions:
        return plan
    before = observe(plan, event)
    current = prefix[-1][2]
    lines = {t: canonical(line) for t, _, line in prefix[:-1]}
    witnessed = [{before[role]} if any(
        (line == before[role] or f' {before[role]} ' in f' {line} ')
        for domain, t in fields if domain == role and (line := lines.get(t))) else set()
        for role in range(3)]
    order = relations.task_order(prefix[:-1]) if exact_witness else {}
    values = materialize(plan.world, event.field, event.response)
    bindings = list(zip(plan.world.plan, values, strict=True))
    changed = set()
    for role in predictions:
        if before[role] not in EMPTY or isinstance(plan.world.plan[role], tuple):
            continue
        suggestion = legacy[role]
        if suggestion is None and exact_witness:
            anchor = leading_anchor(current, before, witnessed, role)
            if anchor in order:
                suggestion = (prefix[-1][0], f'appearing in {VENUES[role]}s near id {order[anchor]}')
        if suggestion is not None:
            _, name = suggestion
            bindings[role] = name, name
            changed.add(role)
    if not changed:
        return plan
    world = closed(event, bindings)
    if world is None or opening(world) != opening(plan.world):
        return plan
    revised = AliasedWorld(world, tuple(x for x in plan.renderings if x[0] not in changed))
    after = observe(revised, event)
    if any(a != b for i, (a, b) in enumerate(zip(before, after, strict=True)) if i not in changed):
        raise ValueError('A relative fill modified a protected value')
    return revised
