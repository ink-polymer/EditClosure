"""Recover a missing COPY binding without changing the resolved state."""

from dataclasses import replace

from .edit_closure_open_replan import materialize


def attach_lineage(case, plan, answer, field, response, minimum_support):
    """Attach a compatible past binding using public lexical priors and the paid value.

    A pre-existing binding keeps its identity. An unattached literal can share an
    assignment already present in the selected state, reuse the actual paid value,
    or attach to a strongly supported public hypothesis about a past field.
    """
    assignment = {key: value for key, value in zip(plan, answer, strict=True) if isinstance(key, tuple)}
    revised = list(plan)
    for role in range(3, 5):
        literal = revised[role]
        if not isinstance(literal, str) or not literal:
            continue
        options = []
        for key in case.fields:
            if key[1] >= case.turn:
                raise ValueError('COPY support must precede the current frame')
            if key == field and response != literal:
                continue
            if key in assignment and assignment[key] != literal:
                continue
            names, probabilities = case.priors[key]
            support = float(probabilities[names.index(literal)]) if literal in names else 0.
            shared = revised[key[0]] == key and assignment[key] == literal
            if key == field or shared or support >= minimum_support:
                options.append((key == field, shared, support, key[1], key))
        if options:
            key = max(options)[-1]
            revised[role] = key
            assignment[key] = literal
    return tuple(revised)


def materialized_lineage(world, case, field, value, minimum_support):
    answer = materialize(world, field, value)
    plan = attach_lineage(case, world.plan, answer, field, value, minimum_support)
    if plan == world.plan:
        return world
    assignment = tuple(sorted({key: slot for key, slot in zip(plan, answer, strict=True)
                               if isinstance(key, tuple)}.items()))
    revised = replace(world, answer=answer, plan=plan, assignment=assignment)
    if materialize(revised) != answer:
        raise ValueError('Lineage repair changed the resolved state')
    return revised
