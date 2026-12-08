"""Conserve a supported single-read plan with a public text-only response hypothesis."""

from dataclasses import dataclass

from . import edit_closure_endpoint_feedback as endpoint
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS
from .edit_closure_open_replan import materialize, opening


shared = endpoint.shared
names = shared.route.route.names
public = shared.route.route.public


@dataclass(frozen=True)
class Plan:
    atoms: tuple
    raw: tuple
    shown: tuple

    @property
    def sources(self):
        return tuple(atom[0] if isinstance(atom, tuple) else -1 for atom in self.atoms[3:])


def nominate(paid, request, fields, prefix, lines, options, normalized, vocabulary):
    """Reuse established address-grounding and endpoint certificates."""
    estimate = shared.licensed(normalized, options, vocabulary, lines[paid[1]])
    estimate = estimate or shared.corroborated_open_name(normalized, options, vocabulary, paid, prefix, lines)
    direction = endpoint.witness(paid, request, fields, lines, options)
    if direction and estimate and direction[1] != estimate:
        return estimate, direction, None
    return estimate, direction, estimate or (direction[1] if direction else None)


def supported_read(observed, hypothetical, lines):
    return (shared.compatible(observed, hypothetical) or shared.route.route.guard.name_witness(lines, observed))


def components(first, second):
    """Each shared address belongs to one component in the two competing plans."""
    unseen = set(range(5))
    while unseen:
        group = {min(unseen)}
        while True:
            addresses = {plan[i] for plan in (first, second) for i in group if isinstance(plan[i], tuple)}
            expanded = {j for j in unseen if first[j] in addresses or second[j] in addresses} | group
            if expanded == group:
                break
            group = expanded
        yield group
        unseen.difference_update(group)


def apply(event, original, hypothesis, fields, lines, request, *, scope='whole'):
    """Switch only closed plans, preserving previously assigned COPY categories."""
    if hypothesis is None:
        return original
    proposed_name, alternative = hypothesis
    if supported_read(event.response, proposed_name, lines):
        return original

    def preserves(i):
        new = alternative.atoms[i]
        if new != original.atoms[i] and isinstance(new, tuple) and new not in fields:
            return False
        if i < 3 or not isinstance(original.atoms[i], tuple):
            return True
        return isinstance(new, tuple) and new[0] == original.atoms[i][0]

    accepted = set()
    if scope == 'whole':
        if all(preserves(i) for i in range(5)):
            accepted.update(range(5))
    else:
        def text_time(name):
            return max((t for t, line in lines.items() if names.mentions(line, name)), default=-1)

        def supported(i):
            old, new = original.shown[i], alternative.shown[i]
            return (old == new or (alternative.atoms[i] == event.field and new == proposed_name)
                    or (i >= 3 and request is not None and request[1][i-3] == new)
                    or (new not in NULLS and text_time(new) >= max(0, text_time(old))))

        for slots in components(original.atoms, alternative.atoms):
            touches_read = any(original.atoms[i] == event.field or alternative.atoms[i] == event.field for i in slots)
            has_route = scope == 'read_or_route' and request is not None and any(
                i >= 3 and original.shown[i] != alternative.shown[i] and alternative.shown[i] == request[1][i-3]
                for i in slots)
            if scope != 'all_supported' and not (touches_read or has_route):
                continue
            if all(preserves(i) and supported(i) for i in slots):
                accepted.update(slots)

    parts = []
    for before, after in zip((original.atoms, original.raw, original.shown),
                             (alternative.atoms, alternative.raw, alternative.shown), strict=True):
        parts.append(tuple(new if i in accepted else old for i, (old, new) in enumerate(zip(before, after, strict=True))))
    result = Plan(*parts)
    if result == original:
        return original
    closed = public.closed(event, tuple(zip(result.atoms, result.raw, strict=True)))
    if closed is None or closed.plan != result.atoms:
        return original
    aliases = tuple((i, v, w) for i, (v, w) in enumerate(zip(result.raw, result.shown, strict=True)) if v != w)
    rebuilt = AliasedWorld(closed, aliases)
    assert opening(closed) in (None, event.field)
    assert rebuilt.render(materialize(closed, event.field, event.response)) == result.shown
    return result
