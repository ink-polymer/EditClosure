"""Repair a shared paid assignment with corroborating public dialogue evidence."""

from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import canonical, matcher
from .edit_closure_open_replan import materialize, opening
from .edit_closure_route_public_choice import names, previous


ARMS = ('route_agreement', 'typed_repetition', 'combined')


def proposals(prefix, paid, request, vocab, patterns):
    """Use two positive occurrences, with one on the exact paid address."""
    lines = {t: canonical(line) for t, _, line in prefix}
    speakers = {t: user for t, user, _ in prefix}
    domain, stamp = paid
    if stamp not in lines or not 0 <= domain < len(vocab):
        return None, None
    visible = lines[stamp]
    candidate = None
    if request is not None and request[0] > stamp:
        names_on_route = tuple(name for name in request[1] if names.mentions(visible, name))
        if len(names_on_route) == 1:
            (name,) = names_on_route
            typed = {i for i, group in enumerate(vocab) if name in group}
            if (not typed or typed == {domain}) and previous.name_witness(lines, name):
                candidate = name
    typed_here = {name for name in patterns[domain].findall(visible) if names.mentions(visible, name)}
    if candidate is not None and any(not names.route.plausible_name(n, candidate) for n in typed_here):
        candidate = None
    repeated = None
    if len(typed_here) == 1:
        (name,) = typed_here
        if (sum(name in group for group in vocab) == 1 and previous.name_witness(lines, name)
                and any(speakers[t] != speakers[stamp] and names.mentions(text, name) for t, text in lines.items())):
            repeated = name
    return candidate, repeated


def correct(event, plan, name, lines):
    """Replace one inferred value, leaving the addresses and unrelated outputs fixed."""
    paid, observed = event.field, event.response
    if name is None or opening(plan.world) != paid or plan.world.plan[paid[0]] != paid:
        return plan
    if (names.route.plausible_name(observed, name) or previous.share_name_anchors(observed, name)
            or previous.name_witness(lines, observed)):
        return plan
    before = names.prior.previous.post.bindings(event, plan.world)
    affected = {i for i, (atom, _) in enumerate(before) if atom == paid}
    if any(i in affected for i, _, _ in plan.renderings):
        return plan
    bindings = [(atom, name if i in affected else value) for i, (atom, value) in enumerate(before)]
    closed = names.public.closed(event, bindings)
    if closed is None or closed.plan != plan.world.plan:
        return plan
    projected = AliasedWorld(closed, plan.renderings)
    wanted = tuple(name if i in affected else value for i, value in enumerate(
        plan.render(materialize(plan.world, paid, observed))))
    if projected.render(materialize(closed, paid, observed)) != wanted:
        raise ValueError('Paid consensus produced an inconsistent shared assignment')
    return projected


def patterns(vocab):
    return tuple(matcher(group) for group in vocab)
