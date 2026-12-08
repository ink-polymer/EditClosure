"""Re-estimate the existing shared assignment of the single paid address."""

from . import edit_closure_paid_spelling as spelling
from . import edit_closure_postread_source as route
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_open_replan import materialize, opening


def compatible(a, b):
    return route.same_name(a, b) or spelling.nearby_name(a, b)


def licensed(name, options, vocabulary, line):
    """Require a vocabulary-licensed positive name at the original address."""
    if name not in vocabulary or not route.route.names.mentions(line, name):
        return None
    if any(other in vocabulary and not compatible(name, other) for other in options):
        return None
    return name


def corroborated_open_name(name, options, vocabulary, paid, prefix, lines):
    """License a new proper name if the other speaker repeats it after its offer."""
    if name is None or name in vocabulary or name not in options or not 2 <= len(name.split()) <= 12:
        return None
    stamp = paid[1]
    mentions = route.route.names.mentions
    if not mentions(lines[stamp], name) or not route.route.guard.name_witness(lines, name):
        return None
    if any(not compatible(other, name) for other in options):
        return None
    owner, = (user for t, user, _ in prefix if t == stamp)
    if any(t > stamp and user != owner and mentions(lines[t], name) for t, user, _ in prefix):
        return name
    return None


def apply(event, plan, name, lines, *, include_open=False):
    if name is None or (not include_open and opening(plan.world) is not None):
        return plan
    paid, observed = event.field, event.response
    affected = {i for i, atom in enumerate(plan.world.plan) if atom == paid}
    if not affected or any(i in affected for i, _, _ in plan.renderings):
        return plan
    if observed != name and (compatible(observed, name) or route.route.guard.name_witness(lines, observed)):
        return plan
    prior = materialize(plan.world, paid, observed)
    before = prior[min(affected)]
    if compatible(before, name):
        return plan
    revised = tuple(name if i in affected else value for i, value in enumerate(prior))
    world = route.route.public.closed(event, tuple(zip(plan.world.plan, revised, strict=True)))
    if world is None or world.plan != plan.world.plan:
        return plan
    proposal = AliasedWorld(world, plan.renderings)
    assert opening(world) in (None, paid)
    assert proposal.render(materialize(world, paid, observed)) == proposal.render(revised)
    return proposal
