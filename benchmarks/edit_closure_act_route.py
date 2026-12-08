"""Use previously released taxi-act types to bind a public directed route."""

from itertools import product

from . import edit_closure_address_grounding as prior
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS
from .edit_closure_open_replan import materialize
from .edit_closure_route_recovery import CORRECTION, ENDPOINT, route_pair


names, public = prior.names, prior.names.public
guard = prior.prior.consensus.previous
witness = names.prior.directed.witness


def past_tags(messages, turn):
    """Project the original public act interface to earlier taxi type markers."""
    return frozenset(t for t, msg in enumerate(messages[:turn])
                     if any(str(act[1]).casefold() == 'taxi' for act in msg['dialog_act']))


def tagged_route(prefix, turn, stamps):
    """Attach each public act to the most recent user text already in the prefix."""
    active, previous = None, None
    for stamp, user, text in prefix:
        if stamp >= turn:
            break
        if user:
            previous = stamp, text
        if previous is None or stamp not in stamps:
            continue
        origin, message = previous
        pair = route_pair(message)
        if pair is not None:
            active = origin, stamp, pair
        elif CORRECTION.search(message) and ENDPOINT.search(message):
            active = None
    return active


def selected_route(prefix, text, tagged):
    if tagged is None:
        return text
    origin, _, pair = tagged
    if text is not None and text[0] >= origin:
        return text
    # A newer explicit revision with no complete replacement invalidates the old pair.
    if any(t > origin and user and ENDPOINT.search(line) and (CORRECTION.search(line) or witness.NEGATION.search(line))
           for t, user, line in prefix):
        return text
    return origin, pair


def exact_witnesses(request, fields, lines):
    if request is None:
        return (), ()
    stamp, goals = request
    groups = []
    for name, other in (goals, goals[::-1]):
        matches = [q for q in fields if q[1] <= stamp and names.mentions(lines.get(q[1], ''), name)
                   and not witness.witness.contains(lines.get(q[1], ''), other)]
        groups.append(tuple(sorted(matches, key=lambda x: -x[1])) if len({q[0] for q in matches}) == 1 else ())
    return tuple(groups)


def replan(event, plan, request, legal, lines, *, shared_write=False):
    """Bind each route role from exact public evidence without losing a source class."""
    if request is None or plan.renderings or not all(legal):
        return plan
    _, goals = request
    world = plan.world
    before = materialize(world, event.field, event.response)
    binding = tuple(zip(world.plan, before, strict=True))
    source = public.source_signature(world)
    occupied = {addr: value for addr, value in binding if isinstance(addr, tuple)}
    candidates = []
    for i, (name, anchors) in enumerate(zip(goals, legal, strict=True)):
        slot = 3 + i
        old, value = binding[slot]
        if (value == name and source[i] >= 0) or (value not in NULLS and value != name and names.compatible_spelling(value, name)):
            candidates.append((binding[slot],))
            continue
        alternatives = [(old, value)]
        for field in anchors:
            if source[i] >= 0 and field[0] != source[i]:
                continue
            existing = occupied.get(field)
            if field == event.field and event.response != name:
                if not shared_write or guard.name_witness(lines, event.response) or names.compatible_spelling(event.response, name):
                    continue
            if existing is not None and existing != name:
                if not shared_write or not isinstance(existing, str) or guard.name_witness(lines, existing) or names.compatible_spelling(existing, name):
                    continue
            # Preserve a later, explicitly witnessed endpoint instead of replaying an older route.
            if value not in NULLS and value != name and any(t > request[0] and names.mentions(line, value) for t, line in lines.items()):
                continue
            alternatives.append((field, name))
        candidates.append(tuple(dict.fromkeys(alternatives)))

    best, rating = plan, (sum(a == b for a, b in zip(before[3:], goals, strict=True)), 0, 0)
    for endpoints in product(*candidates):
        if endpoints == binding[3:]:
            continue
        proposal = dict((a, name) for a, name in endpoints if isinstance(a, tuple))
        venues = tuple((a, proposal[a]) if a in proposal and shared_write else (a, v) for a, v in binding[:3])
        closed = public.closed(event, (*venues, *endpoints))
        if closed is None:
            continue
        now = materialize(closed, event.field, event.response)
        rebound = public.source_signature(closed)
        if any(a >= 0 and a != b for a, b in zip(source, rebound, strict=True)):
            raise ValueError('A tagged route lost an existing source class')
        specs = (sum(a == b for a, b in zip(now[3:], goals, strict=True)),
                 sum(a < 0 <= b for a, b in zip(source, rebound, strict=True)),
                 -sum(a != b for a, b in zip(now[:3], before[:3], strict=True)))
        if specs > rating:
            best, rating = AliasedWorld(closed, ()), specs
    return best
