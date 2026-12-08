"""Add closed venue and peer candidates from explicit public choices."""

import re

from . import benchmark_edit_closure_venue_commitment as commitment
from . import edit_closure_route_observation_guard as previous
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS, canonical
from .edit_closure_open_replan import materialize


names = previous.names
ARMS = ('explicit_venue', 'bound_peer', 'witnessed_peer', 'combined', 'source_preserving')
JUST_GO = re.compile(r"\bjust\s+(?:go|head|walk)\s+to\s+(.+)", re.I)
DEICTIC = re.compile(r"\b(?:this|that)\s+(hotel|inn|restaurant|attraction|museum|park)\b", re.I)
DOMAIN = {'hotel': 0, 'inn': 0, 'restaurant': 1, 'attraction': 2, 'museum': 2, 'park': 2}
UNSPECIFIED = frozenset('a an the some any another one first second this that it place hotel restaurant attraction please'.split())


def addressed(name, fields, lines, through):
    return tuple(h for h in fields if h[1] <= through and names.mentions(lines.get(h[1], ''), name))


def explicit_venues(prefix, fields, paid, lines):
    """Recognize a named choice when the venue domain is publicly determined."""
    accepted = [None] * 3
    turn = prefix[-1][0]
    for stamp, user, line in prefix:
        if not user or (stamp != turn and stamp != paid[1]):
            continue
        if commitment.directed.TAXI.search(line) or commitment.directed.witness.CAR.search(line):
            continue
        match = commitment.COMMIT.search(line) or JUST_GO.search(line)
        if match is None:
            continue
        phrase = commitment.END.split(match[1].strip(), maxsplit=1)[0]
        name = canonical(phrase)
        if len(name.split()) < 2 or set(name.split()) <= UNSPECIFIED or not names.mentions(lines[stamp], name):
            continue
        domains = {h[0] for h in addressed(name, fields, lines, stamp)}
        follow = line[match.start(1) + len(phrase):]
        typed = {DOMAIN[w.casefold()] for w in DEICTIC.findall(follow)}
        if domains and typed:
            domains &= typed
        elif typed:
            domains = typed
        if len(domains) == 1:
            domain, = domains
            accepted[domain] = stamp, name
    return tuple(accepted)


def venue_plan(event, plan, accepted, fields, lines):
    state = plan.render(materialize(plan.world, event.field, event.response))
    bindings = list(names.prior.previous.post.bindings(event, plan.world))
    for i, choice in enumerate(accepted):
        if choice is None:
            continue
        stamp, name = choice
        old = state[i]
        if (old == name or any(t >= stamp and names.mentions(text, old) for t, text in lines.items())
                or any(t > stamp and names.prior.text.witness.contains(text, name) and not names.mentions(text, name)
                       for t, text in lines.items())):
            continue
        if i == event.field[0] and (stamp == event.field[1] or bindings[i][0] == event.field) and event.response != name:
            continue
        peers = [h for h in addressed(name, fields, lines, stamp) if h[0] == i and h != event.field]
        options = sorted(peers, key=lambda h: -h[1])
        if i == event.field[0] and stamp == event.field[1] and event.response == name:
            options.insert(0, event.field)
        for address in (*options, name):
            proposed = list(bindings)
            proposed[i] = address, name
            closed = names.public.closed(event, proposed)
            if closed is not None:
                check = AliasedWorld(closed, plan.renderings)
                actual = check.render(materialize(closed, event.field, event.response))
                if actual[i] == name and all(v == state[j] for j, v in enumerate(actual) if j != i):
                    bindings, plan, state = proposed, check, actual
                    break
    return plan


def peer_plan(event, plan, request, available, fields, lines, *, literal=False):
    """Complete a directed pair when the read or an independent venue verifies the anchor."""
    if request is None or plan.renderings:
        return plan
    stamp, goals = request
    if goals[0] == goals[1]:
        return plan
    state = materialize(plan.world, event.field, event.response)
    for role in (0, 1):
        anchor, slot = 3 + role, 4 - role
        observed, proposed = goals[role], goals[1 - role]
        stored = plan.world.plan[anchor]
        paid_anchor = (stored == event.field and stored[1] <= stamp and event.response == observed
                       and names.mentions(lines.get(stored[1], ''), observed))
        bound_anchor = stored in available[role]
        current = state[slot]
        if (state[anchor] != observed or not (paid_anchor or bound_anchor) or current == proposed
                or (current not in NULLS and (names.compatible_spelling(current, proposed)
                                             or previous.share_name_anchors(current, proposed)))
                or any(t >= stamp and names.mentions(text, current) for t, text in lines.items())):
            continue
        matches = [a for a in available[1 - role] if a in fields and a != event.field and state[a[0]] == proposed]
        before = list(names.prior.previous.post.bindings(event, plan.world))
        # An unbound display may be copied from public text when the venue also agrees.
        extra = (proposed,) if literal and proposed in state[:3] and any(
            t < stamp and names.mentions(text, proposed) for t, text in lines.items()) else ()
        for a in (*matches, *extra):
            after = before.copy()
            after[slot] = a, proposed
            closed = names.public.closed(event, after)
            if closed is not None:
                checked = materialize(closed, event.field, event.response)
                if checked[slot] == proposed and all(v == state[j] for j, v in enumerate(checked) if j != slot):
                    return AliasedWorld(closed, ())
    return plan


def preserve_sources(original, candidate, fallback):
    """Keep each already identified source class, allowing unresolved classes to be filled."""
    signature = names.public.source_signature
    old, new = signature(original.world), signature(candidate.world)
    return candidate if all(a < 0 or a == b for a, b in zip(old, new, strict=True)) else fallback


def cases(row, control, request, witnesses, prefix, fields, choices, lines):
    for case, *plans in previous.cases(row, control, request, witnesses, prefix):
        old = plans[-1]
        alternatives = frozenset(case.alternatives)
        for observation in dict.fromkeys((*case.alternatives, case.clean)):
            if observation is None:
                continue
            event = names.prior.paid.subcase(case, observation, alternatives)
            venue = venue_plan(event, old, choices, fields, lines) if any(choices) else old
            peer = peer_plan(event, old, request, witnesses, fields, lines)
            public = peer_plan(event, peer, request, witnesses, fields, lines, literal=True)
            combined = peer_plan(event, venue, request, witnesses, fields, lines, literal=True)
            yield event, old, venue, peer, public, combined, preserve_sources(old, combined, venue)
