"""Keep confirmed venue candidates through secondary nearby suggestions."""

from collections import defaultdict
from dataclasses import dataclass
import re

from . import edit_closure_address_grounding as grounding
from .benchmark_edit_closure_public_bindings import closed
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS, TAXI, canonical
from .edit_closure_open_replan import materialize, opening
from .edit_closure_route_fragment_anchor import ACCEPT, REJECT
from .edit_closure_transport_intent import STATION_QUERY, TAXI_BOOK, VEHICLE_INFO
from .edit_closure_venue_alias_catalog import licensed
from .edit_closure_venue_evidence import OFFER


TYPES = r'hotels?|restaurants?|attractions?|scenic spots?'
ROLE = {label: role for role, labels in enumerate((('hotel', 'hotels'), ('restaurant', 'restaurants'),
                                                  ('attraction', 'attractions', 'scenic spot', 'scenic spots')))
        for label in labels}
NAMED_CHOICE = re.compile(rf"\b(?:i\s*['’]m going to|i am going to|i will visit|i want to visit|"
                          rf"i (?:choose|pick|will book)|let['’]s (?:visit|book))\s+(?:the )?"
                          rf"({TYPES})\s+(?:of|called|named)\s+([^,;.!?]+)", re.I)
COMPOUND_NAME = re.compile(r'[A-Z][a-z]+(?: [A-Za-z]+){2,7} and [A-Z][a-z]+')
NEAR = re.compile(r'\b(?:near|around)\s+(?=[a-z])')
NEAR_RESPONSE = re.compile(rf'\b(?:nearby|surrounding)\s+({TYPES})\b')
DOMAIN = re.compile(rf'\b({TYPES})\b')
REPLACEMENT = re.compile(r'\b(?:change|switch|replace|cancel)\b|\b(?:different|another) one\b')
TRANSPORT = (TAXI, TAXI_BOOK, VEHICLE_INFO, STATION_QUERY)


@dataclass(frozen=True)
class Confirmation:
    address: tuple[int, int]
    surface: str


def named_venue(surface, prefix, turn):
    ordinary = grounding.literal(surface)
    if ordinary is not None:
        return ordinary
    name = canonical(surface)
    if COMPOUND_NAME.fullmatch(surface.strip()) and any(
            t != turn and grounding.names.mentions(canonical(line), name) for t, _, line in prefix):
        return name
    return None


def scopes(prefix, fields, grounded):
    confirmations, secondary = {}, defaultdict(list)
    for i, (turn, user, raw) in enumerate(prefix):
        text = canonical(raw)
        if user:
            if any(p.search(raw) for p in TRANSPORT):
                continue
            if REJECT.search(text) or REPLACEMENT.search(text):
                affected = {ROLE[m[1]] for m in DOMAIN.finditer(text)} or set(confirmations)
                for role in affected:
                    confirmations.pop(role, None)
                    secondary.pop(role, None)
            named = [(ROLE[m[1].casefold()], named_venue(m[2], prefix, turn)) for m in NAMED_CHOICE.finditer(raw)]
            if len(named) == 1:
                role, surface = named[0]
                if surface and (role, turn) in fields:
                    confirmations[role] = Confirmation((role, turn), surface)
                    secondary.pop(role, None)
            continue
        query = canonical(prefix[i-1][2]) if i and prefix[i-1][1] else ''
        adjacent = {ROLE[m[1]] for line in (text, query) for m in NEAR_RESPONSE.finditer(line)}
        if (clause := NEAR.search(query)) is not None:
            adjacent.update(ROLE[m[1]] for m in DOMAIN.finditer(query[:clause.start()]))
        for role in adjacent:
            if role in confirmations:
                secondary[role].append(text)
        if not OFFER.search(raw) or i + 1 == len(prefix) or not prefix[i+1][1]:
            continue
        uptake = canonical(prefix[i+1][2])
        if not ACCEPT.search(uptake) or REJECT.search(uptake):
            continue
        candidates = [(q, name) for q, name in grounded.items() if q[1] == turn and q[0] not in adjacent]
        if len(candidates) == 1:
            q, name = candidates[0]
            confirmations[q[0]] = Confirmation(q, name)
            secondary.pop(q[0], None)
    return confirmations, dict(secondary)


def spelling(surface, vocabulary, role, catalog):
    known = licensed(catalog, role, surface)
    if known:
        return known
    key = grounding.content(surface)
    matches = vocabulary.get(key, ())
    return next(iter(matches)) if len(matches) == 1 else surface


def normalized_names(extractor):
    by_role = []
    for names in extractor.venue_names:
        index = defaultdict(set)
        for name in names:
            index[grounding.content(name)].add(name)
        by_role.append(dict(index))
    return tuple(by_role)


def apply(event, original, evidence, vocabulary, catalog):
    confirmations, nearby = evidence
    plan = original
    for role, lines in sorted(nearby.items()):
        confirmed = confirmations[role]
        raw = materialize(plan.world, event.field, event.response)
        shown = plan.render(raw)
        value, atom = shown[role], plan.world.plan[role]
        if value in NULLS or atom == event.field or not any(grounding.names.mentions(t, value) for t in lines):
            continue
        name = spelling(confirmed.surface, vocabulary[role], role, catalog)
        if grounding.content(name) == grounding.content(value):
            continue
        address = confirmed.address
        if address == event.field and grounding.content(event.response) != grounding.content(name):
            continue
        assigned = event.response if address == event.field else name
        # Preserve all current uses of the paid field and both endpoint bindings.
        if any(a == address and v != assigned for a, v in zip(plan.world.plan, raw, strict=True)):
            continue
        options = list(zip(plan.world.plan, raw, strict=True))
        options[role] = address, assigned
        world = closed(event, options)
        if world is None or opening(world) not in (None, event.field):
            continue
        if opening(plan.world) is not None and opening(world) != opening(plan.world):
            continue
        renderings = tuple(p for p in plan.renderings if p[0] != role)
        if assigned != name:
            renderings += ((role, assigned, name),)
        revised = AliasedWorld(world, renderings)
        resolved = revised.render(materialize(world, event.field, event.response))
        if resolved == (*shown[:role], name, *shown[role+1:]):
            plan = revised
    return plan
