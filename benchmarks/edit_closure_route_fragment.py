"""Recover direction from earlier vehicle requests and grounded place mentions."""

from dataclasses import dataclass
import re

from . import edit_closure_address_grounding as grounding
from . import edit_closure_native_directional as directional
from . import edit_closure_postread_source as prior
from .edit_closure_entities import NULLS, TAXI, canonical
from .edit_closure_open_replan import materialize, opening
from .edit_closure_transport_intent import STATION_QUERY, TAXI_BOOK, VEHICLE_INFO
from .edit_closure_venue_alias_catalog import licensed


MODEL_REPLY = re.compile(r'(?:(?:i )?found (?:it )?)?(?:(?:the|your) )?model(?: is)?')
FROM = re.compile(r'\bfrom (?:the )?')
TO = re.compile(r'\bto (?:the )?')
AT = re.compile(r'\b(?:im|i am|we are) (?:now )?(?:at|near) (?:the )?')
EDIT = re.compile(r'\b(?:cancel (?:the |my |our )?(?:car|cab|taxi|ride)|'
                  r'(?:change|switch) (?:the |my |our )?(?:pickup|dropoff|destination)|'
                  r'(?:pick|drop) (?:me|us) (?:up|off) (?:instead|at))\b', re.I)
PARTIAL = re.compile(r'^(?:.*\b(?:want|need|like) to get )?from (?:the )?')


@dataclass(frozen=True)
class Venue:
    surface: str
    addresses: tuple


@dataclass(frozen=True)
class Route:
    stamp: int
    origin: Venue
    destination: Venue
    inferred: bool


def at_word(text, start, names):
    matches = [v for v in names if (text+' ').startswith(v+' ', start)]
    return max(matches, key=len, default=None)


def unique(values):
    values = set(values)
    return next(iter(values)) if len(values) == 1 else None


def proven_venues(prefix, fields, lines, extractor):
    names = {}
    offers = grounding.evidence(prefix, fields, extractor)
    catalog = prior.witnesses(prefix, fields, lines, extractor)
    for address, found in catalog.items():
        domain, stamp = address
        explicit = offers.get(address)
        for surface in found | ({explicit} if explicit else set()):
            if surface == explicit or surface in extractor.venue_names[domain]:
                names.setdefault(surface, set()).add(address)
    return names, offers


def detect(prefix, fields, lines, extractor):
    """Accept an unambiguous directional pair, or an explicitly acknowledged fragment."""
    addresses, offers = proven_venues(prefix, fields, lines, extractor)
    for i in range(len(prefix)-1, -1, -1):
        stamp, user, raw = prefix[i]
        if not user:
            continue
        text = canonical(raw)
        book = TAXI_BOOK.search(raw)
        info = VEHICLE_INFO.search(raw)
        reply = prefix[i+1] if i+1 < len(prefix) else None
        response = canonical(reply[2]) if reply is not None and not reply[1] else ''
        confirmed = bool(MODEL_REPLY.fullmatch(response) or VEHICLE_INFO.search(response))
        requested = bool(book or TAXI.search(raw) or info)
        if EDIT.search(raw) or (STATION_QUERY.search(raw) and not (book or info)):
            return None
        if not requested and not confirmed:
            continue
        anchors = {name: tuple(sorted(q for q in places if q[1] < stamp))
                   for name, places in addresses.items()}
        anchors = {name: places for name, places in anchors.items() if places}
        origins = {name for cue in (*FROM.finditer(text), *AT.finditer(text))
                   if (name := at_word(text, cue.end(), anchors))}
        targets = {name for cue in TO.finditer(text) if (name := at_word(text, cue.end(), anchors))}
        pair = unique((a, b) for a in origins for b in targets if a != b)
        if pair is None and not origins and book:
            bare = canonical(raw[book.end():])
            pair = unique((a, b) for a in anchors for b in targets if a != b
                          and bare.startswith(a+' to ') and at_word(bare, len(a)+4, anchors) == b)
        fragment = PARTIAL.match(text)
        if pair is not None and requested:
            a, b = pair
            return Route(stamp, Venue(a, anchors[a]), Venue(b, anchors[b]), False)
        if confirmed and fragment:
            a = at_word(text, fragment.end(), anchors)
            if a and text[fragment.end():] == a:
                source_domains = {q[0] for q in anchors[a]}
                latest = {}
                for q, name in sorted(offers.items(), key=lambda entry: entry[0][1]):
                    if q[1] < stamp and q[0] not in source_domains and not prior.related(a, name):
                        latest[q[0]] = name
                b = unique(latest.values())
                if b is not None:
                    return Route(stamp, Venue(a, anchors[a]), Venue(b, anchors[b]), True)
        # A newer booking/correction without a clear route supersedes older evidence.
        if origins or targets or book or fragment:
            return None
    return None


def apply(event, original, route, lines, catalog):
    if route is None:
        return original
    plan = original
    for role, venue in enumerate((route.origin, route.destination), 3):
        before = plan.render(materialize(plan.world, event.field, event.response))
        name = venue.surface
        old = before[role]
        if isinstance(plan.world.plan[role], tuple) or prior.same_name(before[7-role], name):
            continue
        normalized = licensed(catalog, role, name) or name
        if old not in NULLS and not prior.same_name(old, normalized):
            continue
        domain = unique(q[0] for q in venue.addresses)
        if domain is None:
            continue
        peers = tuple(sorted(venue.addresses, key=lambda q: -q[1]))
        candidates = []
        for address in peers:
            if address == event.field and not prior.same_name(event.response, name):
                continue
            candidate = (prior.rebind(event, plan, role, address) if old not in NULLS
                         else prior.route_binding(event, plan, role, address, normalized, lines))
            if candidate is not None:
                candidates.append(candidate)
        if old in NULLS and not route.inferred:
            literal = directional.literal(event, plan, role, normalized)
            if literal is not None:
                candidates.append(literal)
        for candidate in candidates:
            if opening(candidate.world) not in (None, event.field):
                continue
            rendered = candidate.render(materialize(candidate.world, event.field, event.response))
            expected = (*before[:role], normalized, *before[role+1:]) if old in NULLS else before
            if rendered == expected:
                plan = candidate
                break
    return plan
