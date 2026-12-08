"""Keep taxi state tied to public transport commitments in the visible prefix."""

from dataclasses import dataclass
from itertools import product
import re

from . import edit_closure_address_grounding as address
from .benchmark_edit_closure_anchored_route import CHOSEN_MODE, TAXI_MODES
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS, TAXI, canonical
from .edit_closure_open_replan import materialize, opening
from .edit_closure_route_recovery import route_pair


PUBLIC_MODE = r'subway|metro|tram|light rail|train|railway|bus'
VEHICLE_INFO = re.compile(r'\b(?:license plates?|number plates?|plate numbers?|(?:car|taxi|vehicle) models?|(?:car|taxi|vehicle) types?|type of (?:car|taxi))\b', re.I)
TAXI_BOOK = re.compile(r'\b(?:book|call|order|reserve|send|find|get)(?:\s+(?:me|us))?\s+(?:the\s+|a\s+|an\s+)?(?:taxi|cab|car)\b', re.I)
STATION_QUERY = re.compile(r'\b(?:tell|check|find|show|know|which|what|where|give)\b[^.;!?]{0,75}'
                           r'\b(?:' + PUBLIC_MODE + r') stations?\b', re.I)
STATION_LABEL = re.compile(r'\b(?:' + PUBLIC_MODE + r') stations?\b', re.I)
STATION_ROLES = re.compile(r'\b(?:departure|destination|starting point|arrival|end|get on|get off)\b', re.I)
MODEL_QUESTION = re.compile(r'\b(?:what|which|find|tell|check|know)\b[^.;!?]{0,30}\bmodels?\b', re.I)
CLAUSE_BREAK = re.compile(r'[.!?;]|,\s+')


@dataclass(frozen=True)
class Intent:
    transit: tuple | None
    explicit_taxi: bool
    switched: tuple | None


def analyze(prefix, *, station_queries=False, require_reply=False):
    """Carry prior taxi commitments and recognize later vehicle-detail switches."""
    transit, switched = None, None
    taxi = False
    for i, (stamp, user, line) in enumerate(prefix):
        if not user:
            continue
        modes = {match[1].casefold() for match in CHOSEN_MODE.finditer(line)}
        pair = route_pair(line)
        explicit = bool(modes & TAXI_MODES or TAXI.search(line))
        has_info = bool(VEHICLE_INFO.search(line) or explicit and MODEL_QUESTION.search(line))
        book = bool(TAXI_BOOK.search(line))
        mixed_ride = bool(modes & TAXI_MODES and modes - TAXI_MODES)
        station = station_queries and STATION_QUERY.search(line) and not (has_info or book or mixed_ride)
        if station and explicit and require_reply:
            reply = prefix[i + 1][2] if i + 1 < len(prefix) and not prefix[i + 1][1] else ''
            station = bool(STATION_LABEL.search(reply) and STATION_ROLES.search(reply) and not VEHICLE_INFO.search(reply))
        public_trip = bool(pair and ((modes and not modes & TAXI_MODES) or station))
        if public_trip:
            transit = stamp, pair
        scoped_taxi = not public_trip and bool(book or has_info or (pair and explicit))
        if not scoped_taxi:
            continue
        if not taxi and pair is None and transit is not None and (explicit or book):
            switched = stamp, transit[1]
        taxi = True
    return Intent(transit, taxi, switched)


def clear_public_trip(event, plan, intent):
    if intent.transit is None or intent.explicit_taxi:
        return plan
    before = plan.render(materialize(plan.world, event.field, event.response))
    routes = {name for name in before[3:] if name not in NULLS}
    if not routes or not routes <= set(intent.transit[1]):
        return plan
    internal = materialize(plan.world, event.field, event.response)
    bindings = (*zip(plan.world.plan[:3], internal[:3], strict=True), (None, ''), (None, ''))
    closed = address.names.public.closed(event, bindings)
    if closed is None:
        return plan
    rendered = AliasedWorld(closed, tuple(edit for edit in plan.renderings if edit[0] < 3))
    if rendered.render(materialize(closed, event.field, event.response)) != (*before[:3], '', ''):
        raise ValueError('Clearing a public transit pair changed an unrelated venue')
    return rendered


def announced_offers(prefix, fields):
    """Parse a single explicit recommendation inside a system clause."""
    anchors = {}
    for domain, stamp in fields:
        anchors.setdefault(stamp, set()).add(domain)
    offered = {}
    for stamp, user, text in prefix:
        domains = anchors.get(stamp, set())
        if user or len(domains) != 1:
            continue
        found = set()
        for clause in CLAUSE_BREAK.split(text):
            match = address.OFFERED.match(clause)
            if match:
                name = address.literal(match[1])
                if name and address.names.mentions(canonical(clause), name):
                    found.add(name)
        if len(found) == 1:
            offered[next(iter(domains)), stamp] = next(iter(found))
    return offered


def fill_transit_venue(event, plan, intent, offers, fields):
    """Bind a missing venue when a transit request names the earlier offered entity."""
    if intent.transit is None or intent.explicit_taxi or plan.renderings:
        return plan
    stamp, goals = intent.transit
    state = materialize(plan.world, event.field, event.response)
    if any(name not in NULLS for name in state[3:]):
        return plan
    bindings = list(zip(plan.world.plan, state, strict=True))
    for i, name in enumerate(state[:3]):
        if name not in NULLS or not any(a[0] == i for a in fields):
            continue
        latest = max((a for a in fields if a[0] == i), key=lambda a: a[1])
        proposed = offers.get(latest)
        if latest != event.field and latest[1] < stamp and proposed in goals:
            bindings[i] = latest, proposed
    changed = address.names.public.closed(event, bindings)
    if changed is None or address.names.public.source_signature(changed) != address.names.public.source_signature(plan.world):
        return plan
    if opening(changed) != opening(plan.world):
        return plan
    return AliasedWorld(changed, ())


def resume_taxi(event, plan, request, lines, fields):
    """Fill an elliptical taxi switch from its earlier, publicly grounded pair."""
    if request is None or plan.renderings:
        return plan
    stamp, goals = request
    before = materialize(plan.world, event.field, event.response)
    bindings = tuple(zip(plan.world.plan, before, strict=True))
    pools = []
    for i, name in enumerate(goals, 3):
        old = before[i]
        if old == name:
            pools.append((bindings[i],))
            continue
        if old not in NULLS and any(t >= stamp and address.names.mentions(line, old) for t, line in lines.items()):
            return plan
        other = goals[4 - i]
        valid = [a for a in fields if a[1] <= stamp and address.names.mentions(lines.get(a[1], ''), name)
                 and not address.names.mentions(lines.get(a[1], ''), other) and (a != event.field or event.response == name)]
        if len({a[0] for a in valid}) != 1:
            return plan
        pools.append(tuple((a, name) for a in sorted(valid, key=lambda a: -a[1])))
    for route in product(*pools):
        closed = address.names.public.closed(event, (*bindings[:3], *route))
        if closed is not None and materialize(closed, event.field, event.response) == (*before[:3], *goals):
            return AliasedWorld(closed, ())
    return plan
