"""Bind a public pickup fragment separately from inferring its missing destination."""

from dataclasses import dataclass
import re

from . import edit_closure_route_fragment as earlier
from . import edit_closure_route_pair_binding as pair
from .edit_closure_entities import NULLS, TAXI, canonical
from .edit_closure_open_replan import opening
from .edit_closure_transport_intent import STATION_QUERY, TAXI_BOOK, VEHICLE_INFO
from .edit_closure_venue_evidence import OFFER


FROM = re.compile(r'\bfrom (?:the )?(.+)$')
NEW_ROLE = re.compile(r'\b(?:to|from|pickup|dropoff|departure|destination|instead|versus)\b')
GENERIC = frozenset(('a', 'the', 'this', 'that', 'hotel', 'restaurant', 'attraction', 'place', 'near', 'my', 'here', 'there'))
ACCEPT = re.compile(r'^(?:ok|okay|yes|great|perfect|sounds good|that works|i ll take|i will take)\b')
FOLLOWUP = re.compile(r'\b(?:address|phone|telephone|opening hours|rating|ticket price|fare|cost)\b')
REJECT = re.compile(r"\b(?:no thanks|not that|don t want|do not want|not interested|one instead|another one|different one)\b")


@dataclass(frozen=True)
class Fragment:
    stamp: int
    origin: str


def acknowledged(prefix):
    """An incomplete pickup is active only after a visible vehicle reply."""
    for i in range(len(prefix)-1, -1, -1):
        stamp, user, raw = prefix[i]
        if not user:
            continue
        text = canonical(raw)
        if earlier.EDIT.search(raw) or STATION_QUERY.search(raw):
            return None
        mentions_vehicle = bool(TAXI.search(raw) or TAXI_BOOK.search(raw))
        match = FROM.search(text)
        if not match:
            if mentions_vehicle and not VEHICLE_INFO.search(raw):
                return None
            continue
        reply = prefix[i+1] if i+1 < len(prefix) else None
        surface = match[1].strip()
        if not reply or reply[1] or not 2 <= len(surface.split()) <= 14 or NEW_ROLE.search(surface):
            return None
        if len(set(surface.split())-GENERIC) < 2:
            return None
        response = canonical(reply[2])
        if earlier.MODEL_REPLY.fullmatch(response) or (VEHICLE_INFO.search(reply[2]) and '?' not in reply[2] and not REJECT.search(response)):
            return Fragment(stamp, surface)
        return None
    return None


def names_match(short, full):
    if short == full:
        return True
    if len(set(short.split())-GENERIC) < 2 or not full.startswith(short+' '):
        return False
    numbered = lambda text: tuple(w for w in text.split() if any(c.isdigit() for c in w))
    return numbered(short) == numbered(full)


def origin_witness(fragment, plan, event, offers, fields, lines):
    values = pair.observe(plan, event)
    matches = [(q, name) for q, name in offers.items() if q[1] < fragment.stamp and names_match(fragment.origin, name)]
    for i, atom in enumerate(plan.world.plan[:3]):
        if (isinstance(atom, tuple) and atom in fields and atom[0] == i and atom[1] < fragment.stamp and
                names_match(fragment.origin, values[i]) and pair.witness.route.names.mentions(lines[atom[1]], fragment.origin)):
            matches.append((atom, values[i]))
    if len({q[0] for q, _ in matches}) != 1:
        return None
    full = max((v for _, v in matches), key=lambda v: (len(v.split()), len(v), v))
    if not all(names_match(v, full) for _, v in matches):
        return None
    return earlier.Venue(full, tuple(sorted({q for q, _ in matches})))


def accepted_offers(prefix, offers, cutoff):
    """A unique other venue requires an earlier system offer and a user's uptake."""
    selected = {}
    turns = {t: (i, user, text) for i, (t, user, text) in enumerate(prefix)}
    for q, name in sorted(offers.items(), key=lambda row: (row[0][1], row[0][0])):
        domain, stamp = q
        i, user, line = turns[stamp]
        if user or stamp >= cutoff or not OFFER.search(line) or i+1 >= len(prefix):
            continue
        t, asker, message = prefix[i+1]
        if not asker or t >= cutoff or STATION_QUERY.search(message) or TAXI_BOOK.search(message):
            continue
        message = canonical(message)
        if REJECT.search(message):
            continue
        if ACCEPT.search(message) or FOLLOWUP.search(message) or pair.witness.route.names.mentions(message, name):
            selected[domain] = earlier.Venue(name, (q,))
    return selected


def apply(event, original, fragment, lines, fields, offers, accepted, *, infer):
    if fragment is None:
        return original
    origin = origin_witness(fragment, original, event, offers, fields, lines)
    if origin is None:
        return original
    baseline = pair.observe(original, event)
    direct = pair.candidates(event, original, 3, origin, lines, False, offers)
    chosen = next((p for p in direct if pair.observe(p, event)[4] == baseline[4]), original)
    if not infer:
        return chosen
    kind = origin.addresses[0][0]
    others = [v for d, v in accepted.items() if d != kind and not pair.witness.same_name(origin.surface, v.surface)]
    if len(others) != 1:
        return chosen
    end, = others
    target = original.world.plan[4]
    if baseline[4] not in NULLS and not pair.witness.same_name(baseline[4], end.surface):
        if not isinstance(target, tuple) or target[0] != kind:
            return chosen
    request = earlier.Route(fragment.stamp, origin, end, True)
    result = pair.apply(event, chosen, request, lines, same_values=False, offers=offers)
    assert opening(result.world) in (None, event.field)
    return result
