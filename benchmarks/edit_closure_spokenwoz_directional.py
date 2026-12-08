"""Apply public directional evidence to a closed, single-read route plan."""

import re

from .edit_closure_route_recovery import CORRECTION, ENDPOINT
from .edit_closure_spokenwoz_route_binding import extract


COMMITMENT = re.compile(r"\b(?:book(?:ed|ing)?|reserved|confirmed|arrive|reach|take you|pick you up)\b", re.I)
CANCELLATION = re.compile(r"\b(?:cancel|no longer|do not need|don't need|do not want|don't want)\b", re.I)


def role_facts(prefix, catalog):
    """Retain evidence only within the latest non-cancelled route segment."""
    reset = max((stamp for stamp, user, line in prefix if user and CANCELLATION.search(line)
                 and re.search(r'\b(?:taxi|taxis|cab|cabs)\b', line, re.I)), default=-1)
    current = tuple(x for x in prefix if x[0] > reset)
    roles, _ = extract(current, catalog)
    text = {when: line for when, _, line in current}
    # Track user directions separately from concrete system commitments.
    users = tuple(next((v for v in reversed(options) if v.user), None) for options in roles)
    systems = tuple(next((v for v in reversed(options) if not v.user and v.domain is None
                          and COMMITMENT.search(text[v.stamp])), None) for options in roles)
    correction = max((when for when, user, line in current if user and CORRECTION.search(line)
                      and ENDPOINT.search(line)), default=-1)
    systems = tuple(v if v is not None and v.stamp > correction else None for v in systems)
    return users, systems


def resolve_atom(fact, address, returned, public, fields):
    if fact is None:
        return None
    if fact.domain is None:
        return fact.token
    evidence = [h for h in fields if h[0] == fact.domain and h[1] < fact.stamp and public[h].text_mentions]
    if not evidence:
        return None
    latest = max(evidence, key=lambda h: h[1])
    names = set(public[latest].text_mentions)
    if address == latest and returned and returned in names:
        return address
    if len(names) == 1:
        return next(iter(names))
    return None


def proposals(original, incumbent, users, systems, address, returned, public, fields, *, local_anchor=None):
    """Keep the venue state and preserve an empty incumbent for each response."""
    named = tuple(resolve_atom(fact, address, returned, public, fields) for fact in users)
    paired = bool(all(users) and users[0].stamp == users[1].stamp and all(f.paired for f in users))
    confirmed = tuple(resolve_atom(fact, address, returned, public, fields) for fact in systems)
    if not any(incumbent):
        return original, original, original

    def fits(atoms):
        endpoints = tuple(returned if atom == address else (atom or '') for atom in atoms)
        state = (*incumbent[:3], *endpoints)
        return ((not endpoints[0] or endpoints[0] != endpoints[1])
                and (local_anchor is None or sum(a != b for a, b in zip(state, local_anchor, strict=True)) <= 1))

    direct = original[:3]+named if paired and all(named) and fits(named) else original
    edits = tuple(new if new is not None else before for new, before in zip(confirmed, original[3:], strict=True))
    reply = original[:3]+edits if any(confirmed) and fits(edits) else original
    combined = direct if direct != original else reply
    return direct, reply, combined
