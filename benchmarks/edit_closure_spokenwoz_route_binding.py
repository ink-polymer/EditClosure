"""Recover joint route options from public utterances and one symbolic paid field."""

from dataclasses import dataclass
from itertools import product
import re

from .benchmark_edit_closure_spokenwoz_guard import place
from .edit_closure_entities import TAXI, canonical
from .edit_closure_route_recovery import CORRECTION, ENDPOINT


CUES = (
    re.compile(r'\b(?:from|leav(?:e|ing)|pick(?:up| (?:me|us) up)(?: at)?)\b', re.I),
    re.compile(r'\b(?:to|reach|arriv(?:e|ing) at|drop(?:off| (?:me|us) off)(?: at)?)\b', re.I),
)
END = re.compile(r'\b(?:at\s+(?=\d|the tim(?:e|ing)\b|[a-z]+\s+past\b|quarter\b)|'
                 r'and\s+(?:i|you|the|then|arrive|take)\b|just in time\b|for\s+you\b)', re.I)
TWO_PLACES = re.compile(r'\b(?:both (?:of )?(?:those |the )?(?:places|locations)|(?:two|2) (?:places|locations))\b', re.I)
CAPTURE = {'hotel': 0, 'guest house': 0, 'guesthouse': 0, 'restaurant': 1,
           'attraction': 2, 'museum': 2, 'park': 2, 'college': 2}
SYSTEM_ROUTE = re.compile(r'\b(?:reach|arrive|arriving|pick|pickup|drive|driver|drop|take you)\b', re.I)
SKIP = re.compile(r'^(?:these|those|any|my|our|between|make|know|avoid|be|get|see|go|visit|commute|travel|arrive|the time)\b')
CAP = 6


@dataclass(frozen=True)
class Fact:
    stamp: int
    user: bool
    token: str
    domain: int | None
    paired: bool


def endpoint(text, catalog):
    cropped = END.split(text, maxsplit=1)[0]
    name = place(cropped)
    if name is None:
        # A bare typed venue is a request for contextual resolution.
        bare = canonical(cropped.split('.')[0].split(',')[0])
        return (bare, CAPTURE[bare]) if bare in CAPTURE else None
    if name.endswith((' at', ' to', ' from')):
        name = name.rsplit(' ', 1)[0]
    if name in CAPTURE:
        return name, CAPTURE[name]
    for label, domain in CAPTURE.items():
        if name.startswith(label+' ') and name[len(label)+1:] in catalog:
            return name[len(label)+1:], None
    if name not in catalog and (len(name.split()) < 2 or SKIP.search(name)):
        return None
    return name, None


def extract(prefix, catalog):
    """Use the latest taxi request and its visible, role-marked continuations."""
    observed = [[], []]
    began, latest_typed_pair = None, None
    for stamp, user, line in prefix:
        taxi = bool(TAXI.search(line))
        if user and not taxi and not (began is not None and CORRECTION.search(line) and ENDPOINT.search(line)):
            continue
        if not user and (began is None or not (taxi or SYSTEM_ROUTE.search(line))):
            continue
        markers = sorted((m.start(), m.end(), role) for role, regex in enumerate(CUES) for m in regex.finditer(line))
        proposed = [None, None]
        for i, (_, end, role) in enumerate(markers):
            right = markers[i+1][0] if i+1 < len(markers) else len(line)
            item = endpoint(line[end:right], catalog)
            if item is not None:
                proposed[role] = item
        if user and taxi:
            if began is None:
                began = stamp
            if any(proposed) or TWO_PLACES.search(line):
                observed = [[], []]
                latest_typed_pair = stamp if TWO_PLACES.search(line) else None
        if user and not taxi:
            for _, _, role in markers:
                observed[role] = []
        paired = all(proposed)
        for role, fact in enumerate(proposed):
            if fact is not None:
                observed[role].append(Fact(stamp, user, *fact, paired))
    return tuple(tuple(facts[-CAP:]) for facts in observed), latest_typed_pair


def candidates(prefix, options, fields, public, paid, catalog):
    """Produce endpoint atoms without looking up any hidden history."""
    facts, typed_pair = extract(prefix, catalog)
    pending = []
    for role in range(2):
        choices = {}
        for f in reversed(facts[role]):
            if f.domain is None:
                choices.setdefault(f.token, f)
                continue
            at = [h for h in fields if h[0] == f.domain and h[1] < f.stamp]
            names = {v for h in at for v in public[h].text_mentions}
            if paid in at:
                choices.setdefault(paid, f)
            named = sorted(names, key=lambda v: (-options[f.domain].get(v, 0.), v))
            for v in named[:2]:
                if v:
                    choices.setdefault(v, f)
        pending.append(dict(list(choices.items())[:CAP]))
    if typed_pair is not None and not all(pending):
        relevant = [h for h in fields if h[1] < typed_pair and public[h].text_mentions]
        domains = {q[0] for q in relevant}
        if len(domains) == 2:
            for domain in sorted(domains):
                f = Fact(typed_pair, True, '', domain, False)
                at = max(h for h in relevant if h[0] == domain)
                choices = sorted(set(public[at].text_mentions), key=lambda v: (-options[domain].get(v, 0.), v))
                for role in range(2):
                    if paid[0] == domain and paid[1] < typed_pair:
                        pending[role].setdefault(paid, f)
                    for v in choices[:1]:
                        pending[role].setdefault(v, f)
    return tuple(pending)


def recombine(plan, admitted, q, returned, resolve):
    """Retain venue values and bind all added COPY atoms to the single read."""
    states = {}
    incumbent = resolve(plan, {q: returned})
    states[incumbent] = (plan, tuple(choices.get(v) or choices.get(name)
                                     for choices, v, name in zip(admitted, plan[3:], incumbent[3:], strict=True)))
    if not any(incumbent):
        return tuple(states.values())
    options = [{plan[i]: None, **choices} for i, choices in enumerate(admitted, 3)]
    for a, b in product(*[choices.items() for choices in options]):
        atoms, evidence = (a[0], b[0]), (a[1], b[1])
        replacements = plan[:3]+atoms
        state = resolve(replacements, {q: returned})
        if state[3] and state[3] == state[4]:
            continue
        prior = states.get(state)
        # Keep the incumbent as row zero. For other literal/COPY collisions,
        # retain a binding that carries its paid provenance.
        if prior is None or state != incumbent and sum(v == q for v in atoms) > sum(v == q for v in prior[0][3:]):
            states[state] = replacements, evidence
    return tuple(states.values())
