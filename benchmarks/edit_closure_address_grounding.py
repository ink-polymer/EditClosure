"""Re-estimate a shared historical name from the text at its own legal address."""

from collections import defaultdict
import re

from . import edit_closure_paid_spelling as prior
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import NULLS, canonical
from .edit_closure_open_replan import materialize, opening
from .edit_closure_open_spans import TOKENS


choice = prior.consensus.names.prior
names = prior.consensus.names
DOMAIN = {'hotel': 0, 'restaurant': 1, 'attraction': 2, 'scenic spot': 2}
TYPED = re.compile(r'\b(hotel|restaurant|attraction|scenic spot)\s+(?:called|named)\s+([^,;.!?]+)', re.I)
OFFER = re.compile(r'\b(?:recommend(?:\s+(?:you|him|her|them)\s+to(?:\s+go\s+to)?)?|you can (?:go to|visit|stay at)|the name is)\s+([^,;.!?]+)', re.I)
OFFERED = re.compile(r'^\s*([^,;.!?]+?)\s+is recommended\b', re.I)
TAIL = re.compile(r'\s+(?:to you|for you|at no\b|can you\b|could you\b|do you\b|where is\b|which\b).*$', re.I)
BLOCK = frozenset('a an another some and or either one the it this that near around etc with of include includes'.split())
CONNECTORS = frozenset(('a', 'the', 'to', 'in', 'at', 'of', 'for'))


def literal(text):
    text = TAIL.sub('', text).strip()
    tokens = tuple(TOKENS.finditer(text))
    if not 2 <= len(tokens) <= 12 or sum(t.group()[0].isupper() for t in tokens) < 2:
        return None
    parts = tuple(t.group().casefold() for t in tokens)
    if parts[0] in BLOCK - {'the'} or set(parts) & {'and', 'or', 'either', 'etc', 'which', 'include', 'includes'}:
        return None
    return canonical(text[:tokens[-1].end()])


def evidence(prefix, fields, extractor):
    """Use only published text, vocabulary and the original legal address identities."""
    by_time = defaultdict(set)
    for domain, t in fields:
        by_time[t].add(domain)
    output = {}
    for t, user, text in prefix:
        domains = by_time.get(t)
        if not domains:
            continue
        line = canonical(text)
        typed = choice.previous.typed_mentions(extractor, text)
        explicit = {d: set() for d in domains}
        for match in TYPED.finditer(text):
            domain = DOMAIN[match[1].casefold()]
            name = literal(match[2])
            if domain in domains and name and names.mentions(line, name):
                explicit[domain].add(name)
        if not user and len(domains) == 1:
            domain, = domains
            for pattern in (OFFER, OFFERED):
                for match in pattern.finditer(text):
                    name = literal(match[1])
                    if name and names.mentions(line, name):
                        explicit[domain].add(name)
        for domain in domains:
            offerings = set(typed[domain]) | explicit[domain]
            maximal = {v for v in offerings if not any(v != w and names.mentions(w, v) for w in offerings)}
            if len(maximal) == 1:
                name, = maximal
                output[domain, t] = name
    return output


def content(name):
    return tuple(token for token in name.split() if token not in CONNECTORS)


def correct(event, plan, lines, offers, request, *, grounded_venues, protect_alias=True):
    """Change a nonpaid assignment once, propagating to every reference to it."""
    world = plan.world
    before = materialize(world, event.field, event.response)
    addresses = {a for a in world.plan if isinstance(a, tuple) and a != event.field}
    blocked = {i for i, _, _ in plan.renderings}
    updates = {}
    for address in sorted(addresses):
        domain, stamp = address
        slots = [i for i, a in enumerate(world.plan) if a == address]
        if not 0 <= domain < 3 or stamp not in lines or blocked.intersection(slots):
            continue
        old = before[slots[0]]
        if old in NULLS or any(t >= stamp and names.mentions(line, old) for t, line in lines.items()):
            continue
        endpoints = [i for i in slots if i >= 3]
        if endpoints:
            if request is None or stamp > request[0]:
                continue
            witnesses = {request[1][i - 3] for i in endpoints}
            if len(witnesses) != 1:
                continue
            candidate, = witnesses
            if not names.mentions(lines.get(stamp, ''), candidate) or offers.get(address, candidate) != candidate:
                continue
        elif grounded_venues and domain in slots:
            candidate = offers.get(address)
        else:
            continue
        if candidate and (not protect_alias or content(candidate) != content(old)) and candidate != old and prior.consensus.previous.name_witness(lines, candidate):
            updates[address] = candidate
    if not updates:
        return plan
    bindings = [(a, updates.get(a, v)) for a, v in zip(world.plan, before, strict=True)]
    updated = names.public.closed(event, bindings)
    if updated is None or updated.plan != world.plan or opening(updated) != opening(world):
        return plan
    rebuilt = AliasedWorld(updated, plan.renderings)
    expected = tuple(updates.get(a, v) for a, v in zip(world.plan, plan.render(before), strict=True))
    if rebuilt.render(materialize(updated, event.field, event.response)) != expected:
        raise ValueError('An address repair changed more than its shared assignment')
    return rebuilt


def rebind_route(event, plan, request, lines, legal):
    """Reuse an already grounded same-type venue address for a directed endpoint."""
    if request is None or plan.renderings:
        return plan
    stamp, goals = request
    world = plan.world
    before = materialize(world, event.field, event.response)
    if goals[0] == goals[1]:
        return plan
    for role, name in enumerate(goals):
        slot = 3 + role
        old = world.plan[slot]
        if not isinstance(old, tuple) or old == event.field or before[slot] == name or before[4 - role] != goals[1 - role]:
            continue
        domain = old[0]
        if not 0 <= domain < 3:
            continue
        address = world.plan[domain]
        if (not isinstance(address, tuple) or address not in legal or address[0] != domain or address == event.field
                or address == old or not old[1] < address[1] <= stamp or before[domain] != name
                or not names.mentions(lines.get(address[1], ''), name)
                or names.mentions(lines.get(address[1], ''), goals[1 - role])
                or any(t > stamp and names.mentions(line, before[slot]) for t, line in lines.items())):
            continue
        bindings = list(zip(world.plan, before, strict=True))
        bindings[slot] = address, name
        revised = names.public.closed(event, bindings)
        if revised is None or opening(revised) != opening(world):
            continue
        after = materialize(revised, event.field, event.response)
        if after != (*before[:slot], name, *before[slot + 1:]) or names.public.source_signature(revised) != names.public.source_signature(world):
            raise ValueError('A same-category rebind changed another output or source')
        return AliasedWorld(revised, ())
    return plan
