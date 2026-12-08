"""Rebind a static taxi endpoint to a publicly grounded historical address."""

from itertools import product

from .benchmark_edit_closure_venue_followup import prior
from .edit_closure_entities import NULLS, canonical
from .edit_closure_open_venue_followup import venue_types
from .edit_closure_venue_evidence import OFFER


public = prior.public
ARMS = ('exact_literal', 'closed_literal', 'typed_rebind', 'open_literal')
ALIAS, EXACT, SHARED, OPEN_ALIAS = 1, 2, 4, 8


def history_evidence(prefix, fields, paid, turn, extractor):
    lines = {t: (user, line) for t, user, line in prefix if t < turn}
    resolved = {}
    for field in fields:
        domain, stamp = field
        if field != paid and 0 <= domain < 3 and stamp in lines:
            user, line = lines[stamp]
            text = canonical(line)
            typed = prior.previous.typed_mentions(extractor, line)[domain]
            offered = set()
            if not user and OFFER.search(line):
                offered = {name for name, *_ in extractor.mentions(line)
                           if venue_types(name) == {domain} and prior.history.positive_mention(text, name)}
            resolved[field] = text, typed, offered
    return resolved


def endpoint_proofs(bindings, row, witness):
    """Collect exact-text, spelling, and matching-venue proofs by address."""
    values = public.output_function(bindings, row)
    proofs = []
    for slot in (3, 4):
        name, other = values[slot], values[7 - slot]
        candidates = {}
        if name is not None and name not in NULLS:
            for address, (text, typed, offered) in witness.items():
                if other and prior.text.witness.contains(text, other):
                    continue
                if prior.history.positive_mention(text, name):
                    candidates[address] = EXACT
                    continue
                alternatives = {t for t in typed if t.replace(' ', '') == name.replace(' ', '')
                                or prior.alias.near_alias(t, name)}
                if len(alternatives) == 1:
                    candidates[address] = ALIAS
                if venue_types(name) == {address[0]} and len({t for t in offered if prior.alias.near_alias(t, name)}) == 1:
                    candidates[address] = candidates.get(address, 0) | OPEN_ALIAS
            for i, (address, value) in enumerate(bindings[:3]):
                if (values[i] == name == value and address in witness and address[0] == i):
                    candidates[address] = candidates.get(address, 0) | SHARED
        proofs.append(candidates)
    return tuple(proofs)


def selected_address(options, atom, name, extractor, arm):
    if not options or (isinstance(atom, tuple) and arm != 'typed_rebind'):
        return None
    if arm == 'open_literal':
        closed = selected_address(options, atom, name, extractor, 'closed_literal')
        if closed is not None:
            return closed
    mask = {'exact_literal': EXACT, 'closed_literal': ALIAS | EXACT | SHARED, 'typed_rebind': ALIAS | EXACT | SHARED,
            'open_literal': ALIAS | EXACT | SHARED | OPEN_ALIAS}[arm]
    eligible = {h: rank for h, rank in options.items() if rank & mask}
    if not eligible:
        return None
    current = atom[0] if isinstance(atom, tuple) else -1
    domains = {h[0] for h in eligible}
    if current in domains:
        return None
    if arm == 'typed_rebind':
        known = {i for i, group in enumerate(extractor.venue_counts) if name in group}
        strongest = {h[0] for h, rank in eligible.items() if rank & SHARED}
        trusted = known or strongest
        if len(trusted) == 1:
            eligible = {h: rank for h, rank in eligible.items() if h[0] in trusted}
        elif current >= 0:
            return None
    if len({h[0] for h in eligible}) != 1:
        return None
    return max(eligible, key=lambda h: (eligible[h] & (ALIAS | EXACT | SHARED), h[1]))


def compatible(row, bindings, proposals):
    """Return legal closed worlds that preserve all five output functions."""
    frozen = public.output_function(bindings, row)
    endpoints = bindings[3:]
    pools = []
    for i, choices in enumerate(proposals):
        name = frozen[3 + i]
        if name is None and choices:
            raise ValueError('Cannot rebind an endpoint that depends on the single read')
        if any(h == row.field for h in choices):
            raise ValueError('Cannot rebind the single read address')
        pools.append((endpoints[i], *((h, name) for h in choices if h != endpoints[i][0])))
    for first, second in product(*pools):
        candidate = (*bindings[:3], first, second)
        updated = public.closed(row, candidate)
        if updated is None:
            continue
        if public.output_function(candidate, row) != frozen:
            raise ValueError('Source repair changed a symbolic output function')
        changed = int(first != endpoints[0]) + int(second != endpoints[1])
        yield updated, changed
