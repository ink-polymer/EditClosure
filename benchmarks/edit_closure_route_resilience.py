"""Use exact public route evidence to make a one-read plan robust to noise."""

from itertools import product
from dataclasses import replace
import re

from .benchmark_edit_closure_copy_provenance import copy, prior
from .edit_closure_entities import NULLS, canonical
from .edit_closure_route_recovery import PAIR


public = copy.public
ROUTE_ARMS = ('source_only', 'anchored', 'both_witnessed')
ARMS = (*ROUTE_ARMS, 'consensus_source', 'consensus_joint', 'consensus_guarded')
REQUEST_TAIL = re.compile(
    r'\s+(?:and (?:send|text|show) me|to help me (?:check|find)|to (?:check|get))\b'
    r'(?=[^.!?;]*(?:model|license plate|number plate|plate number)\b)', re.I)
TIME_TAIL = re.compile(r'\s+(?:in a moment|for a while)(?=[,.!?;]|$)', re.I)
INITIAL = re.compile(r'(?<=\s)([A-Z])\.(?=\s+(?:Hotel|Inn|Restaurant|Museum)\b)')


def normalized_route(prefix, turn):
    """Normalize a pickup spelling and remove explicit vehicle-information clauses."""
    context = []
    for stamp, user, line in prior.route.taxi_prefix(prefix):
        if user:
            line, changed = prior.route.PICKUP_AT.subn(r'\1 from', line)
            if changed:
                line = prior.route.GO_TO.sub(' to', line, count=1)
            line = INITIAL.sub(r'\1', line)
            tail = REQUEST_TAIL.search(line)
            if tail and PAIR.search(line[:tail.start()]):
                line = line[:tail.start()]
            if PAIR.search(line):
                line = TIME_TAIL.sub('', line)
        context.append((stamp, user, line))
    return prior.directed.witness.request(tuple(context), turn)


def witnesses(request, prefix, fields, paid, turn):
    """Find role-specific earlier text without inspecting the stored field values."""
    if request is None:
        return (), ()
    stamp, names = request
    public_lines = {t: canonical(line) for t, _, line in prefix if t < turn and t <= stamp}
    results = []
    for i, name in enumerate(names):
        other = names[1 - i]
        addresses = []
        for h in fields:
            text = public_lines.get(h[1], '')
            if (h != paid and 0 <= h[0] < 3 and prior.history.positive_mention(text, name)
                    and not prior.text.witness.contains(text, other)):
                addresses.append(h)
        results.append(tuple(sorted(addresses, key=lambda h: -h[1])) if len({h[0] for h in addresses}) == 1 else ())
    return tuple(results)


def replan(row, world, request, addresses, arm):
    """Keep the baseline when a publicly witnessed alternative fails closure."""
    if request is None or not any(addresses):
        return world
    _, names = request
    before = prior.previous.post.bindings(row, world)
    frozen = public.output_function(before, row)
    both = arm == 'both_witnessed' and all(addresses)
    pools = []
    for role, (name, known) in enumerate(zip(names, addresses, strict=True)):
        slot = 3 + role
        atom, old = before[slot]
        same_value = frozen[slot] == name
        same_domain = isinstance(atom, tuple) and any(h[0] == atom[0] for h in known)
        anchored = (frozen[4 - role] == names[1 - role] and frozen[slot] is not None
                    and (old in NULLS or prior.directed.prefix_match(name, old) or prior.directed.prefix_match(old, name)))
        accept = not (same_value and same_domain) and (same_value or both or (arm != 'source_only' and anchored))
        pools.append((before[slot], *((h, name) for h in known if h != row.field and accept)))

    best, edits = world, 0
    for endpoints in product(*pools):
        count = sum(a != b for a, b in zip(before[3:], endpoints, strict=True))
        if count <= edits:
            continue
        bindings = (*before[:3], *endpoints)
        closed = public.closed(row, bindings)
        if closed is None:
            continue
        output = public.output_function(bindings, row)
        if output[:3] != frozen[:3] or (arm == 'source_only' and output != frozen):
            raise ValueError('Route planning changed a protected output function')
        best, edits = closed, count
    return best


def infer_paid(row, world, request, addresses, prefix, *, joint=False):
    """Infer the paid field from exact public agreement without rereading it."""
    if request is None or row.field[1] >= request[0]:
        return world
    domain, stamp = row.field
    if not 0 <= domain < 3:
        return world
    names = request[1]
    lines = {t: canonical(line) for t, _, line in prefix}
    text = lines.get(stamp, '')
    before = prior.previous.post.bindings(row, world)
    frozen = public.output_function(before, row)
    active = [i for i, (atom, _) in enumerate(before) if atom == row.field]
    for i, name in enumerate(names):
        slot = 3 + i
        if (not addresses[1 - i] or before[slot] != (name, name) or row.response == name
                or not prior.history.positive_mention(text, name) or prior.text.witness.contains(text, names[1 - i])):
            continue
        assignments = list(before)
        displaced = any(before[index][1] != name for index in active)
        if displaced:
            if not joint or active != [domain]:
                continue
            previous = frozen[domain]
            if previous is not None and any(prior.history.positive_mention(line, previous) for line in lines.values()):
                continue
            assignments[domain] = row.field, name
        assignments[slot] = row.field, name
        result = public.closed(row, assignments)
        expected = list(frozen)
        if displaced:
            expected[domain] = name
        if result is None or public.output_function(assignments, row) != tuple(expected):
            raise ValueError('Inferred paid binding changed a protected output')
        return result
    return world


def plausible_name(observation, name):
    """Protect an observed spelling with the same words or one added qualifier."""
    if observation == name or observation.replace(' ', '') == name.replace(' ', '') or prior.alias.near_alias(observation, name):
        return True
    short, long = sorted((observation.split(), name.split()), key=len)
    return len(short) >= 4 and len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def observation_classes(row, names):
    """Separate protected observations from the same frozen response class."""
    protected = lambda value: value is not None and any(plausible_name(value, name) for name in names)
    subsets = (tuple(x for x in row.alternatives if not protected(x)), tuple(x for x in row.alternatives if protected(x)))
    category = int(protected(row.clean))
    outcomes = []
    for i, alternatives in enumerate(subsets):
        clean = row.clean if i == category else None
        weight = prior.paid.RATE * len(alternatives) / row.alphabet + (1. - prior.paid.RATE) * (clean is not None)
        if weight:
            outcomes.append((replace(row, alternatives=alternatives, clean=clean, weight=weight), bool(i)))
    if abs(sum(r.weight for r, _ in outcomes) - row.weight) > 1e-12:
        raise ValueError('Read protection changed the response probability')
    return outcomes
