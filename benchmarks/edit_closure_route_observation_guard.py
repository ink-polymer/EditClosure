"""Conserve independently witnessed names when replanning a paid route endpoint."""

from . import edit_closure_route_names as names
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import canonical
from .edit_closure_open_replan import materialize


METHODS = ('witnessed_display', 'protect_read_variant', 'combined')
GENERIC = frozenset('new old north south east west of the in and hotel inn restaurant park mall center centre'.split())


def name_witness(lines, observed):
    """A later explicit rejection cancels an earlier positive name witness."""
    recent = next((line for line in reversed(tuple(lines.values()))
                   if names.prior.text.witness.contains(line, observed)), '')
    return names.mentions(recent, observed)


def share_name_anchors(observed, proposed):
    """Abstain when two names share a brand and a separate location phrase."""
    a, b = observed.split(), proposed.split()
    if a == b or min(len(a), len(b)) < 5 or a[:2] != b[:2] or any(word in GENERIC for word in a[:2]):
        return False
    digits = lambda words: sorted(w for w in words if any(c.isdigit() for c in w))
    if digits(a) != digits(b):
        return False
    left = {tuple(a[i:i + 3]) for i in range(2, len(a) - 2)}
    right = {tuple(b[i:i + 3]) for i in range(2, len(b) - 2)}
    return any(len(set(phrase) - GENERIC) >= 2 for phrase in left & right)


def display_guard(previous, inherited, lines):
    """Remove new display rewrites while preserving the exact internal plan."""
    keep = tuple(edit for edit in previous.renderings if edit in inherited.renderings or not name_witness(lines, edit[1]))
    return previous if keep == previous.renderings else AliasedWorld(previous.world, keep)


def read_guard(event, previous, safe, role, request, addresses, lines):
    """Protect the paid venue when an inferred write may replace a spelling variant."""
    if role is None or previous.renderings:
        return previous
    slot = 3 + role
    if previous.world.plan[slot] != event.field or not share_name_anchors(event.response, request[1][role]):
        return previous
    domain = event.field[0]
    prior_value = materialize(safe, event.field, event.response)[domain]
    current = materialize(previous.world, event.field, event.response)[domain]
    if prior_value != event.response or current != request[1][role]:
        return previous
    # Weak evidence may preserve an observation. It cannot introduce a new COPY address.
    return names.grounded_venue(event, AliasedWorld(safe, ()), request, addresses, lines)


def paid_alternative(row, control, request, addresses, prefix, lines):
    paired = names.route.replan(row, control, request, addresses, 'both_witnessed')
    paired = names.specific_route(row, control, paired, addresses, lines)
    safe = names.route.infer_paid(row, paired, request, addresses, prefix)
    joint = names.route.infer_paid(row, paired, request, addresses, prefix, joint=True)
    roles = [i for i in (0, 1) if joint.plan[3 + i] == row.field and safe.plan[3 + i] != row.field]
    if len(roles) > 1:
        raise ValueError('A paid inference has more than one eligible route role')
    return safe, roles[0] if roles else None


def cases(row, control, request, addresses, prefix):
    lines = {t: canonical(text) for t, _, text in prefix}
    safe, role = paid_alternative(row, control, request, addresses, prefix, lines)
    for case, _, inherited, _, _, previous in names.cases(row, control, request, addresses, prefix):
        display = display_guard(previous, inherited, lines)
        if role is not None and previous.world.plan[3 + role] == row.field:
            handled = set()
            alternatives = frozenset(case.alternatives)
            for observation in dict.fromkeys((*case.alternatives, case.clean)):
                if observation is None or not share_name_anchors(observation, request[1][role]):
                    continue
                event = names.prior.paid.subcase(case, observation, alternatives)
                guarded = read_guard(event, previous, safe, role, request, addresses, lines)
                if guarded != previous:
                    yield event, previous, display, guarded, guarded
                    handled.add(observation)
            case = names.residual(case, handled)
        if case.weight:
            yield case, previous, display, previous, display
