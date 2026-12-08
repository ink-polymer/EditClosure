"""Public two-offer scopes for resolving the partner of a comparison reference."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations

from . import edit_closure_frames_grounded_request as language
from . import edit_closure_frames_repair as repair


def comparison_positions(pub):
    return tuple(i for i, link in enumerate(pub.links) if link.action == 'request_compare')


def named_owners(pub):
    # Several frames can contain the same phrase. A spelling match uniquely
    # identifies an owner only if all entries at that mention name the same one.
    spans = defaultdict(set)
    for owner in pub.frames:
        for slot, values in pub.bank.get(owner, {}).items():
            if slot not in language.ENTITIES:
                continue
            for value in values:
                for offset, role, spelling in language.lexical_spans(slot, value, pub.text):
                    if role != 'rejected' and spelling == 'exact':
                        spans[offset].add(owner)
    return {next(iter(owners)) for owners in spans.values() if len(owners) == 1}


def candidate_scope(pub, wizard):
    if len(comparison_positions(pub)) != 2:
        return (), ()
    frames = set(pub.frames)
    writes = set(repair.offer_groups(wizard)[0]) & frames if wizard else set()
    witnesses = {name: tuple(sorted(owners)) for name, owners in (
        ('two_legal', frames), ('last_offer_writes', writes), ('two_named', named_owners(pub)))
        if len(owners) == 2}
    scopes = set(witnesses.values())
    return (scopes.pop() if len(scopes) == 1 else ()), tuple(witnesses)


@dataclass(frozen=True)
class Field:
    owners: tuple
    values: tuple

    def column(self, report):
        matches = [bool(vals.intersection(report)) for vals in self.values]
        return 1 + matches.index(True) if sum(matches) == 1 else 0


def witness_fields(pub, owners, writes):
    if not owners:
        return {}
    legal = set(pub.menu)
    result = {}
    for slot in sorted({s for f, s in legal if f in owners}):
        profiles = [pub.bank.get(f, {}).get(slot, ()) for f in owners]
        # The most recent tagged write to each historical record overrides its
        # resident shadow. Read only publicly recorded, completed writes.
        for event in writes.get(slot, ()):
            if event.turn >= pub.key[1]:
                raise ValueError("A comparison witness must predate the request")
            if event.destination in owners and event.value:
                profiles[owners.index(event.destination)] = event.value
        left, right = (frozenset(v) for v in profiles)
        if not left - right or not right - left:
            continue
        for owner in owners:
            if (owner, slot) in legal:
                result[owner, slot] = Field(owners, (left - right, right - left))
    return result


def paired_oracle(current, truth, owners):
    """Upper bounds for correct repairs to the pair when native outputs are frozen elsewhere."""
    if not owners:
        return 0, 0
    initial = sum(bool(y) and x == y for x, y in zip(current, truth, strict=True))
    options = list(permutations(owners))
    # The partner is assigned only when the other prediction is already a correct
    # member of the pair. Joint may repair both with any perfect set/order cue.
    partner = [perm for perm in options if any(x == y == z for x, y, z in
                                                zip(current, truth, perm, strict=True))]
    def gain(orders):
        return max([0] + [sum(bool(y) and p == y for p, y in zip(v, truth, strict=True))
                          - initial for v in orders])
    return gain(partner), gain(options)
