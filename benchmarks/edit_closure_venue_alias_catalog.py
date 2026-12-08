"""Learn slot-specific surface normalization from the original CrossWOZ training frames."""

from collections import Counter, defaultdict
from functools import lru_cache

from .edit_closure_act_alias_guard import alias, route
from .edit_closure_entities import NULLS, canonical, release_values


GENERIC = route.guard.GENERIC | {'beijing', 'china', 'branch', 'store', 'shop', 'road', 'street'}


@lru_cache(maxsize=16384)
def tokens(value):
    return frozenset(value.split()) - GENERIC


@lru_cache(maxsize=65536)
def related(surface, target):
    """Keep plausible name variants and distinguish branch numbers."""
    if surface == target:
        return True
    a, b = tokens(surface), tokens(target)
    if len(a & b) < 2 or len(surface.split()) < 2 or len(target.split()) < 2:
        return False
    if {s for s in a if any(c.isdigit() for c in s)} != {s for s in b if any(c.isdigit() for c in s)}:
        return False
    return alias(surface, target) or alias(target, surface) or (min(len(a), len(b)) >= 3 and len(a ^ b) <= 2)


def fit(dialogues, allowed, extractor):
    evidence = defaultdict(set)
    frames = 0
    for dialogue in dialogues:
        key = dialogue['dialogue_id']
        lines, surfaces = {}, set()
        for turn in dialogue['turns']:
            stamp = int(turn['turn_id'])
            text = turn['utterance']
            lines[stamp] = canonical(text)
            surfaces.update(name for name, *_ in extractor.mentions(text) if len(tokens(name)) >= 2)
            if stamp not in allowed[key]:
                continue
            frames += 1
            for slot, choices in enumerate(release_values(turn)):
                targets = choices - NULLS
                if not targets:
                    continue
                for surface in surfaces:
                    matched = tuple(target for target in targets if related(surface, target))
                    if len(matched) == 1 and route.guard.name_witness(lines, surface):
                        evidence[slot, surface, matched[0]].add(key)
    catalog = tuple(defaultdict(list) for _ in range(5))
    for (slot, surface, target), supporters in sorted(evidence.items()):
        catalog[slot][surface].append((target, len(supporters)))
    return tuple(dict(slot) for slot in catalog), frames


def licensed(catalog, slot, surface, *, minimum=2):
    """Use a learned rewrite only for an unambiguous, independently repeated alias."""
    options = catalog[slot].get(surface, ())
    if len(options) != 1:
        return None
    (target, count), = options
    return target if target != surface and count >= minimum else None


def coverage(catalog):
    return [dict(Counter({'surfaces': len(slot), 'edges': sum(len(edges) for edges in slot.values()),
                          'licensed': sum(licensed(catalog, i, surface) is not None for surface in slot)}))
            for i, slot in enumerate(catalog)]
