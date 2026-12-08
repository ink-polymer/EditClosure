"""Keep plausible alternative spellings in the switch certificate's support."""

from dataclasses import replace

from .edit_closure_address_grounding import content, names
from .edit_closure_english_read_certificate import certify
from .edit_closure_entities import NULLS, canonical
from .edit_closure_venue_alias_catalog import GENERIC, related


SUFFIX_WORDS = frozenset({'hotel', 'inn', 'restaurant', 'park', 'mall', 'center', 'centre', 'beijing', 'china'})
MODES = ('protect_aliases', 'protect_public_venues', 'protect_alternative_replies')


def plausible_alias(left, right):
    if left in NULLS or right in NULLS or left == right:
        return False
    short, long = sorted((content(left), content(right)), key=len)
    if len(short) >= 2 and set(short) - GENERIC and long[:len(short)] == short:
        if set(long[len(short):]) <= SUFFIX_WORDS:
            return True
    return related(left, right)


def broaden(restrictions, states, prefix, *, protect_public_venues=False):
    """Add uncertainty without accepting a new display value or reading a log."""
    lines = tuple(canonical(text) for _, _, text in prefix) if protect_public_venues else ()
    possible = {slot: {canonical(state[slot]) for state in states} - NULLS for slot in restrictions}
    return {slot: values | {value for value in possible[slot] - values
                            if any(plausible_alias(name, value) for name in values)
                            or (slot < 3 and any(names.mentions(line, value) for line in lines))}
            for slot, values in restrictions.items()}


def permits_switch(before, after, clean, original, enlarged, alternative_clean):
    """Retest an old positive choice on the larger set without expanding its scope."""
    if original.keys() != enlarged.keys() or any(v - enlarged[slot] for slot, v in original.items()):
        raise ValueError('Alias protection changed or narrowed the original constrained slots')
    return (certify(before, after, clean, original) > 0 and bool(alternative_clean)
            and all(certify(before, replace(after, nominal=reply), clean, enlarged) > 0 for reply in alternative_clean))
