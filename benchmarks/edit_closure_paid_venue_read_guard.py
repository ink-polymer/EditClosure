"""Retain a paid venue value when the public name may describe the same entity."""

from functools import lru_cache

from . import edit_closure_paid_venue_confirmation as confirmation
from .edit_closure_endpoint_alias import EndpointEdits
from .edit_closure_venue_alias_catalog import related


def parts(name, role):
    words = name.split()
    for i, word in enumerate(words):
        if word in confirmation.TYPE_WORDS[role]:
            return words[:i], words[i+1:]
    return [], []


@lru_cache(maxsize=16384)
def protect(observed, proposed, role):
    """Treat compatible spellings and overlapping location qualifiers as a veto."""
    if not observed or not proposed:
        return False
    if related(observed, proposed):
        return True
    brand, location = parts(observed, role)
    other_brand, other_location = parts(proposed, role)
    if not brand or not other_brand:
        return False
    short, long = sorted((location, other_location), key=len)
    if len(short) >= 2 and short == long[:len(short)]:
        return True
    if brand[0] != other_brand[0]:
        return False
    observed_pairs = set(zip(location, location[1:]))
    return not observed_pairs.isdisjoint(zip(other_location, other_location[1:]))


class Edits(confirmation.Edits):
    def apply(self, event, response, plan):
        proof = self.confirmations.get(event.field)
        if proof is not None and protect(response, proof.name, event.field[0]):
            return plan
        return super().apply(event, response, plan)


class Candidate(confirmation.Candidate):
    def prepare(self, frame, prefix, section, messages, seed, models):
        address, edits = super().prepare(frame, prefix, section, messages, seed, models)
        return address, EndpointEdits(edits.parent, Edits(edits.aliases.confirmations))
