"""Repair a shared read assignment when a public venue prior corroborates its address."""

from .edit_closure_act_alias_guard import alias
from .edit_closure_address_grounding import evidence
from .edit_closure_entities import NULLS
from .edit_closure_paid_consensus import correct
from .edit_closure_venue_evidence import score


def proposals(prefix, fields, paid, extractor, models):
    """Intersect an address-local name with a frozen, prefix-wide venue ranking."""
    grounded = evidence(prefix, tuple(q for q in fields if q[1] == paid[1]), extractor)
    local = grounded.get(paid)
    if local is None or any(q != paid and v == local for q, v in grounded.items()):
        return None, None
    ranked = score(extractor, models, prefix, depth=1)[paid[0]][0].name
    return local, local if ranked == local else None


def apply(event, plan, candidate, lines):
    if candidate is None or candidate in NULLS or alias(event.response, candidate):
        return plan
    return correct(event, plan, candidate, lines)
