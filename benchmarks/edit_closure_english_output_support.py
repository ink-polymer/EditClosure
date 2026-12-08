"""Check read-switch dominance on states allowed by public dialogue evidence."""

from . import edit_closure_act_route as acts
from . import edit_closure_address_grounding as grounding
from . import edit_closure_route_pair_binding as routes
from . import edit_closure_venue_alias_catalog as aliases
from . import edit_closure_venue_scope as venues
from .edit_closure_entities import canonical


MODES = ('active_venues', 'active_venues_and_route')


def accepted_names(name, slot, catalog):
    observed = canonical(name)
    licensed = aliases.licensed(catalog, slot, observed)
    return frozenset({observed, canonical(licensed)} if licensed else {observed})


def allowed(prefix, fields, extractor, catalog, request):
    """Use accepted venue choices and an explicitly grounded two-ended route."""
    offers = grounding.evidence(prefix, fields, extractor)
    scoped, _ = venues.scopes(prefix, fields, offers)
    confirmed = {slot: accepted_names(item.surface, slot, catalog) for slot, item in scoped.items()}
    endpoint_constraints = confirmed.copy()
    lines = {stamp: canonical(text) for stamp, _, text in prefix}
    explicit = routes.evidence(prefix, fields, lines, extractor)
    if explicit is not None:
        targets = (explicit.origin.surface, explicit.destination.surface)
        endpoint_constraints.update({i: accepted_names(name, i, catalog) for i, name in enumerate(targets, 3)})
    elif request is not None and all(acts.exact_witnesses(request, fields, lines)):
        endpoint_constraints.update({i: accepted_names(name, i, catalog) for i, name in enumerate(request[1], 3)})
    return dict(zip(MODES, (confirmed, endpoint_constraints), strict=True))


def compatible(state, restrictions):
    return all(canonical(state[slot]) in names for slot, names in restrictions.items())


def compare(original, alternative, restrictions):
    """A nonnegative gain for every supported rendering protects any accepted subset."""
    possible = original.uniform_states.keys() | alternative.uniform_states.keys()
    deltas = {state: alternative.uniform_mass(state)-original.uniform_mass(state)
              for state in possible if compatible(state, restrictions)}
    return bool(deltas) and min(deltas.values()) >= 0 and max(deltas.values()) > 0, deltas
