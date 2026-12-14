"""Compose frozen property and restaurant repairs on disjoint SGD services."""

from dataclasses import replace

from benchmarks.replays import replay_source
from experiments.io import sha
from . import edit_closure_sgd_booking_quantities as closure
from . import edit_closure_sgd_property_amenities as property_amenity
from . import edit_closure_sgd_public_receipt_route as route
from . import edit_closure_sgd_restaurant_price as restaurant_price
from .edit_closure_holdout_intake import read


MODE = 'restaurant_property'
BOOKING_REFERENCE = 'booking_quantities_reference'
FIXED_READ = 'restaurant_property_fixed_read'
CONTROLS = (BOOKING_REFERENCE, FIXED_READ)
PRICE_SELECTION = 'extended_override_route'
PROPERTY_SELECTION = 'search_and_query'


def identities(campaign, booking_freeze, margin):
    price_path = campaign/'sgd-restaurant-price-override'/'freeze.json'
    property_path = campaign/'sgd-property-amenity'/'freeze.json'
    property_parent = campaign/'sgd-property-update'/'freeze.json'
    price, amenity, prior = (read(p) for p in (price_path, property_path, property_parent))
    if (price['source'] != sha(replay_source(campaign/'sgd_restaurant_price_override.py'))
            or price['policy'] != sha(restaurant_price.__file__) or price['route'] != sha(route.__file__)
            or price['parent'] != booking_freeze or price['read_budget'] != 1 or price['margin'] != margin
            or price['selected'] != PRICE_SELECTION or PRICE_SELECTION not in price['admitted']):
        raise ValueError('The training-selected SGD restaurant policy changed')
    if (amenity['source'] != sha(replay_source(campaign/'sgd_property_amenity_replay.py'))
            or amenity['policy'] != sha(property_amenity.__file__) or amenity['read_budget'] != 1
            or amenity['parent'] != sha(property_parent) or prior['base'] != booking_freeze
            or amenity['selected'] != PROPERTY_SELECTION or PROPERTY_SELECTION not in amenity['admitted']):
        raise ValueError('The training-selected SGD property policy changed')
    return {'implementation': sha(__file__), 'restaurant': sha(price_path), 'property': sha(property_path),
            'property_parent': sha(property_parent), 'read_budget': 1, 'margin': margin,
            'sources': {m.__name__: sha(m.__file__) for m in
                        (restaurant_price, property_amenity, property_amenity.routing, property_amenity.generic,
                         route, closure, closure.unread)}}


def apply(dialogue, turn, posterior, grid, history, before, current, protected, incumbent, margin):
    if dialogue.service.startswith('Homes_'):
        evidence = property_amenity.evidence(dialogue, turn)
        if any(evidence):
            return property_amenity.responses(dialogue.domains, grid, history, before, current, protected,
                                              incumbent, evidence, turn, margin)[PROPERTY_SELECTION]
    elif dialogue.service.startswith('Restaurants_'):
        claims = restaurant_price.proposals(dialogue, turn, posterior)['logged_with_affordability']
        if claims:
            edit, = claims
            edit = replace(edit, prior=tuple(range(len(dialogue.domains[edit.slot]))))
            tables = [closure.apply(a, b, grid, paid, protected, (edit,))
                      for a, b, (paid, _) in zip(before, current, history, strict=True)]
            selected = incumbent
            if (history[incumbent][0] == edit.slot and edit.value >= 2
                    and protected.get(edit.slot, edit.value) == edit.value):
                receipts = {tuple(q): edit.value for q in history if q[0] == edit.slot and q[1] > edit.stamp}
                selected = route.choose(tables, grid, history, incumbent, {edit.slot: edit.value}, receipts,
                                        margin)['uniform_and_rotation']
            return tables, selected
    return current, incumbent
