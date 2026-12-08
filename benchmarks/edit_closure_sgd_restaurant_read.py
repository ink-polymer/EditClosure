"""Choose a same-request restaurant read while preserving the closed price."""

from dataclasses import replace
import re

import numpy as np

from . import edit_closure_sgd_restaurant_price as price


MODES = ('same_request', 'asserted_price', 'reader_supported_price', 'normalized_asserted_price')
PRICE = 'price_range'
BOOLEAN = {'false', 'true'}
MODERATE = re.compile(r'\b(?:(?:intermediate(?:ly)?|reasonably|mid[ -]range)[ -]priced|'
                      r'(?:intermediate|mid[ -]range) price range)\b')
LOW = re.compile(r'\blow[ -]cost\b')
KEEP = re.compile(r'\bkeep it (?=(?:moderately priced|cheap)\b)')


def canonical_budget(dialogue, turn):
    turns = []
    for step in dialogue.turns[:turn+1]:
        user = price.preference.normalize(step.user)
        user = LOW.sub('cheap', MODERATE.sub('moderately priced', user))
        turns.append(replace(step, user=KEEP.sub('make it ', user)))
    return replace(dialogue, turns=tuple(turns))


def choose(dialogue, prefix, menu, grid, tables, incumbent, mode):
    paid, stamp = menu[incumbent]
    if not dialogue.service.startswith('Restaurants_') or dialogue.slots[paid] != PRICE:
        return incumbent
    options = [q for q, (i, t) in enumerate(menu)
               if t == stamp and set(dialogue.domains[i][2:]) == BOOLEAN]
    if not options:
        return incumbent
    if mode == 'same_request':
        return options[0]

    if mode in ('asserted_price', 'normalized_asserted_price'):
        if mode == 'normalized_asserted_price':
            dialogue = canonical_budget(dialogue, prefix.turn)
        evidence = price.proposals(dialogue, prefix.turn, prefix.posterior)['logged_core']
        if not evidence or evidence[0].stamp >= stamp:
            return incumbent
        value = evidence[0].value
    else:
        posterior = prefix.posterior[paid]
        value = int(np.argmax(posterior))
        if value < 2 or np.count_nonzero(posterior == posterior[value]) != 1:
            return incumbent
    if value < 2 or value-2 >= len(tables[incumbent]):
        return incumbent

    incumbent_at_price = grid[tables[incumbent][value-2]]
    for q in options:
        i = menu[q][0]
        boolean_value = incumbent_at_price[i]
        responses = grid[tables[q]]
        if (2 <= boolean_value < len(responses)+2 and np.all(responses[:, paid] == value)
                and np.array_equal(responses[boolean_value-2], incumbent_at_price)):
            return q
    return incumbent
