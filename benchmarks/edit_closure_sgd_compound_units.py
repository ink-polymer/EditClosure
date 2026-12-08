"""Use explicit building-unit compounds as an additional numeric witness."""

from dataclasses import replace

from .edit_closure_sgd_numeric_grounding import numeric_evidence, protects


COMPOUNDS = {'number_of_beds': 'bedrooms', 'number_of_baths': 'bathrooms'}


def evidence(dialogue, turn, ordinary):
    projected = tuple(f'{name}_{COMPOUNDS[name]}' if name in COMPOUNDS else name for name in dialogue.slots)
    if projected == dialogue.slots:
        return ordinary
    return numeric_evidence(replace(dialogue, slots=projected), turn)


def select(states, frozen, proposed, declared):
    return frozen if protects(states, frozen, proposed, declared) else proposed
