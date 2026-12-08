"""Separate a revised property search from the earlier logged request."""

from dataclasses import replace
import re

from . import edit_closure_sgd_quantity_receipts as quantity


_ACTION = re.compile(r'^\s*(?:can|could|would) you (?:please )?(?:locate|look up)\b')
_PROPERTY = re.compile(r'\b(?:apartments?|properties|houses?|homes?)\b')
_ROOMS = re.compile(r'\b(?:bed|bath)[ -]*rooms?\b')
_SENTENCE = re.compile(r'[^.!?;]+')


def normalize(user):
    user = quantity.revisions.preference.normalize(user)

    def request(match):
        clause = match.group()
        if _PROPERTY.search(clause) and _ROOMS.search(clause):
            return _ACTION.sub(' i want', clause, count=1)
        return clause

    return _SENTENCE.sub(request, user)


def evidence(dialogue, turn, history):
    if dialogue.service.startswith('Homes_'):
        turns = tuple(replace(line, user=normalize(line.user)) for line in dialogue.turns[:turn+1])
        dialogue = replace(dialogue, turns=turns)
    return quantity.evidence(dialogue, turn, history)
