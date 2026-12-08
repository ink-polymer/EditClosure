"""Distinguish a pet requirement for the next listing from a listing inquiry."""

import re

from .edit_closure_sgd_boolean_evidence import CLAUSES, assertions, concepts
from .edit_closure_sgd_boolean_requests import REJECT
from .edit_closure_sgd_preference_scope import normalize
from .edit_closure_sgd_unread_commitment import Edit


OTHER_SEARCH = re.compile(
    r"^(?:(?:is|are) (?:there|they) (?:anywhere|anything|somewhere) else|"
    r"what else (?:is available|do you have|have you got)|"
    r"show me (?:some )?other (?:places|listings|properties|apartments)|"
    r"(?:can|could|would) you (?:please )?(?:find|show me|look for) "
    r"(?:another (?:listing|property|apartment|place)|"
    r"other (?:listings|properties|apartments|places)))$"
)
PERSONAL_PET = re.compile(
    r"^(?:can|could|may) (?:i|we) bring (?:a|my|our|the) (?:pet|dog|cat)\?$"
)
CURRENT_LISTING = re.compile(r"\b(?:this|that|the current) (?:listing|apartment|property|place)\b")


def proposals(dialogue, turn, history):
    """Compile a current-turn blank fill before any historical reply is available."""
    if not dialogue.service.startswith('Homes_') or 'pets_allowed' not in dialogue.slots:
        return (), ()
    slot = dialogue.slots.index('pets_allowed')
    domain = dialogue.domains[slot]
    if (set(domain[2:]) != {'true', 'false'} or any(i == slot for i, _ in history)
            or any('pets_allowed' in line.earlier_call for line in dialogue.turns[:turn+1])):
        return (), ()

    user = normalize(dialogue.turns[turn].user)
    if REJECT.search(user) or CURRENT_LISTING.search(user) or assertions(user, concepts(dialogue)).get(slot) is False:
        return (), ()
    alternate, direct, scoped = False, False, False
    for sentence in CLAUSES.findall(user):
        clause = sentence.strip()
        if PERSONAL_PET.fullmatch(clause):
            direct = True
            scoped |= alternate
        alternate |= bool(OTHER_SEARCH.fullmatch(clause.rstrip('.!?')))
    if scoped:
        edit = Edit(slot, domain.index('true'), (0,), 'pet_requirement_for_next_listing', turn)
        return (edit,), (edit,)
    if direct:
        return (Edit(slot, domain.index('true'), (0,), 'personal_pet_question', turn),), ()
    return (), ()
