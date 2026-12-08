"""Clear an unsupported amenity or a cabin copied from an offer inquiry."""

from . import edit_closure_sgd_boolean_evidence as boolean
from . import edit_closure_sgd_cabin_inquiry as cabin
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('unmentioned_amenity', 'quoted_cabin', 'both')
AMENITIES = frozenset(('smoking_allowed', 'pets_welcome', 'pets_allowed', 'has_wifi', 'has_garage',
                      'in_unit_laundry', 'has_laundry_service', 'furnished'))
ALIASES = {
    'smoking_allowed': ('smoker', 'smokers', 'cigarette', 'cigarettes', 'tobacco', 'non-smoking'),
    'pets_allowed': ('pet', 'animal', 'animals', 'cat', 'cats', 'dog', 'dogs', 'companion'),
    'furnished': ('furniture', 'unfurnished'),
    'has_wifi': ('internet', 'network'),
}


def proposals(dialogue, turn, history):
    cabin_edits = cabin.proposals(dialogue, turn, history)['persistent_question']
    clauses = dialogue.turns[:turn+1]
    logged = {key for item in clauses for key in item.earlier_call}
    readable = {i for i, _ in history}
    words = {word for item in clauses for text in (item.user, item.system) for word in boolean.words(text)}
    unmentioned = []
    for i, (slot, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True)):
        if slot not in AMENITIES or i in readable or slot in logged or set(domain[2:]) != {'true', 'false'}:
            continue
        alias_key = 'pets_allowed' if slot == 'pets_welcome' else slot
        aliases = {w for term in (*boolean.CONCEPTS[slot], *ALIASES.get(alias_key, ())) for w in boolean.words(term)}
        if aliases.isdisjoint(words):
            unmentioned.append(unread.Edit(i, 0, (domain.index('true'),), 'unmentioned_amenity', turn))
    return dict(zip(MODES, (unmentioned, cabin_edits, [*unmentioned, *cabin_edits]), strict=True))
