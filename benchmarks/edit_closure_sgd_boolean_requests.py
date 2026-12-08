"""Resolve scoped Boolean requests without observing another historical field."""

import re

from . import edit_closure_sgd_boolean_evidence as boolean
from . import edit_closure_sgd_count_commitment as numeric
from . import edit_closure_sgd_preference_scope as preference
from . import edit_closure_sgd_request_act as request
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('current_request', 'retained_request', 'retained_with_reader')
DIRECT = re.compile(r"^\s*(?:(?:i|we) (?:will )?(?:need|want|prefer|require|am looking for|are looking for)|"
                    r"please (?:find|search for|look for|recommend|show me))\b")
FRAGMENT = re.compile(r'^\s*(?:something|somewhere|one|a (?:place|hotel|room|restaurant|venue|property))\b')
SEARCH = re.compile(r"^\s*(?:can|could|would) you see if there(?: is|'s| are) (?:anything|any|a)\b")
FOLLOWUP = re.compile(r',\s*(?=(?:what|which|where|when|who|how|can you tell|could you tell)\b)')
REQUEST_BOUNDARY = re.compile(r'\s+[-–—]\s+|,\s+(?=(?:can|could|would|will) you\b)')
FEE_WAIVER = re.compile(r"\b(?:you|i|we|visitors?) (?:do not|don't|dont) have to pay for (?:entry|admission)\b")
REJECT = re.compile(r"\b(?:forget (?:that|it)|never mind|cancel (?:it|that)|start over)\b")
CONTACT = re.compile(r'\b(?:contact|call|email|phone) (?:the |that |this )?'
                     r'(?:apartment|property|listing|landlord|agent|owner)\b')


def request_claims(user, anchors, free_entry):
    """Keep the required attribute when a request and a question share a turn."""
    requested = False
    claims = {}
    contact = bool(CONTACT.search(user))
    clauses = (clause for s in boolean.CLAUSES.findall(user) for clause in REQUEST_BOUNDARY.split(s))
    for sentence in clauses:
        claim, *_ = FOLLOWUP.split(sentence, maxsplit=1)
        claim = claim.strip().rstrip('.?!').strip()
        if free_entry is not None:
            core = FEE_WAIVER.sub('offers free admission', claim)
        else:
            core = claim
        normalized = request.action_request(core)
        if normalized is None and core != claim and SEARCH.match(core):
            normalized = SEARCH.sub('i need a place', core, count=1)
        if normalized is None and DIRECT.match(core) and not contact:
            normalized = core
        if normalized is not None:
            requested = True
        elif requested and FRAGMENT.match(core):
            normalized = 'i need '+core
        if normalized is None or preference.QUALIFIER.search(normalized):
            continue
        for slot, value in boolean.assertions(normalized, anchors).items():
            claims.setdefault(slot, set()).add(value)
    return {slot: next(iter(values)) for slot, values in claims.items() if len(values) == 1}


def proposals(dialogue, turn, posterior):
    anchors = boolean.concepts(dialogue)
    if not anchors:
        return dict.fromkeys(MODES, ())
    free_entry = next((i for i in anchors if dialogue.slots[i] == 'free_entry'), None)
    held, current = {}, {}
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user = preference.normalize(item.user)
        if numeric.RESET.search(user) or preference.REOPEN.search(user) or REJECT.search(user) or CONTACT.search(user):
            held.clear()
        direct = request_claims(user, anchors, free_entry)
        other = boolean.assertions(user, anchors)
        current = {}
        for slot, value in {**other, **direct}.items():
            old = held.get(slot)
            value = dialogue.domains[slot].index(str(value).lower())
            if slot in direct:
                current[slot] = held[slot] = unread.Edit(slot, value, (0,), 'scoped_boolean_request', stamp)
            elif old is not None and old.value != value:
                held.pop(slot)
    confirmed = tuple(edit for i, edit in held.items() if posterior[i].argmax() == edit.value)
    return dict(zip(MODES, (tuple(current.values()), tuple(held.values()), confirmed), strict=True))
