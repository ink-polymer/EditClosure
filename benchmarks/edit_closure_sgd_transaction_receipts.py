"""Bind a historical receipt to an accepted, role-specific transaction recap."""

import re

from . import edit_closure_sgd_count_commitment as count
from . import edit_closure_sgd_preference_scope as preference
from . import edit_closure_sgd_unread_commitment as transaction


MODE = 'confirmed_transaction'
_BANK = ('account_type', 'recipient_account_type')
_TRANSFER = re.compile(r'\b(?:transfer(?:ring)?|send(?:ing)?)\b')
_ACCOUNT = r'(checking|savings) account\b'
_ORIGIN = re.compile(r'\bfrom\s+(?:(?:your|my|their|the)\s+)?'+_ACCOUNT)
_DESTINATION = re.compile(
    r"\b(?:into|to)\s+(?:(?:the|his|her|their)\s+|[a-z]+\s*'s\s+)?"+_ACCOUNT)
_DINNER = re.compile(r'\b(?:table|reserv(?:e|ation)|book(?:ing)?)\b')
_NUM = r'(\d+|'+'|'.join(count.CARDINALS)+r')'
_COUNT = re.compile(
    r'\bfor\s+'+_NUM+r'\s+(?:people|persons?|guests?|diners?)\b|'
    r'\btable\s+for\s+'+_NUM+r'(?=\s+(?:at|on|today|tomorrow)\b|\s*[,.!?]|$)')
_RECAP = re.compile(r'\b(?:confirm(?:ing|ed|ation)?|verif(?:y|ying)|recap)\b')
_ACK = re.compile(r"^\s*(?:confirmed|i confirm|yup|that works|(?:that )?sounds (?:good|great)|that is perfect)\b")
_CONDITIONAL = re.compile(r'\b(?:or|if|unless|whether|maybe|might|not|no|never|instead|actually)\b')


def accepted_recap(system, user):
    return (_RECAP.search(system) and not _CONDITIONAL.search(system)
            and (transaction.ACCEPTANCE.search(user) or _ACK.search(user))
            and not _CONDITIONAL.search(user) and not transaction.REVISION.search(user))


def accepted_transaction(dialogue, stamp, roles):
    line = dialogue.turns[stamp]
    user, system = map(preference.normalize, (line.user, line.system))
    if not accepted_recap(system, user):
        return {}
    if all(name in roles for name in _BANK) and _TRANSFER.search(system):
        values = tuple(set(pattern.findall(system)) for pattern in (_ORIGIN, _DESTINATION))
        if all(len(v) == 1 for v in values):
            return {i: next(iter(v)) for i, v in zip((roles[name] for name in _BANK), values, strict=True)}
    if _DINNER.search(system):
        values = {count.CARDINALS.get(a or b, a or b) for a, b in _COUNT.findall(system)}
        if len(values) == 1:
            return {i: next(iter(values)) for name, i in roles.items() if name in ('party_size', 'number_of_seats')}
    return {}


def evidence(dialogue, turn, history):
    """Use call presence only. The receipt at stamp t predates user utterance t."""
    service = dialogue.service.rsplit('_', 1)[0]
    if service not in ('Banks', 'Restaurants'):
        return {}, {}
    if not 0 <= turn < len(dialogue.turns):
        raise ValueError('A transaction certificate requires a visible prefix')
    roles = dict(zip(dialogue.slots, range(len(dialogue.slots)), strict=True))
    active, receipts, pending = {}, {}, {}
    sender = roles.get('account_type') if service == 'Banks' else None
    requested_origin = set()
    for stamp, line in enumerate(dialogue.turns[:turn+1]):
        keys = line.earlier_call
        for slot in tuple(active):
            # Without a matching public recap a new call supersedes this witness.
            if dialogue.slots[slot] in keys:
                active.pop(slot)
        if pending and all(dialogue.slots[slot] in keys for slot in pending):
            for slot, value in pending.items():
                domain = dialogue.domains[slot]
                if value in domain[2:]:
                    active[slot] = receipts[slot, stamp] = domain.index(value)
        if service == 'Banks' and all(name in keys for name in _BANK):
            requested_origin.clear()
        user = preference.normalize(line.user)
        if count.RESET.search(user) or preference.REOPEN.search(user) or transaction.REVISION.search(user):
            active.clear()
            requested_origin.clear()
        if service == 'Banks' and _TRANSFER.search(user):
            active.clear()
            # The user's latest directional instruction outranks a conflicting recap.
            origins = set(_ORIGIN.findall(user))
            if origins:
                requested_origin = origins
        if service == 'Restaurants' and (_DINNER.search(user) or _COUNT.search(user)):
            active.clear()
        pending = accepted_transaction(dialogue, stamp, roles)
        if sender in pending and requested_origin and requested_origin != {pending[sender]}:
            pending.clear()
        if pending:
            for slot in pending:
                active.pop(slot, None)
    legal = set(map(tuple, history))
    return active, {key: v for key, v in receipts.items() if key in legal}
