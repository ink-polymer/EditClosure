"""Bind public transfer recap roles to a later visible execution receipt."""

import re

from . import edit_closure_sgd_bank_account_roles as roles
from . import edit_closure_sgd_bank_balance_scope as balance
from . import edit_closure_sgd_bank_recipient as recipient
from . import edit_closure_sgd_booking_receipts as booking
from . import edit_closure_sgd_count_commitment as count
from . import edit_closure_sgd_preference_scope as language
from .edit_closure_sgd_unread_commitment import ACCEPTANCE, REVISION, Edit


ACCOUNT = r'(checking|savings)'
AMOUNT = r'\$\s*\d[\d,]*(?:\.\d{2})?'
SOURCE = re.compile(r'\b(?:from|out of)\s+(?:(?:your|my|the)\s+)?'+ACCOUNT+r'\b|'
                    r'\b'+ACCOUNT+r'(?:\s+account)?\s+transfer\s+(?:of|for)\s+'+AMOUNT)
DESTINATION = re.compile(r"\b(?:into|to)\s+(?!(?:transfer|send|move|make|use|deposit|withdraw|pay|check|confirm|ask)\b)"
                         r"((?:(?!\b(?:from|balance)\b)[\w' -])+)")
COMPACT = re.compile(r'^\s*'+ACCOUNT+r'(?:\s+account)?\s+'+AMOUNT+r'\s+[\w\' -]+?\s+'
                     +ACCOUNT+r'(?:\s+account)?\s*[.?!]*$')
DURATION = re.compile(r'\b(?:how (?:long|many (?:days?|hours?))|when (?:will|does|should))\b')
POSITIVE = re.compile(r'^\s*(?:yes|yep|yup|ok(?:ay)?|sure|perfect|sounds good|that works)\b')
AMBIGUOUS = re.compile(r'\b(?:if|or|either|whether|unless|maybe|instead|never|not|no|could not|cannot)\b')
NOT_EXECUTED = re.compile(r'\b(?:fail(?:ed|ure)?|declined|rejected|unable|cancel(?:led|ed)?|not yet|not sent)\b')


def directional(text):
    source = {a or b for a, b in SOURCE.findall(text)}
    destination = {v for clause in DESTINATION.findall(text) for v in booking._ACCOUNT_NAMES.findall(clause)}
    return source, destination


def accepted_roles(system, user, stated):
    """Abstain unless the recap has two roles and the reply accepts or asks timing."""
    if (AMBIGUOUS.search(system) or AMBIGUOUS.search(user) or REVISION.search(user)
            or not (ACCEPTANCE.search(user) or POSITIVE.search(user) or DURATION.search(user))):
        return None
    if booking._FUNDS.search(system):
        available = directional(system)
        if all(len(v) == 1 for v in available):
            values = tuple(next(iter(v)) for v in available)
            if all(not old or old == {value} for old, value in zip(stated, values, strict=True)):
                return values, 'directional'
    if (compact := COMPACT.fullmatch(system)) and len(booking._ACCOUNT_NAMES.findall(system)) == 2:
        values = compact.groups()
        corroborated = values[0] == values[1] or any(old == {v} for old, v in zip(stated, values, strict=True))
        if corroborated and all(not old or old == {v} for old, v in zip(stated, values, strict=True)):
            return values, 'corroborated_compact'
    return None


def evidence(dialogue, turn, history):
    """Return separate terminal claims and inferred values at the certified timestamps."""
    if not dialogue.service.startswith('Banks_') or not all(s in dialogue.slots for s in roles.ROLES):
        return (), {}, None
    slots = tuple(dialogue.slots.index(s) for s in roles.ROLES)
    stated = (set(), set())
    pending = active = None
    receipts = {}
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(language.normalize, (item.user, item.system))
        keys = item.earlier_call
        if all(name in keys for name in roles.ROLES):
            active = None
            if pending is not None and not NOT_EXECUTED.search(system):
                values, kind = pending
                if all(v in dialogue.domains[i][2:] for i, v in zip(slots, values, strict=True)):
                    active = tuple((i, dialogue.domains[i].index(v), stamp) for i, v in zip(slots, values, strict=True)), kind
                    receipts.update({(i, t): v for i, v, t in active[0]})
            stated = (set(), set())
        elif any(name in keys for name in roles.ROLES):
            active = None
        reset = count.RESET.search(user) or language.REOPEN.search(user)
        start = recipient.NEW_TRANSFER.search(user)
        if reset or start:
            active = None
            stated = (set(), set())
        if balance.BALANCE.search(user) or REVISION.search(user):
            active = None
        if not AMBIGUOUS.search(user):
            current = directional(user) if booking._FUNDS.search(user) else (set(), set())
            stated = tuple(new or old for old, new in zip(stated, current, strict=True))
            # A bare account answer can establish one independent role for a later compact recap.
            for edit in roles.claims(dialogue, stamp):
                if not balance.BALANCE.search(user):
                    stated[slots.index(edit.slot)].add(dialogue.domains[edit.slot][edit.value])
        pending = None if reset or start else accepted_roles(system, user, stated)
    legal = set(map(tuple, history))
    visible_receipts = {key: value for key, value in receipts.items() if key in legal}
    if active is None:
        return (), visible_receipts, None
    values, kind = active
    edits = tuple(Edit(i, v, tuple(range(len(dialogue.domains[i]))), 'transfer_receipt_role', stamp)
                  for i, v, stamp in values)
    return edits, visible_receipts, kind
