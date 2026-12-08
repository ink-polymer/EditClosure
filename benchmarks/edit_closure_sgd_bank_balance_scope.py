"""Expire a transfer's recipient when a new balance scope becomes active."""

import re

from . import edit_closure_sgd_bank_account_roles as roles
from . import edit_closure_sgd_bank_phase as phase
from . import edit_closure_sgd_bank_recipient as recipient
from . import edit_closure_sgd_count_commitment as count
from . import edit_closure_sgd_preference_scope as language
from .edit_closure_sgd_unread_commitment import Edit


BALANCE = re.compile(r'\b(?:balances?|how much (?:money )?(?:is (?:in|left)|do i have|i have))\b')
DIRECT_QUESTION = re.compile(r'\bhow much (?:money )?(?:do i have|is (?:left|in my))\b')


def balance_scope(dialogue, turn):
    """Identify the first new balance request using words and call-key presence."""
    if not dialogue.service.startswith('Banks_') or not all(s in dialogue.slots for s in roles.ROLES):
        return None
    sender, destination = roles.ROLES
    prior_balance = earlier_scope = False
    transfer = request = None
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(language.normalize, (item.user, item.system))
        keys = item.earlier_call
        if sender in keys and destination in keys:
            transfer, request = stamp, None
            earlier_scope = prior_balance
        if BALANCE.search(system) or (sender in keys and destination not in keys):
            prior_balance = True
        is_request = any(not phase.REFUSAL.search(clause) and (
            phase.BALANCE_REQUEST.search(clause) or DIRECT_QUESTION.search(clause))
                         for clause in language.CLAUSE.split(user))
        if count.RESET.search(user) or language.REOPEN.search(user) or recipient.NEW_TRANSFER.search(user):
            transfer = request = None
        elif transfer is not None and is_request and request is None:
            request = stamp
        if BALANCE.search(user):
            prior_balance = True
        if request is not None and (recipient.AMBIGUOUS.search(user) or roles.AMBIGUOUS.search(user)):
            # An unresolved branch or refusal must not cause an expiration.
            transfer = request = None
    if request is None:
        return None
    return transfer, request, earlier_scope


def claim(dialogue, turn):
    scope = balance_scope(dialogue, turn)
    if scope is None or scope[2]:
        return None
    slot = dialogue.slots.index(roles.ROLES[1])
    return Edit(slot, 0, tuple(range(1, len(dialogue.domains[slot]))), 'new_balance_scope', scope[1])
