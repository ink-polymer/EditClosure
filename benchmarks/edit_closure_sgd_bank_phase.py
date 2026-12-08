"""Bind banking slots to the active transfer or balance request."""

import re

from . import edit_closure_sgd_booking_quantities as scope
from . import edit_closure_sgd_booking_receipts as booking
from . import edit_closure_sgd_transaction_receipts as receipts
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('transfer_recap', 'balance_request', 'balance_receipt', 'reader_agreement')
BALANCE_REQUEST = re.compile(r"\b(?:check|know|see|find|tell|show|provide|give|get|verify)\b[^.!?]*\bbalance\b|"
                             r"\b(?:what(?:'s| is)|how much (?:money )?(?:do i have|is left))\b[^.!?]*\bbalance\b")
REFUSAL = re.compile(r"\b(?:not|no|never|unless|if|whether|or)\b")
BALANCE_ANSWER = re.compile(r"\bbalance\b[^.!?]*(?:\$\s*\d|\d[,\d]*\.\d{2})\b|\$\s*\d[^.!?]*\bbalance\b")


def phase(dialogue, turn, roles):
    """Track a confirmed transfer until the next clearly scoped public request."""
    active = pending = None
    balance = returned = False
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(unread.preference.normalize, (item.user, item.system))
        keys = item.earlier_call
        if all(name in keys for name in roles):
            active = pending
            balance = returned = False
        pending = receipts.accepted_transaction(dialogue, stamp, roles) or None
        if unread.number.RESET.search(user) or unread.preference.REOPEN.search(user):
            active = pending = None
            balance = returned = False
        if booking._FUNDS.search(user) and not REFUSAL.search(user):
            active = None
            balance = returned = False
        if not active:
            continue
        if any(BALANCE_REQUEST.search(clause) and not REFUSAL.search(clause)
               for clause in unread.preference.CLAUSE.split(user)):
            balance = True
        if (balance and 'account_type' in keys and 'recipient_account_type' not in keys
                and BALANCE_ANSWER.search(system)):
            returned = True
    return active, balance, returned


def proposals(dialogue, turn, posterior):
    edits = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Banks_'):
        return edits
    roles = {name: i for i, name in enumerate(dialogue.slots) if name in booking._BANK}
    if len(roles) != len(booking._BANK):
        return edits
    active, balance, returned = phase(dialogue, turn, roles)
    recipient = roles['recipient_account_type']
    if not active or recipient not in active:
        return edits
    value = active[recipient]
    domain = dialogue.domains[recipient]
    if value not in domain[2:]:
        return edits
    code = domain.index(value)
    if not balance:
        edits['transfer_recap'] = (unread.Edit(recipient, code, (0,), 'bank_recipient_recap', turn),)
    else:
        clear = (unread.Edit(recipient, 0, (code,), 'bank_balance_recipient_clear', turn),)
        edits['balance_request'] = clear
        if returned:
            edits['balance_receipt'] = clear
        if posterior[recipient].argmax() == 0:
            edits['reader_agreement'] = clear
    return edits


def apply(before, current, grid, paid, protected, edits):
    return scope.apply(before, current, grid, paid, protected, edits)
