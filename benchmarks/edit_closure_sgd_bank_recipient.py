"""Recover the destination account of a publicly confirmed transfer."""

import re

from . import edit_closure_sgd_bank_phase as phase
from . import edit_closure_sgd_booking_receipts as booking
from . import edit_closure_sgd_unread_commitment as unread


DESTINATION = re.compile(
    r"\b(?:to|into)\s+(?:(?:the|your|my|his|her|their)\s+|[a-z]+\s*'s\s+)?(checking|savings) account\b|"
    r"\bin\s+(?:his|her|their)\s+(checking|savings) account\b|"
    r"\b(?:deposit|send|transfer) (?:it|the (?:money|funds|amount))\b[^.!?;]*"
    r"\b(?:in|into)\s+the\s+(checking|savings) account\b"
)
NEW_TRANSFER = re.compile(r"\b(?:(?:want|need|wish|like) to|please|can you|could you|let's)\s+"
                          r"(?:(?:also|now)\s+)?(?:make (?:a|another|the) transfer|send|transfer|move|deposit)\b")
AMBIGUOUS = re.compile(r'\b(?:or|either|unless|instead)\b')


def destination(text):
    return {a or b or c for a, b, c in DESTINATION.findall(text)}


def confirmed_recipient(dialogue, turn):
    """Return a candidate write and whether a later balance request has started."""
    fields = ('account_type', 'recipient_account_type')
    if not dialogue.service.startswith('Banks_') or not all(name in dialogue.slots for name in fields):
        return None, False
    recipient = dialogue.slots.index(fields[1])
    domain = dialogue.domains[recipient]
    active = pending = None
    last_requested = set()
    balance = False
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(unread.preference.normalize, (item.user, item.system))
        if all(name in item.earlier_call for name in fields):
            active, last_requested, balance = pending, set(), False
        pending = None
        if unread.number.RESET.search(user) or unread.preference.REOPEN.search(user):
            active, last_requested, balance = None, set(), False
        if NEW_TRANSFER.search(user) and not phase.REFUSAL.search(user):
            active, balance = None, False
            last_requested = destination(user)
        elif any(phase.BALANCE_REQUEST.search(clause) and not phase.REFUSAL.search(clause)
                 for clause in unread.preference.CLAUSE.split(user)):
            balance = True
        elif booking._FUNDS.search(user) and not phase.REFUSAL.search(user):
            requested = destination(user)
            if requested:
                last_requested = requested
        stated = destination(system)
        if (booking._FUNDS.search(system) and booking.confirmed(user, system)
                and not AMBIGUOUS.search(system) and len(stated) == 1
                and (not last_requested or stated == last_requested)):
            value, = stated
            if value in domain[2:]:
                pending = unread.Edit(recipient, domain.index(value), (0,), 'accepted_recipient_role', stamp)
    return active, balance
