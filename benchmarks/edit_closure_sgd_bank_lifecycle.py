"""Keep an executed transfer active until a distinct banking scope starts."""

from dataclasses import replace
import re

from . import edit_closure_sgd_bank_balance_scope as balance
from . import edit_closure_sgd_bank_transfer_receipt as transfer


FOLLOW_UP = re.compile(r'\b(?:anything else|any(?:thing)? more|any other requests?)\b')
DISMISSAL = re.compile(r"^\s*no\s*[, ]+\s*(?:thanks|thank you|i(?:'m| am) all set|that(?:'s| is) all)\s*[.!]*\s*$")
FORM = re.compile(r"\bform(?=\s+(?:(?:your|my|the)\s+)?(?:checking|savings)\b)")


def recap_text(text):
    system = transfer.language.normalize(text)
    header, separator, body = system.partition(':')
    confirmed_header = bool(separator and transfer.booking._CONFIRM.search(header)
                            and not transfer.NOT_EXECUTED.search(header)
                            and not transfer.AMBIGUOUS.search(transfer.booking._CONFIRM.sub('', header)))
    target = body if confirmed_header else system
    if not transfer.booking._CURRENCY.search(target):
        return text
    if not confirmed_header and not transfer.booking._FUNDS.search(target):
        return text
    repaired = FORM.sub('from', target)
    if not all(len(role) == 1 for role in transfer.directional(repaired)):
        return text
    if confirmed_header:
        # Preserve conditions in the recap body while removing metalinguistic scaffolding.
        return 'confirm transfer '+repaired.lstrip()
    return repaired if repaired != system else text


def recap_evidence(dialogue, turn, history):
    """Normalize role-bearing text for the certificate only, leaving the reader inputs alone."""
    if not dialogue.service.startswith('Banks_') or not all(s in dialogue.slots for s in transfer.roles.ROLES):
        return (), {}, None
    visible = []
    executed = False
    for item in dialogue.turns[:turn+1]:
        user, system = map(transfer.language.normalize, (item.user, item.system))
        if all(s in item.earlier_call for s in transfer.roles.ROLES):
            executed = not transfer.NOT_EXECUTED.search(system)
        elif any(s in item.earlier_call for s in transfer.roles.ROLES):
            executed = False
        if executed and FOLLOW_UP.search(system) and DISMISSAL.fullmatch(user):
            # A refusal of additional help after a transaction is a neutral closing.
            user = 'thank you'
        else:
            user = item.user
        visible.append(replace(item, user=user, system=recap_text(item.system)))
    return transfer.evidence(replace(dialogue, turns=tuple(visible)), turn, history)


def evidence(dialogue, turn, history, receipt_mode):
    expired = balance.claim(dialogue, turn)
    edits, receipts, form = recap_evidence(dialogue, turn, history)
    if expired is None:
        return edits, receipts, form
    if edits:
        raise ValueError('A fresh balance request also retained a transfer commitment')
    witnesses = transfer.booking.evidence(dialogue, turn, history)[receipt_mode][1]
    return (expired,), witnesses, 'new_balance'
