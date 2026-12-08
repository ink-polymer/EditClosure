"""Compile current account-role requests into a one-read banking closure."""

import re

import numpy as np

from . import edit_closure_sgd_bank_phase as phase
from . import edit_closure_sgd_booking_receipts as booking
from . import edit_closure_sgd_booking_quantities as closure
from . import edit_closure_sgd_preference_scope as language
from .edit_closure_sgd_unread_commitment import Edit


ROLES = ('account_type', 'recipient_account_type')
ACCOUNT = r'\b(checking|savings)\b'
TYPED_BALANCE = re.compile(r'\bmy\s+' + ACCOUNT + r'|'+ ACCOUNT + r'\s+account balance\b')
BARE_ACCOUNT = re.compile(r'^(?:(?:my|the)\s+)?'+ ACCOUNT + r'(?:\s+account)?(?:,?\s+please)?[.! ]*$')
ACCOUNT_QUESTION = re.compile(r'\b(?:which|what)\b[^.?!]*\baccount\b[^.?!]*\?')
SOURCE_QUESTION = re.compile(r'\b(?:from|debit|withdraw|out of)\b')
DESTINATION_QUESTION = re.compile(r'\b(?:into|recipient|receiv(?:e|er|ing)|to deposit|to send (?:it|the money) to)\b')
AMBIGUOUS = re.compile(r'\b(?:not|no|neither|either|never|unless|if|whether|or|maybe|instead)\b')


def claims(dialogue, turn):
    if not dialogue.service.startswith('Banks_') or not all(s in dialogue.slots for s in ROLES):
        return ()
    item = dialogue.turns[turn]
    user, question = map(language.normalize, (item.user, item.system))
    if AMBIGUOUS.search(user):
        return ()
    if phase.BALANCE_REQUEST.search(user) and not booking._FUNDS.search(user):
        values = ({a or b for a, b in TYPED_BALANCE.findall(user)}, set())
    elif booking._FUNDS.search(user) and not phase.BALANCE_REQUEST.search(user):
        values = booking.transfer_roles(user)
    elif (answer := BARE_ACCOUNT.fullmatch(user.strip())) and ACCOUNT_QUESTION.search(question):
        source = bool(SOURCE_QUESTION.search(question) or phase.BALANCE_REQUEST.search(question))
        destination = bool(DESTINATION_QUESTION.search(question))
        values = ({answer[1]} if source and not destination else set(),
                  {answer[1]} if destination and not source else set())
    else:
        return ()
    edits = []
    for role, names in zip(ROLES, values, strict=True):
        if len(names) != 1:
            continue
        i = dialogue.slots.index(role)
        value, = names
        domain = dialogue.domains[i]
        if value in domain[2:]:
            edits.append(Edit(i, domain.index(value), tuple(range(len(domain))), 'current_account_role', turn))
    return tuple(edits)


def compile_tables(grid, dimensions, history, anchors, original, protected, edits):
    tables = []
    for (paid, _), before, current in zip(history, anchors, original, strict=True):
        aligned = grid[before].copy()
        baseline = grid[current]
        aligned[:, paid] = baseline[:, paid]
        codes = np.ravel_multi_index(aligned.T, dimensions)
        updated = closure.apply(codes, current, grid, paid, protected, edits)
        states = grid[updated]
        if (np.any(states[:, paid] != baseline[:, paid]) or np.any((states != aligned).sum(axis=1) > 2)
                or any(np.any((states[:, i] != baseline[:, i]) & (states[:, i] != v)) for i, v in protected.items())):
            raise ValueError('Bank role closure exceeded the original update limits')
        tables.append(updated)
    return tables
