"""Resolve explicit booking counts and confirmed revisions in an unread slot."""

import re

import numpy as np

from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_quantity_receipts as quantity
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('confirmed_count', 'explicit_party', 'both')
_WANT = re.compile(r'\b(?:you|you would) (?:instead )?(?:want|need|will need|would like)\b')
_BLOCK = re.compile(r'\b(?:not|no|unless|if|maybe|rather than|or|except|cancel|different)\b')
_ACK = re.compile(r"^\s*(?:yes|yeah|correct|exactly|that's right|that sounds (?:great|fine|good))\b")
_BOOKING = re.compile(r'\b(?:book|reserv(?:e|ation)|table)\b')
_PARTY = re.compile(r'(?:\b(?:(?:i|we) (?:(?:only|just) )?(?:need|want)(?: to make)?|'
                    r'(?:can|could|would) you make|please make)|(?:^|[.!?]\s+)make) (?:a |the )?'
                    r'(?:reservation|table) for (\d+|one|two|three|four|five|six)\b'
                    r'(?!:\d|[./-]\d|\s*(?:a\.?m\.?|p\.?m\.?)\b)')
_CONDITIONAL = re.compile(r'\b(?:if|unless|maybe|whether|or)\b')


def confirmations(dialogue, turn, history):
    counted = {i for i, _ in history if dialogue.slots[i] in unread.TRANSACTION_SLOTS}
    if not counted:
        return []
    units = unread.unit_names(dialogue)
    proposals = {}
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(revisions.preference.normalize, (item.user, item.system))
        if revisions.numeric.RESET.search(user) or revisions.preference.REOPEN.search(user):
            proposals.clear()
        if not (_ACK.search(user) and not _BLOCK.search(user) and system.count('?') == 1):
            continue
        question = re.split(r'[.!]\s+', system.partition('?')[0])[-1]
        if not _WANT.search(question) or _BLOCK.search(question):
            continue
        for slot in counted:
            name, domain = dialogue.slots[slot], dialogue.domains[slot]
            _, value = unread.recap_count(question, domain, units[slot], name)
            if value is not None:
                proposals[slot] = (value, stamp)
    active = revisions.trace(quantity.quantity_prefix(dialogue, turn), turn)[1] if proposals else {}
    return [unread.Edit(slot, value, tuple(range(len(dialogue.domains[slot]))), 'confirmed_booking_count', stamp)
            for slot, (value, stamp) in proposals.items()
            if any(i == slot and 0 < called-stamp <= 2 for i, called in history)
            and (slot not in active or active[slot].turn <= stamp or active[slot].value == value)]


def party(dialogue, turn):
    if not dialogue.service.startswith('Restaurants_'):
        return []
    item = dialogue.turns[turn]
    user, system = map(revisions.preference.normalize, (item.user, item.system))
    if not _BOOKING.search(system) or _CONDITIONAL.search(user):
        return []
    numbers = {revisions.numeric.CARDINALS.get(value, value) for value in _PARTY.findall(user)}
    if len(numbers) != 1:
        return []
    value, = numbers
    return [unread.Edit(i, domain.index(value), tuple(range(len(domain))), 'explicit_reservation_party', turn)
            for i, (slot, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True))
            if slot in ('number_of_seats', 'party_size') and value in domain[2:]]


def proposals(dialogue, turn, history):
    recap, current = confirmations(dialogue, turn, history), party(dialogue, turn)
    latest = {edit.slot for edit in current}
    return dict(zip(MODES, (recap, current, [*(e for e in recap if e.slot not in latest), *current]), strict=True))


def apply(before, frozen, grid, paid, protected, edits):
    if not edits:
        return frozen
    proposed = unread.apply(frozen, grid, paid, protected, edits)
    return np.where((grid[proposed] != grid[before]).sum(axis=1) <= 2, proposed, frozen)
