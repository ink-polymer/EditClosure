"""Certify one read from the roles stated in a public transaction recap."""

import re

import numpy as np

from . import edit_closure_sgd_count_commitment as count
from . import edit_closure_sgd_preference_scope as preference
from . import edit_closure_sgd_public_receipt_route as route
from . import edit_closure_sgd_transaction_receipts as transaction
from . import edit_closure_sgd_unread_commitment as unread


MODES = ('transfer', 'reservation', 'transaction', 'transfer_balance', 'transaction_balance')
_BANK = ('account_type', 'recipient_account_type')
_PARTY = ('party_size', 'number_of_seats')
_FUNDS = re.compile(r'\b(?:transfer(?:ring|red)?|send(?:ing)?|sent)\b')
_ORIGIN = re.compile(r'\b(?:from|out of)\s+(?:(?:your|my|their|the)\s+)?(checking|savings)\b'
                     r'(?:\s+account\b|(?=\s*(?:\b(?:to|into|and)\b|[.!?,:]|$)))')
_DESTINATION = re.compile(r"\b(?:to|into)\s+(?:(?:the|his|her|their)\s+|[a-z]+\s*'s\s+)?"
                          r'(checking|savings) account\b')
_CONFIRM = re.compile(r'\b(?:confirm(?:ing|ation)?|verify|ensure|seeking approval|'
                      r'is (?:this|that) (?:correct|right)|see if i got .*? correctly)\b')
_PROPOSAL = re.compile(r"\b(?:you (?:want|would like|need)|you'd like|should i|shall i)\b[^?!]*\?")
_ACK = re.compile(r"^\s*(?:approved|confirmed|that's (?:right|correct|perfect)|that is (?:right|correct|perfect)|"
                  r"that (?:will|would) (?:work|be fine)|(?:that )?sounds? (?:good|great|perfect))\b")
_BALANCE = re.compile(r'\b(?:balance|how much (?:is|do i have))\b')
_PAYMENT = re.compile(r'\b(?:successfully|successful|complete(?:d)?|initiated|started|done|sent|'
                      r'transferred|will (?:take|receive))\b')
_ACCOUNT_NAMES = re.compile(r'\b(checking|savings)\b')
_CURRENCY = re.compile(r'\$\s*\d')
_AMBIGUOUS_RECAP = re.compile(r'\b(?:if|unless|whether|or|could not|cannot|not yet)\b')
_COUNT_SCOPE = re.compile(r'\b(?:for|party of)\s+'+transaction._NUM+
                          r'\s+(?:people|persons?|guests?|diners?)\b|'
                          r'\bparty of\s+'+transaction._NUM+r'\b')


def transfer_roles(text):
    return tuple(set(pattern.findall(text)) for pattern in (_ORIGIN, _DESTINATION))


def confirmed(user, system):
    asking = _CONFIRM.search(system) or _PROPOSAL.search(system)
    assent = unread.ACCEPTANCE.search(user) or _ACK.search(user)
    return (asking and assent and not transaction._CONDITIONAL.search(user)
            and not unread.REVISION.search(user) and not _AMBIGUOUS_RECAP.search(_CONFIRM.sub('', system)))


def transfer_evidence(dialogue, turn, *, balance=False):
    slots = tuple(dialogue.slots.index(name) for name in _BANK)
    stated = [set(), set()]
    terminal, receipts, pending = {}, {}, {}
    checking_balance = False
    sender, recipient = slots
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(preference.normalize, (item.user, item.system))
        keys = item.earlier_call
        if all(key in keys for key in _BANK):
            terminal.clear()
            checking_balance = False
            stated = [set(), set()]
            if _PAYMENT.search(system) and (_FUNDS.search(system) or re.match(r'^it was successful\b', system)):
                terminal.update(pending)
                receipts.update({(i, stamp): code for i, code in pending.items()})
        elif any(key in keys for key in _BANK):
            names = set(_ACCOUNT_NAMES.findall(system))
            if (balance and _BANK[0] in keys and len(names) == 1 and (_BALANCE.search(system) or _CURRENCY.search(system))
                    and (value := next(iter(names))) in dialogue.domains[sender][2:]):
                code = dialogue.domains[sender].index(value)
                receipts[sender, stamp] = code
                if checking_balance and recipient in terminal:
                    terminal[sender] = (0, code)
                else:
                    terminal.clear()
            else:
                terminal.clear()
                checking_balance = False
        pending = {}
        if count.RESET.search(user) or preference.REOPEN.search(user):
            terminal.clear()
            stated = [set(), set()]
            checking_balance = False
        if _FUNDS.search(user):
            terminal.clear()
            checking_balance = False
            for j, values in enumerate(transfer_roles(user)):
                if values:
                    stated[j] = values
        elif _BALANCE.search(user) and terminal and balance:
            checking_balance = True
            terminal = {i: (0, target) if isinstance(target, int) else target for i, target in terminal.items()}
        elif _BALANCE.search(user):
            terminal.clear()
        if checking_balance and terminal and (requested := set(_ACCOUNT_NAMES.findall(user))):
            value = terminal[sender][-1]
            if requested != {dialogue.domains[sender][value]}:
                terminal.clear()
                checking_balance = False
        if not _FUNDS.search(system) or not confirmed(user, system):
            continue
        current = transfer_roles(system)
        if any(len(v) != 1 or (old and old != v) for old, v in zip(stated, current, strict=True)):
            continue
        for slot, values in zip(slots, current, strict=True):
            value, = values
            if value in dialogue.domains[slot][2:]:
                pending[slot] = dialogue.domains[slot].index(value)
        if len(pending) != len(slots):
            pending.clear()
    return terminal, receipts


def party_values(text):
    from_recap = (value for pair in transaction._COUNT.findall(text) for value in pair if value)
    from_scope = (value for pair in _COUNT_SCOPE.findall(text) for value in pair if value)
    return {count.CARDINALS.get(value, value) for value in (*from_recap, *from_scope)}


def reservation_evidence(dialogue, turn):
    name, = (name for name in _PARTY if name in dialogue.slots)
    slot = dialogue.slots.index(name)
    domain = dialogue.domains[slot]
    active = pending = None
    receipts = {}
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(preference.normalize, (item.user, item.system))
        if name in item.earlier_call:
            active = pending
            if pending is not None:
                receipts[slot, stamp] = pending
        pending = None
        if count.RESET.search(user) or preference.REOPEN.search(user):
            active = None
        requested = party_values(user)
        if active is not None and requested and requested != {domain[active]}:
            active = None
        if not transaction._DINNER.search(system) or not confirmed(user, system):
            continue
        values = party_values(system)
        if len(values) == 1 and (not requested or requested == values):
            value, = values
            if value in domain[2:]:
                pending = domain.index(value)
    return ({slot: active} if active is not None else {}), receipts


def evidence(dialogue, turn, history):
    """Separate the current target from the payload at each eligible call stamp."""
    if not 0 <= turn < len(dialogue.turns):
        raise ValueError('A booking certificate needs a visible prefix')
    service = dialogue.service.rsplit('_', 1)[0]
    witnesses = {k: ({}, {}) for k in MODES}
    if service == 'Banks' and all(name in dialogue.slots for name in _BANK):
        witnesses['transfer'] = witnesses['transaction'] = transfer_evidence(dialogue, turn)
        witnesses['transfer_balance'] = witnesses['transaction_balance'] = transfer_evidence(dialogue, turn, balance=True)
    elif service == 'Restaurants' and sum(name in dialogue.slots for name in _PARTY) == 1:
        witnesses['reservation'] = witnesses['transaction'] = witnesses['transaction_balance'] = reservation_evidence(dialogue, turn)
    legal = set(map(tuple, history))
    return {mode: (terminal, {q: v for q, v in receipts.items() if q in legal})
            for mode, (terminal, receipts) in witnesses.items()}


def decide(tables, grid, history, incumbent, margin, claims, receipts):
    if any(isinstance(v, tuple) for v in claims.values()):
        # The parent selector uses the grid only to evaluate its exact predicates.
        grid = grid.copy()
        claims = claims.copy()
        for slot, values in claims.items():
            if isinstance(values, tuple):
                grid[:, slot] = np.isin(grid[:, slot], values)
                claims[slot] = 1
    return route.choose(tables, grid, history, incumbent, claims, receipts, margin)['uniform_and_rotation']


def compatible(state, claims):
    return all(state[i] in (value if isinstance(value, tuple) else (value,)) for i, value in claims.items())
