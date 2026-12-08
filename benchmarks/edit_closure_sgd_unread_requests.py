"""Repair an unread slot from an explicit request or an accepted public offer."""

from dataclasses import replace
import re

import numpy as np

from . import edit_closure_sgd_accepted_itinerary as itinerary
from . import edit_closure_sgd_enum_commitment as enum
from . import edit_closure_sgd_preference_scope as preference
from . import edit_closure_sgd_public_receipt_route as public_route
from . import edit_closure_sgd_request_act as request
from . import edit_closure_sgd_transaction_receipts as transaction
from . import edit_closure_sgd_unread_commitment as unread
from .edit_closure_dialogue import ANY


MODES = ('relaxed_price', 'followed_price', 'accepted_party', 'accepted_carrier', 'explicit_cabin', 'combined')
ROUTED = 'certified_combined'
_PRICE = r'(?:price(?: range)?|budget|cost)'
_PRICE_TIERS = (
    ('very expensive', 'ultra high-end'),
    ('expensive', 'pricey', 'costly priced'),
    ('moderate', 'moderately priced'),
    ('inexpensive', 'cheap'),
)
_BEFORE_PRICE = re.compile(r'\b(?:want|need|prefer|looking for|can be)\b')
_PRICE_HEDGE = re.compile(r'\b(?:if|unless|rather than|not|never|no|too|less|more|between|or|maybe)\b')
_RESTAURANT = frozenset(('party_size', 'number_of_seats'))
_ACK = re.compile(r"^\s*(?:(?:that|it) sounds (?:all right|alright|fine)|that(?:'s| is) fine|sounds fine)\b")
_PARTY_QUESTION = re.compile(r'\b(?:you (?:want|would like|need)|should i (?:book|reserve))\b[^.?!]*\?')


def price(dialogue, turn):
    if 'price_range' not in dialogue.slots:
        return [], []
    slot = dialogue.slots.index('price_range')
    domain = dialogue.domains[slot]
    if ANY not in domain:
        return [], []
    index = domain.index(ANY)
    labels = {i: tuple(enum.TOKEN.findall(v)) for i, v in enumerate(domain[2:], 2)}
    typed = {slot: (_PRICE, labels, index)}
    aliases = {phrase: i for i, value in enumerate(domain[2:], 2) for tier in _PRICE_TIERS if value in tier
               for phrase in tier}
    pattern = re.compile(r'\b(?:'+'|'.join(map(re.escape, sorted(aliases, key=len, reverse=True)))+r')\b') if aliases else None
    retained = named = None
    logged = False
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(preference.normalize, (item.user, item.system))
        if enum.RESET.search(user) or preference.REOPEN.search(user):
            retained = named = None
            logged = False
        if named and 0 < stamp-named.stamp <= 2 and 'price_range' in item.earlier_call:
            logged = True
        events = preference.turn_events(user, system, typed)
        event = events.get(slot)
        if event == 'explicit':
            retained = stamp
            named, logged = None, False
        elif event == 'concrete':
            retained = None
            named, logged = None, False
        if not pattern:
            continue
        for clause in preference.CLAUSE.split(user):
            inquiry = request.action_request(clause) or clause
            matches = tuple(pattern.finditer(inquiry))
            if not matches or not _BEFORE_PRICE.search(inquiry[:matches[0].start()]):
                continue
            values = {aliases[m.group()] for m in matches}
            if _PRICE_HEDGE.search(inquiry) or preference.INQUIRY.search(inquiry) or len(values) != 1:
                named, logged = None, False
                continue
            value, = values
            retained = None
            named = unread.Edit(slot, value, tuple(range(len(domain))), 'followed_named_price', stamp)
            logged = False
    release = [] if retained is None else [unread.Edit(slot, index, (0,), 'explicit_price_indifference', retained)]
    return release, [named] if logged else []


def party(dialogue, turn):
    if not dialogue.service.startswith('Restaurants_'):
        return []
    roles = {name: i for i, name in enumerate(dialogue.slots) if name in _RESTAURANT}
    if len(roles) != 1:
        return []
    line = dialogue.turns[turn]
    user, system = map(preference.normalize, (line.user, line.system))
    if _PARTY_QUESTION.search(system) and not transaction._RECAP.search(system):
        system = 'Please confirm. '+system
        visible = replace(dialogue, turns=(*dialogue.turns[:turn], replace(line, system=system)))
    else:
        visible = dialogue
    bound = transaction.accepted_transaction(visible, turn, roles)
    if transaction._COUNT.search(user):
        return []
    return [unread.Edit(i, dialogue.domains[i].index(value), (0,), 'accepted_party_count', turn)
            for i, value in bound.items() if value in dialogue.domains[i][2:]]


def carrier(dialogue, turn):
    if not dialogue.service.startswith('Flights_'):
        return []
    visible = replace(dialogue, turns=tuple(
        replace(item, user=_ACK.sub('That works', preference.normalize(item.user), count=1))
        for item in dialogue.turns[:turn+1]))
    names = itinerary.carrier_evidence(visible, turn)['committed_fill']
    return [unread.Edit(i, value, (0,), 'accepted_named_carrier', turn) for i, value in names.items()]


def cabin(dialogue, turn):
    active, logged = {}, set()
    typed = {i: row for i, row in preference.schema(dialogue).items() if dialogue.slots[i] in unread.PREFERENCE_SLOTS}
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        if not typed:
            break
        user, system = map(preference.normalize, (item.user, item.system))
        if enum.RESET.search(user) or preference.REOPEN.search(user):
            active.clear()
            logged.clear()
        for i, edit in active.items():
            if stamp-edit.stamp <= 2 and dialogue.slots[i] in item.earlier_call:
                logged.add(i)
        proposals = {e.slot: e for e in request.typed_requests(dialogue, stamp)}
        events = preference.turn_events(user, system, typed)
        for i, event in events.items():
            if event != 'concrete' or i not in proposals:
                active.pop(i, None)
                logged.discard(i)
        for i, edit in proposals.items():
            if i in typed and i not in events:
                active[i] = edit
                logged.discard(i)
        for i, (_, labels, _) in typed.items():
            values = enum.explicit(user, labels, longest=True)
            _, _, mentions = enum.matches(user, labels, longest=True)
            if i in active and any(value != active[i].value for _, _, value in mentions):
                active.pop(i)
                logged.discard(i)
            if not values:
                continue
            active.pop(i, None)
            logged.discard(i)
            if len(values) != 1:
                continue
            value, = values
            phrase = labels[value]
            prior = (0, *(old for old, label in labels.items() if 0 < len(label) < len(phrase)
                          and phrase[-len(label):] == label))
            active[i] = unread.Edit(i, value, prior, 'explicit_preference', stamp)
    return [edit for i, edit in active.items() if i in logged or edit.stamp == turn]


def proposals(dialogue, turn):
    stages = (*price(dialogue, turn), party(dialogue, turn), carrier(dialogue, turn), cabin(dialogue, turn))
    return dict(zip(MODES, (*stages, [edit for stage in stages for edit in stage]), strict=True))


def responses(original, frozen, grid, paid, protected, edits):
    """Keep the paid coordinate and the existing one-unread-write limit."""
    if not edits:
        return frozen
    proposed = unread.apply(frozen, grid, paid, protected, edits)
    within_budget = np.count_nonzero(grid[original] != grid[proposed], axis=1) <= 1
    return np.where(within_budget, proposed, frozen)


def certified_address(tables, grid, history, incumbent, edits, margin):
    """Use an alternative address only if it dominates on compatible states."""
    targets = {}
    for edit in edits:
        targets.setdefault(edit.slot, set()).add(edit.value)
    claims = {i: next(iter(values)) for i, values in targets.items() if len(values) == 1}
    mode = 'uniform_and_rotation'
    choices = public_route.choose(tables, grid, history, incumbent, claims, {}, margin)
    return choices[mode], claims
