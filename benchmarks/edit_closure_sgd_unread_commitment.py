"""Attribute unread categorical edits to a user request, a description, or a confirmed recap."""

from dataclasses import dataclass
import re

import numpy as np

from . import edit_closure_sgd_count_commitment as number
from . import edit_closure_sgd_enum_commitment as categorical
from . import edit_closure_sgd_preference_scope as preference
from .edit_closure_dialogue import TOKEN
from .edit_closure_sgd_compound_units import COMPOUNDS


MODES = ('description_match', 'description_unowned', 'accepted_count', 'explicit_indifference',
         'cross_unit_clear', 'all_evidence')
DESCRIPTION = re.compile(r'\b(?:found|available|located|offers?|has|have|features?|equipped|comes with)\b')
PROPERTY = re.compile(r'\b(?:apartments?|properties|property|houses?|hotels?|accommodations?|bathrooms?|baths?|stars?)\b')
PREFERENCE_QUESTION = re.compile(r'\b(?:prefer|preferences?|rather|choose|which|what kind)\b')
ACCEPTANCE = re.compile(r"^\s*(?:yes|yeah|yep|correct|exactly|ok(?:ay)?|sure)\b|"
                        r"^\s*(?:that|it|everything) (?:is|sounds?|looks?) (?:good|right|correct|fine|perfect)\b|"
                        r"^\s*that(?:'s| is) right\b")
REVISION = re.compile(r"^\s*(?:no|not really|actually|but)\b|\b(?:instead|different|other|another) (?:rooms?|"
                      r"flights?|tickets?|apartments?|properties|itinerary|booking|reservation)\b|"
                      r"\b(?:change|switch|modify|update|cancel) (?:the|my|our|it|to|that|your)\b")
RECAP = re.compile(r'\b(?:confirm|verify|recap)\b|\b(?:is that|does this sound) (?:right|correct)\b')
TRANSACTION = re.compile(r'\b(?:book(?:ing|ed)?|reserv(?:e|ation|ed)|sell|buy|purchase|tickets?)\b')
DETAIL = re.compile(r'\b(?:old|previous|existing|already|cancel|or|if|whether|may|maybe)\b')
NUMERAL = re.compile(r'\b(?:\d+|' + '|'.join(number.CARDINALS) + r')\b')
BARE_COUNT = re.compile(r'^(?:\s*(?:i (?:need|want)|there (?:are|will be))\s+)?(\d+|' +
                        '|'.join(number.CARDINALS) + r')(?: (?:please|will work|is fine|are fine))?[.!]?\s*$')
ASK_COUNT = re.compile(r'\b(?:how many|what (?:is|would be) the number of)\b')
TRANSACTION_SLOTS = frozenset(('passengers', 'number_of_rooms', 'number_of_seats', 'number_of_tickets'))
PROPERTY_SLOTS = frozenset(('number_of_baths', 'star_rating'))
PREFERENCE_SLOTS = frozenset(('seating_class', 'flight_class', 'fare_type'))
OTHER_QUANTITIES = frozenset(('number_checked_bags', 'number_of_adults', 'party_size', 'group_size',
                             'number_of_riders', 'travelers', 'number_of_beds'))


@dataclass(frozen=True)
class Edit:
    slot: int
    value: int
    prior: tuple[int, ...]
    source: str
    stamp: int


def alternatives(text, labels):
    _, words, mentions = categorical.matches(text, labels, longest=True)
    return {v for pos, _, v in mentions if not categorical.negatively_mentioned(words, pos)}


def unit_names(dialogue):
    return tuple(u | ({COMPOUNDS[s], COMPOUNDS[s].removesuffix('s')} if s in COMPOUNDS and u else set())
                 for s, u in zip(dialogue.slots, number.units(dialogue), strict=True))


def recap_count(system, values, units, name):
    if name == 'passengers':
        # The cabin designation scopes the following noun to a ticket count.
        system = re.sub(r'\b(?:premium economy|economy|business|first)(?:\s+class)?(?=\s+(?:seats?|tickets?)\b)',
                        ' ', system)
        units = units | {'passenger', 'passengers', 'person', 'people', 'seats', 'seat', 'tickets', 'ticket'}
    return number.utterance_counts(system, values, units)


def owns_count(user, system, units, observed, has_other_count):
    info = bool(categorical.INFORMATION.search(user))
    if observed and not info:
        return True
    if BARE_COUNT.fullmatch(user) and '?' in system and ASK_COUNT.search(system):
        return bool(set(TOKEN.findall(system)) & units)
    # A coordinated request can share a number across nouns, such as beds and baths.
    words = TOKEN.findall(user)
    return (has_other_count and not info and any(left=='and' and right in units for left, right in zip(words, words[1:])))


def trace(dialogue, turn):
    """Record claims through the current user turn without reading call payloads."""
    if not 0 <= turn < len(dialogue.turns):
        raise ValueError('An unread edit must compile from a visible prefix')
    typed = {i: raw for i, raw in preference.schema(dialogue).items() if dialogue.slots[i] in PREFERENCE_SLOTS}
    names = unit_names(dialogue)
    numeric = [(i, name, d, names[i]) for i, (name, d) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True))
               if names[i]]
    property_slots = [i for i, slot in enumerate(dialogue.slots) if slot in PROPERTY_SLOTS and names[i]]
    transaction_slots = [i for i, slot in enumerate(dialogue.slots) if slot in TRANSACTION_SLOTS and names[i]]
    fixed = set()
    property_requested = set()
    claimed, offers, counts, described = {}, {}, {}, {}
    scoped = {}
    for t, item in enumerate(dialogue.turns[:turn+1]):
        system, user = map(preference.normalize, (item.system, item.user))
        if number.RESET.search(user) or preference.REOPEN.search(user):
            fixed.clear()
            property_requested.clear()
            claimed.clear()
            offers.clear()
            counts.clear()
            described.clear()
            scoped.clear()
            continue
        accepted = bool(ACCEPTANCE.search(user)) and not REVISION.search(user)
        if REVISION.search(user):
            counts.clear()
        for slot, event in preference.turn_events(user, system, typed).items():
            if event in ('explicit', 'scoped'):
                claimed[slot] = t
                offers.pop(slot, None)
            else:
                claimed.pop(slot, None)
        for slot in tuple(claimed):
            scope, labels, _ = typed[slot]
            choices = alternatives(user, labels)
            if (len(choices)==1 and t>claimed[slot] and not categorical.INFORMATION.search(user)
                    and not categorical.UNCOMMITTED.search(user)):
                claimed.pop(slot)
                continue
            offered = alternatives(system, labels)
            if (accepted and len(offered)==1 and '?' in system and PREFERENCE_QUESTION.search(system)
                    and not RECAP.search(system) and re.search(rf'\b{scope}\b', preference.mask_values(system, labels))):
                claimed.pop(slot)
            elif t>claimed[slot] and len(offered)==1 and (RECAP.search(system) or DESCRIPTION.search(system)):
                offers[slot] = tuple(sorted(offered))
            elif len(offered)>1:
                offers.pop(slot, None)

        told = {i: recap_count(user, d, u, name) for i, name, d, u in numeric}
        stated = {i: recap_count(system, d, u, name) for i, name, d, u in numeric}
        for slot, _, domain, units in numeric:
            known, v = told[slot]
            sys_known, sys_v = stated[slot]
            owner = owns_count(user, system, units, known, any(v[0] for i, v in told.items() if i!=slot))
            if owner or (RECAP.search(system) and accepted and sys_known):
                fixed.add(slot)
            if sys_v is not None:
                scoped[slot] = domain[sys_v], t
            if v is not None:
                scoped[slot] = domain[v], t

        for slot in property_slots:
            domain, units = dialogue.domains[slot], names[slot]
            if told[slot][0] or ('?' in system and NUMERAL.search(user) and set(TOKEN.findall(system)) & units):
                property_requested.add(slot)
            if DESCRIPTION.search(system) and PROPERTY.search(system) and not RECAP.search(system) and '?' not in system:
                known, value = number.utterance_counts(system, domain, units)
                if known:
                    described[slot] = (value, t)

        for slot in transaction_slots:
            units = names[slot]
            known, _ = told[slot]
            if known:
                counts.pop(slot, None)
                continue
            if RECAP.search(system) and TRANSACTION.search(system) and not DETAIL.search(system):
                _, value = stated[slot]
                if value is not None and accepted:
                    counts[slot] = value, t
            elif '?' in system and NUMERAL.search(user) and set(TOKEN.findall(system)) & units:
                counts.pop(slot, None)

    cross = []
    writable = TRANSACTION_SLOTS | PROPERTY_SLOTS | OTHER_QUANTITIES
    for i, name, domain, _ in numeric:
        if name not in writable or i in fixed:
            continue
        related = tuple(j for j, val in enumerate(domain[2:], 2)
                        if any(i!=slot and val==value and turn-stamp<=2 for slot, (value, stamp) in scoped.items()))
        if related:
            cross.append(Edit(i, 0, related, 'cross_unit_clear', turn))
    return {
        'description_match': tuple(Edit(i, 0, (v,), 'description_match', t)
                                   for i, (v, t) in described.items()
                                   if i not in fixed | property_requested and v is not None and turn-t<=2),
        'description_unowned': tuple(Edit(i, 0, tuple(range(2, len(dialogue.domains[i]))), 'description_unowned', t)
                                     for i, (_, t) in described.items() if i not in fixed | property_requested and turn-t<=2),
        'accepted_count': tuple(Edit(i, v, (0,), 'accepted_count', t) for i, (v, t) in counts.items() if turn-t<=2),
        'explicit_indifference': tuple(Edit(i, typed[i][2], offers[i], 'explicit_indifference', t)
                                       for i, t in claimed.items() if i in offers),
        'cross_unit_clear': tuple(cross),
    }


def apply(table, states, paid, protected, rules):
    """Compile at most one unread write for each possible response."""
    table = np.asarray(table)
    writes = {}
    for e in rules:
        if e.slot!=paid and protected.get(e.slot, e.value)==e.value:
            writes.setdefault((e.slot, e.value), set()).update(e.prior)
    allowed = [np.isin(states[table, i], sorted(prior)) & (states[table, i]!=v) for (i, v), prior in writes.items()]
    if not allowed:
        return table.copy()
    unique = np.sum(allowed, axis=0)==1
    result = table.copy()
    for allowed_rule, (slot, value) in zip(allowed, writes, strict=True):
        mask = allowed_rule & unique
        if mask.any():
            result[mask] = categorical.write_table(table[mask], states, {slot: value})
    return result
