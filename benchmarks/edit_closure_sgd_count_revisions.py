"""Accept slot-local quantity revisions and release obsolete user constraints."""

import re

from . import edit_closure_sgd_count_commitment as numeric
from . import edit_closure_sgd_persistent_count as persistent
from . import edit_closure_sgd_preference_scope as preference
from . import edit_closure_sgd_unread_commitment as earlier
from .edit_closure_dialogue import TOKEN


_REVISE = re.compile(r"\b(?:make|change|set) (?:it|that|this)(?: to| be)?\b|"
                     r"\b(?:i|we)(?: (?:will|would)|'ll) (?:be )?(?:need(?:ing)?|want(?:ing)?|like)\b|"
                     r"\b(?:i am|i'm|we are|we're) looking for\b|\b(?:just|only) want\b")
_OFFER_QUERY = re.compile(r'^\s*(?:do you have|are there|could you find|can you find)\b.*\b(?:apartments?|'
                          r'properties|houses?|hotels?|rooms?)\b.*\bwith\b')
_TYPED_WOULD = re.compile(r'^\s*(?:no[, ]+)?(?:i|we) would (?:\d+|' + '|'.join(numeric.CARDINALS) + r')\b')
_AFFIRM = re.compile(r"^\s*(?:yes|yeah|yep|correct|perfect|exactly|agreed|sounds? (?:good|great|fine)|"
                    r"(?:(?:it|that(?: one)?) (?:is|sounds?|looks?)|that's) (?:good|great|fine|right|correct|perfect|interesting|reasonable)|"
                    r"i confirm)\b")
_CONFLICT = re.compile(r"^\s*(?:no|not|actually|wait)\b|\b(?:but|instead|wrong|rather|ca(?:nnot|n't))\b")
_RECAP = re.compile(r'\b(?:confirm|verify|recap)\b|\b(?:is that|is this|does this sound) (?:right|correct|accurate|okay)\b')
_OFFER = re.compile(r'\b(?:i have|we have|i found|we found|available|located|equipped|offers?|i can offer|would you like)\b|'
                    r'\bthere is\b[^.!?]*\b(?:named|called)\b')


def user_event(clause, ending, domain, names, slot, statement_units):
    declared, value = persistent.direct(clause, ending, domain, names, slot, statement_units)
    if declared:
        return declared, value
    revised = _REVISE.search(clause) or _TYPED_WOULD.search(clause)
    offered = _OFFER_QUERY.search(clause) and slot in (*earlier.PROPERTY_SLOTS, 'number_of_beds', 'number_of_rooms')
    if revised or offered:
        return persistent.direct('i want '+clause, ending, domain, names, slot, statement_units)
    return False, None


def trace(dialogue, stop):
    """Track direct repairs, accepted alternative offers and exact booking recaps separately."""
    if not 0 <= stop < len(dialogue.turns):
        raise ValueError('The scope update must refer to a visible turn')
    names = earlier.unit_names(dialogue)
    typed = [(i, name, domain, names[i]) for i, (name, domain) in
             enumerate(zip(dialogue.slots, dialogue.domains, strict=True)) if names[i] and name in persistent._ARCHIVE_SLOTS]
    all_units = frozenset().union(*(unit for _, _, _, unit in typed))
    directed, active, confirmed, mentions = {}, {}, {}, {}
    released = []
    for at, line in enumerate(dialogue.turns[:stop+1]):
        user, system = (persistent._BUILDING_UNITS.sub(r'\1\2', preference.normalize(t)) for t in (line.user, line.system))
        reset = numeric.RESET.search(user) or preference.REOPEN.search(user)
        if reset:
            directed.clear()
            active.clear()
            confirmed.clear()
            mentions.clear()
            user, system = user[reset.end():].lstrip(' .,!;'), ''
        reduced = tuple(persistent.clauses(user))
        response = earlier.BARE_COUNT.fullmatch(user)
        question = set(TOKEN.findall(system))
        asked = tuple(i for i, _, _, unit in typed if unit & question)
        accepted = bool(_AFFIRM.search(user)) and not _CONFLICT.search(user)
        recap = bool(_RECAP.search(system)) and not earlier.DETAIL.search(system)
        for i, name, domain, unit in typed:
            _, offered = earlier.recap_count(system, domain, unit, name)
            if offered is not None:
                mentions[i] = domain[offered], at
            values = {value for text, ending in reduced
                      for known, value in (user_event(text, ending, domain, unit, name, all_units),) if known}
            source = 'explicit_user'
            if not values and response and '?' in system and earlier.ASK_COUNT.search(system) and asked==(i,):
                value = numeric.CARDINALS.get(response[1], response[1])
                values.add(domain.index(value) if value in domain[2:] else None)
                source = 'explicit_answer'
            if values:
                prior = active.get(i)
                if len(values)==1 and None not in values:
                    value, = values
                    claim = persistent.Count(value, at, source)
                    directed[i] = active[i] = claim
                    mentions[i] = domain[value], at
                    if prior is not None and prior.value!=value:
                        confirmed[i] = claim
                else:
                    directed.pop(i, None)
                    active.pop(i, None)
                    confirmed.pop(i, None)
                continue
            if not accepted or offered is None:
                continue
            prior = active.get(i)
            if recap and earlier.TRANSACTION.search(system):
                value = persistent.Count(offered, at, 'accepted_recap')
                if prior is None or prior.value!=offered:
                    active[i] = value
                confirmed[i] = value
            elif prior is not None and prior.value!=offered and _OFFER.search(system):
                # A plain accepted offer can invalidate an old requirement without binding a new one.
                active.pop(i)
                confirmed.pop(i, None)
                released.append((i, at, prior.value, offered))
    return directed, active, confirmed, mentions, released


def updates(dialogue, turn, directed, active, confirmed, mentions):
    explicit = persistent.edits(dialogue, turn, directed, mentions)
    current = persistent.edits(dialogue, turn, active, mentions)
    consistent = {i: c for i, c in confirmed.items() if i in active and active[i].value==c.value}
    controlled = []
    for i, claim in consistent.items():
        alternatives = tuple(value for value in range(len(dialogue.domains[i])) if value!=claim.value)
        controlled.append(earlier.Edit(i, claim.value, alternatives, claim.source, claim.turn))
    extended = [e for e in current['user_cross_unit'] if e.slot not in consistent]
    return {'expanded_fill': explicit['user_fill'], 'expanded_cross_unit': explicit['user_cross_unit'],
            'scoped_cross_unit': current['user_cross_unit'], 'confirmed_overwrite': [*extended, *controlled],
            'scoped_overwrite': current['all_overwrite']}
