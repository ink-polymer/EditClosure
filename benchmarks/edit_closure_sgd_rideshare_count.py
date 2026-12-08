"""Keep a publicly established quantity when switching to the paired ride-share read."""

import re

import numpy as np

from . import edit_closure_sgd_bank_account_roles as closure
from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_persistent_count as persistent
from . import edit_closure_sgd_unread_commitment as unread
from .edit_closure_dialogue import TOKEN


SERVICE = 'RideSharing_1'
COUNT_SLOT = 'number_of_riders'
SHARE_SLOT = 'shared_ride'
UNITS = frozenset(('rider', 'riders', 'person', 'persons', 'people', 'passenger', 'passengers'))
NUM = r'([1-4]|one|two|three|four)'
RIDE = re.compile(r'\b(?:cab|taxi|ride|taxicab)\b')
RESET_RIDE = re.compile(r'\b(?:new|another|different|second) (?:cab|taxi|ride)\b')
RECAP = re.compile(r'\b(?:confirm|reconfirm|recap|verify|is that (?:right|correct))\b|^\s*(?:so|okay,? so)\b')
COUNT_ELISION = re.compile(r'\b(?:cab|taxi|ride|taxicab)\b[^.!?]{0,45}?\bfor\s+'+NUM+
                           r'(?=\s+(?:to|going|heading|please)\b|\s*[?.!,;]|\s*$)')
COUNT_STATEMENT = re.compile(r"\b(?:it is|it's|its|it will be|that is|make it|just)\s+(?:just\s+)?for\s+"+NUM+
                             r'(?=\s+(?:people|persons?|passengers?|riders?|actually|please)\b|\s*[.!?;,]|\s*$)')
COUNT_QUESTION = re.compile(r'\b(?:how many|number of)\s+(?:people|persons?|passengers?|riders?)\b')
CONDITIONAL = re.compile(r'\b(?:if|whether|unless|might|maybe|possibly)\b')
MODES = ('preserve_count', 'write_user_and_read', 'write_recap_and_read')


def proposal(dialogue, stop):
    """Use only the two speakers' text through the current user turn."""
    if dialogue.service != SERVICE or COUNT_SLOT not in dialogue.slots:
        return None
    slot = dialogue.slots.index(COUNT_SLOT)
    domain = dialogue.domains[slot]
    claim = None
    for t, line in enumerate(dialogue.turns[:stop+1]):
        user, system = map(unread.preference.normalize, (line.user, line.system))
        reset = unread.number.RESET.search(user) or unread.preference.REOPEN.search(user) or RESET_RIDE.search(user)
        if reset:
            claim = None
            user, system = user[reset.end():].strip(' .!,?;'), ''
        values, source = set(), 'explicit_user'
        for clause, ending in persistent.clauses(user):
            known, value = revisions.user_event(clause, ending, domain, UNITS, COUNT_SLOT, UNITS)
            if known:
                values.add(value)
            if (not CONDITIONAL.search(clause)
                    and (ending != '?' or RIDE.search(clause) and persistent._REQUEST.search(clause))):
                for text_count in COUNT_STATEMENT.finditer(clause):
                    n = unread.number.CARDINALS.get(text_count[1], text_count[1])
                    if not re.search(r"\b(?:not|never)\b", clause[:text_count.end()]):
                        values.add(domain.index(n) if n in domain[2:] else None)
        reply = unread.BARE_COUNT.fullmatch(user)
        if not values and reply and COUNT_QUESTION.search(system) and '?' in system:
            n = unread.number.CARDINALS.get(reply[1], reply[1])
            values.add(domain.index(n) if n in domain[2:] else None)
            source = 'explicit_answer'
        if values:
            if len(values) == 1 and None not in values:
                claim = unread.Edit(slot, next(iter(values)), tuple(range(len(domain))), source, t)
            else:
                claim = None
            continue
        if not (revisions._AFFIRM.search(user) and not revisions._CONFLICT.search(user)
                and RIDE.search(system) and RECAP.search(system)
                and not CONDITIONAL.search(system) and not unread.DETAIL.search(system)):
            # An unaccepted explicit count correction invalidates the old support.
            tokens = set(TOKEN.findall(user))
            if (unread.REVISION.search(user) and (tokens & UNITS or COUNT_STATEMENT.search(user))
                    and (unread.NUMERAL.search(user) or COUNT_QUESTION.search(system))):
                claim = None
            continue
        known, value = unread.number.utterance_counts(system, domain, UNITS)
        if not known:
            counts = {unread.number.CARDINALS.get(m[1], m[1]) for m in COUNT_ELISION.finditer(system)}
            known = bool(counts)
            if len(counts) == 1:
                n, = counts
                value = domain.index(n) if n in domain[2:] else None
        if known:
            claim = None if value is None else unread.Edit(slot, value, tuple(range(len(domain))), 'accepted_recap', t)
    return claim


def compile_read(slots, grid, dimensions, history, anchors, tables, protected, incumbent, evidence, mode):
    if evidence is None or protected.get(evidence.slot, evidence.value) != evidence.value:
        return incumbent, tables
    candidate = tables
    if mode == 'write_recap_and_read' or mode == 'write_user_and_read' and evidence.source != 'accepted_recap':
        candidate = closure.compile_tables(grid, dimensions, history, anchors, tables, protected, (evidence,))
    elif mode == 'write_user_and_read':
        return incumbent, tables
    paid, stamp = history[incumbent]
    if slots[paid] != COUNT_SLOT:
        return incumbent, candidate
    partner = next((q for q, (i, t) in enumerate(history) if slots[i] == SHARE_SLOT and t == stamp), incumbent)
    if np.all(grid[candidate[partner], evidence.slot] == evidence.value):
        return partner, candidate
    return incumbent, candidate
