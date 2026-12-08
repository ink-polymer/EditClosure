"""Retain user-owned absolute quantities across independent slot updates."""

from dataclasses import dataclass
import re

import numpy as np

from . import edit_closure_sgd_count_commitment as numeric
from . import edit_closure_sgd_preference_scope as preference
from . import edit_closure_sgd_unread_commitment as earlier
from .edit_closure_dialogue import TOKEN


_ENDS = re.compile(r'([?!;]|\.(?=\D|$)|(?<!\d)\.)')
_CONTRAST = re.compile(r'\b(?:but|however)\b')
_INFO = re.compile(r'\b(?:how many|is it possible|(?:tell me|show me|know|ask|check) (?:whether|if|how|what)|'
                   r'(?:can|may|am i allowed to) (?:bring|carry|take|check)\b|(?:allowed|permitted|included|per person)\b)')
_ASK_START = re.compile(r'^\s*(?:how|what|when|where|which|why|is it|are there|do (?:you|i))\b')
_REQUEST = re.compile(r'\b(?:i|we)\s+(?:really\s+|only\s+|just\s+|actually\s+)?(?:want|need|prefer|require|will have|have)\b|'
                      r'\b(?:looking for|please|book|reserve|find me|show me|search for|make it|there (?:are|will be)|'
                      r'for (?:me|us) to check|(?:for|on behalf of) my group)\b')
_HYPOTHETICAL = re.compile(r'\b(?:if|whether|unless|maybe|might|possibly)\b')
_LOOSE = frozenset(('also', 'and', 'with', 'only', 'just', 'for', 'me', 'us', 'please', 'to', 'check', 'in',
                    'of', 'checked', 'no', 'without'))
_BUILDING_UNITS = re.compile(r'\b(bed|bath)[ -]+(rooms?)\b')
_ARCHIVE_SLOTS = earlier.TRANSACTION_SLOTS | earlier.PROPERTY_SLOTS | earlier.OTHER_QUANTITIES


@dataclass(frozen=True)
class Count:
    value: int
    turn: int
    source: str


def clauses(text):
    parts = _ENDS.split(text)
    for text, ending in zip(parts[::2], [*parts[1::2], ''], strict=True):
        for part in _CONTRAST.split(text):
            if part.strip():
                yield part.strip(), ending


def _zero(clause, domain, units):
    if '0' not in domain[2:]:
        return None
    words = tuple(TOKEN.findall(clause))
    for i, word in enumerate(words[:-1]):
        if word in ('no', 'without') and (words[i+1] in units or words[i+1:i+2]==('checked',)
                                         and i+2<len(words) and words[i+2] in units):
            return domain.index('0')
    return None


def direct(clause, ending, domain, units, name, statement_units):
    """Return a scoped declaration, including an ambiguous revision that invalidates its old value."""
    if _INFO.search(clause) or _HYPOTHETICAL.search(clause):
        return False, None
    intent = bool(_REQUEST.search(clause))
    if not intent and (ending=='?' or _ASK_START.search(clause)):
        return False, None
    words = TOKEN.findall(clause)
    standalone = all(w.isdecimal() or w in statement_units or w in numeric.CARDINALS or w in _LOOSE for w in words)
    if not intent and not standalone:
        return False, None
    known, value = earlier.recap_count(clause, domain, units, name)
    none = _zero(clause, domain, units)
    if none is not None:
        return True, none if not known or value==none else None
    return known, value


def trace(dialogue, stop):
    """Keep the latest explicit quantity for each slot until that slot or the whole task is reset."""
    if not 0<=stop<len(dialogue.turns):
        raise ValueError('The commitment trace requires a valid causal prefix')
    units = earlier.unit_names(dialogue)
    typed = [(i, name, d, units[i]) for i, (name, d) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True))
             if units[i] and name in _ARCHIVE_SLOTS]
    statement_units = frozenset().union(*(scope for _, _, _, scope in typed))
    committed = {}
    mentions = {}
    for t, pair in enumerate(dialogue.turns[:stop+1]):
        user, system = map(preference.normalize, (pair.user, pair.system))
        user, system = (_BUILDING_UNITS.sub(r'\1\2', text) for text in (user, system))
        reset = numeric.RESET.search(user) or preference.REOPEN.search(user)
        if reset:
            committed.clear()
            mentions.clear()
            user = user[reset.end():].lstrip(' .,!;')
            system = ''
        direct_phrases = tuple(clauses(user))
        for i, name, domain, names in typed:
            _, sys_number = earlier.recap_count(system, domain, names, name)
            if sys_number is not None:
                mentions[i] = domain[sys_number], t
            choices = [value for text, mark in direct_phrases
                       for known, value in (direct(text, mark, domain, names, name, statement_units),) if known]
            if choices:
                if len(set(choices))==1 and choices[0] is not None:
                    committed[i] = Count(choices[0], t, 'explicit_user')
                    mentions[i] = domain[choices[0]], t
                else:
                    committed.pop(i, None)
                continue
            reply = earlier.BARE_COUNT.fullmatch(user)
            if reply and '?' in system and earlier.ASK_COUNT.search(system):
                words = frozenset(TOKEN.findall(system))
                requested = [j for j, _, _, name_set in typed if words & name_set]
                if requested == [i]:
                    value = numeric.CARDINALS.get(reply[1], reply[1])
                    if value in domain[2:]:
                        committed[i] = Count(domain.index(value), t, 'explicit_answer')
                        mentions[i] = value, t
                    else:
                        committed.pop(i, None)
                    continue
            if (sys_number is not None and earlier.RECAP.search(system) and earlier.TRANSACTION.search(system)
                    and not earlier.DETAIL.search(system) and earlier.ACCEPTANCE.search(user)
                    and not numeric.OVERRIDE.search(user)):
                committed[i] = Count(sys_number, t, 'accepted_recap')
    return committed, mentions


def edits(dialogue, turn, commitments, mentions):
    modes = {'user_fill': [], 'user_cross_unit': [], 'user_overwrite': [], 'all_overwrite': []}
    for i, c in commitments.items():
        domain = dialogue.domains[i]
        values = tuple(v for v in range(len(domain)) if v!=c.value)
        claim = earlier.Edit(i, c.value, values, c.source, c.turn)
        modes['all_overwrite'].append(claim)
        if c.source=='accepted_recap':
            continue
        others = {value for j, (value, stamp) in mentions.items() if i!=j and turn-stamp<=2}
        conflicting = tuple(v for v in values if v>=2 and str(domain[v]) in others)
        modes['user_fill'].append(earlier.Edit(i, c.value, (0,), c.source, c.turn))
        modes['user_cross_unit'].append(earlier.Edit(i, c.value, (0, *conflicting), c.source, c.turn))
        modes['user_overwrite'].append(claim)
    return modes


def preserves(table, states, paid_support, commitments):
    """Return which committed assignments are invariant over plausible clean responses."""
    visible = table[paid_support] if paid_support.any() else table
    return {i for i, c in commitments.items() if np.all(states[visible, i]==c.value)}
