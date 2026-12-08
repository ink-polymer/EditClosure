"""Bind Boolean schema values to public, slot-specific dialogue evidence."""

from collections import defaultdict
from dataclasses import dataclass
import re

import numpy as np

from .edit_closure_dialogue import TOKEN
from .edit_closure_sgd_count_commitment import RESET


CONCEPTS = {
    'add_insurance': ('insurance',),
    'additional_luggage': ('luggage', 'baggage', 'extra bags', 'extra luggage', 'checked baggage'),
    'trip_protection': ('trip protection', 'travel protection', 'travel insurance', 'insurance'),
    'is_nonstop': ('nonstop', 'non stop', 'direct flight'),
    'is_redeye': ('red eye', 'redeye', 'overnight flight'),
    'arrives_next_day': ('next day', 'following day'),
    'refundable': ('refundable', 'refund'),
    'furnished': ('furnished',),
    'pets_allowed': ('pets', 'pet friendly'),
    'pets_welcome': ('pets', 'pet friendly'),
    'has_wifi': ('wifi', 'wi fi', 'wireless internet'),
    'has_garage': ('garage',),
    'in_unit_laundry': ('in unit laundry', 'laundry in the unit'),
    'has_laundry_service': ('laundry service', 'laundry'),
    'smoking_allowed': ('smoking', 'smoke'),
    'subtitles': ('subtitles', 'captions'),
    'serves_alcohol': ('alcohol', 'alcoholic drinks'),
    'has_live_music': ('live music',),
    'has_seating_outdoors': ('outdoor seating', 'seating outdoors', 'outside seating'),
    'has_vegetarian_options': ('vegetarian options', 'vegetarian food', 'vegetarian'),
    'shared_ride': ('shared ride', 'shared car', 'ride share'),
    'is_unisex': ('unisex',),
    'offers_cosmetic_services': ('cosmetic services', 'cosmetic dentistry'),
    'good_for_kids': ('kid friendly', 'child friendly', 'good for kids', 'suitable for children'),
    'free_entry': ('free entry', 'free admission', 'admission fee', 'entry fee', 'entrance fee'),
    'private_visibility': ('private', 'private transaction'),
}
CLAUSES = re.compile(r'[^.!?]+[.!?]*')
CONTRAST = re.compile(r'\b(?:but|however|rather|instead)\b|,\s*(?=(?:and\s+)?i\s+)', re.I)
NEGATIVE = frozenset(('no', 'not', 'never', 'without', 'skip', 'decline', 'neither'))
REQUEST = frozenset(('need', 'want', 'require', 'prefer', 'with', 'include', 'add', 'have', 'carry', 'possess',
                     'allow', 'allows', 'offer', 'offers', 'book', 'bring', 'seek', 'find', 'request'))
PAID_ENTRY = frozenset(('admission fee', 'entry fee', 'entrance fee'))
CONDITIONAL = re.compile(r"\b(?:if|whether|might|maybe|unless|don't care|does not matter|no preference)\b", re.I)
INFORMATION = re.compile(r'^\s*(?:how|when|where|what|who|is|are|does|do|can you tell|could you tell)\b', re.I)
POLAR = re.compile(r'\b(?:do|does|did|would|will|could|can|should|shall|are|is|have)\s+(?:you|i|it|we|they|there|this)\b', re.I)
ALTERNATIVE = re.compile(r'\bor\b', re.I)
JOINT_QUESTION = re.compile(r'\band\s+(?:that|(?:also\s+)?(?:do|does|would|will|could|can|should|shall|are|is|have)'
                            r'\s+(?:you|i|it|we|they|there|this))\b', re.I)
YES = re.compile(r"^\s*(?:yes|yeah|yep|sure|okay|ok|correct|exactly|great|perfect|that(?: is|'s) (?:right|fine|correct|good)|"
                 r"it is (?:good|fine|nice)|please (?:do|proceed))\b", re.I)
NO = re.compile(r'^\s*(?:no|nope|not now|i (?:do not|dont) (?:need|want|have))\b', re.I)
RECAP = re.compile(r'\b(?:please (?:verify|confirm|check)|(?:want|need|like) (?:you )?to confirm|your confirmation|'
                   r'kindly (?:verify|ensure|confirm)|to confirm|booked|reserved|confirmation)\b', re.I)


@dataclass(frozen=True)
class Claim:
    value: int
    source: str
    turn: int


def words(text):
    return tuple(TOKEN.findall(re.sub(r"n['’]t\b", ' not', text.casefold())))


def concepts(dialogue):
    return {i: tuple((term, words(term)) for term in CONCEPTS[slot])
            for i, (slot, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True))
            if set(domain[2:]) == {'true', 'false'} and slot in CONCEPTS}


def positions(text, names):
    result = []
    for term, tokens in names:
        result.extend((i, i+len(tokens), term) for i in range(len(text)-len(tokens)+1)
                      if text[i:i+len(tokens)] == tokens)
    return result


def assertions(text, anchors, *, recap=False):
    """Return only unambiguous statements in the clauses that name the slot."""
    votes = defaultdict(set)
    for sentence in CLAUSES.findall(text):
        if sentence.endswith('?') or CONDITIONAL.search(sentence) or (not recap and INFORMATION.search(sentence)):
            continue
        for clause in CONTRAST.split(sentence):
            tokens = words(clause)
            regions = {i: positions(tokens, terms) for i, terms in anchors.items()}
            for i, found in regions.items():
                for left, right, term in found:
                    if any(a <= left < b or left <= a < right for j, rest in regions.items() if j != i for a, b, _ in rest):
                        continue
                    earlier = tokens[max(0, left-6):left]
                    later = tokens[right:right+3]
                    blocked = NEGATIVE.intersection(earlier) or any(
                        later[k] in ('not', 'never') and k+1 < len(later) and later[k+1] in
                        ('allowed', 'included', 'needed', 'required', 'available') for k in range(len(later)))
                    if blocked or REQUEST.intersection(earlier) or 'free' in tokens[max(0, left-2):right+1] or recap:
                        votes[i].add(bool(blocked) if term in PAID_ENTRY else not blocked)
    return {i: vote.pop() for i, vote in votes.items() if len(vote) == 1}


def trace(dialogue, turn, *, confirmed=False):
    anchors = concepts(dialogue)
    retained = {}
    for t, item in enumerate(dialogue.turns[:turn+1]):
        if RESET.search(item.user):
            retained.clear()
            continue
        positive = bool(YES.search(item.user))
        negative = bool(NO.search(re.sub(r"\bdon['’]t\b", 'do not', item.user, flags=re.I)))
        questions = [c for c in CLAUSES.findall(item.system) if c.endswith('?')]
        polar = defaultdict(set)
        for phrase in questions:
            if not POLAR.search(phrase) or ALTERNATIVE.search(phrase):
                continue
            # A denial of the conjunction does not identify the denied conjunct.
            if negative and JOINT_QUESTION.search(phrase):
                continue
            for slot, value in assertions(phrase.rstrip('?'), anchors, recap=True).items():
                polar[slot].add(value)
        direct = assertions(item.user, anchors)
        if confirmed and positive and RECAP.search(item.system):
            for slot, value in assertions(item.system, anchors, recap=True).items():
                if slot not in direct and slot not in polar:
                    retained[slot] = Claim(dialogue.domains[slot].index(str(value).lower()), 'recap', t)
        if len(polar) == 1 and positive != negative and not CONDITIONAL.search(item.user):
            (slot, supported), = polar.items()
            if len(supported) == 1:
                proposition, = supported
                value = dialogue.domains[slot].index(str(proposition == positive).lower())
                retained[slot] = Claim(value, 'answer', t)
        for slot, value in direct.items():
            retained[slot] = Claim(dialogue.domains[slot].index(str(value).lower()), 'direct', t)
    return retained


def repair_tables(states, tables, scope, direct, confirmed, turn):
    """Complete explicit edits within the old closed state space."""
    scoped = states[scope]
    pinned = {i: int(col[0]) for i, col in enumerate(scoped.T) if (col == col[0]).all()}
    patches = {'role_edit': pinned, 'boolean_direct': {i: c.value for i, c in direct.items()},
               'boolean_confirmed': {i: c.value for i, c in confirmed.items()}}
    patches['combined'] = {**patches['boolean_confirmed'], **pinned}
    patches['boolean_guarded'] = {i: c.value for i, c in direct.items()
                                  if c.turn == turn or c.source == 'answer'}
    patches['boolean_guarded_confirmed'] = {i: c.value for i, c in confirmed.items()
                                            if c.turn == turn or c.source in ('answer', 'recap')}
    changes = {}
    all_ids = np.unique(np.concatenate(tables))
    index = {tuple(v): i for i, v in enumerate(states)}
    for name, patch in patches.items():
        if name.startswith('boolean_'):
            patch = {i: value for i, value in patch.items() if pinned.get(i, value) == value}
        lookup = np.arange(len(states))
        for old in all_ids:
            values = states[old].copy()
            for slot, value in patch.items():
                values[slot] = value
            lookup[old] = index.get(tuple(values), old)
        changes[name] = [lookup[table] for table in tables]
    return changes
