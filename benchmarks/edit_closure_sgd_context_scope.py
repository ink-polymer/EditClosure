"""Separate price and venue references from terminal SGD commitments."""

from dataclasses import replace
import re

import numpy as np

from .edit_closure_dialogue import TOKEN
from .edit_closure_sgd_conditioned_selection import expected, supported_states
from .edit_closure_sgd_count_commitment import scoped, trace
from .edit_closure_sgd_log_witness import CLAUSE, terminal_bindings
from .edit_closure_sgd_noise_confirmation import confirmed_values, credible_states


MODES = ('price_scope', 'venue_scope', 'context_scope', 'context_veto', 'context_empirical_veto')
PRICE_QUERY = re.compile(
    r"^(?:and\s+)?(?:how (?:much|expensive)\b|(?:what(?:['’]s| is| would| does| do| are)|"
    r"(?:could|can|would) you (?:tell|show) me|(?:please )?tell me)\b.*\b(?:costs?|prices?|fares?|fees?)\b)", re.I)
PRICE_QUOTE = re.compile(r"\b(?:prices?|fares?|fees?|costs?|dollars?|each|apiece|per ticket)\b|[$£€]", re.I)
PRICE_ANSWER = re.compile(r"^(?:the\s+)?(?:ticket\s+)?(?:prices?|fares?|fees?|costs?)\b|(?:[$£€]\s*\d|\b\d+\s+dollars?\b)", re.I)
TRANSACTION = re.compile(r"\b(?:book(?:ed|ing)?|reserv(?:e|ed|ing|ation)|purchas(?:e|ed|ing)|buy|confirm(?:ed|ing)?|order(?:ed|ing)?)\b", re.I)
SEPARATE_REQUEST = re.compile(r'\s*[,;]\s*(?=(?:please |(?:and )?i (?:want|need|would like)\b|(?:and )?(?:book|reserve|buy)\b))', re.I)
VENUES = frozenset(('theater', 'theatre', 'theaters', 'theatres'))
PLACE = frozenset(('where', 'address', 'location', 'located', 'directions', 'parking', 'venue', 'map', 'distance', 'floor'))
PREPOSITION = frozenset(('at', 'in', 'inside', 'outside', 'near', 'beside', 'to', 'from', 'around'))
DETERMINER = frozenset(('a', 'the', 'this', 'that', 'their', 'your', 'our', 'its'))
ARTS = frozenset(('show', 'shows', 'event', 'events', 'production', 'productions', 'performance', 'performances', 'genre', 'category'))


def mask_price(text, *, system):
    kept = []
    for clause in CLAUSE.findall(text):
        for part in SEPARATE_REQUEST.split(clause.strip()):
            information = PRICE_QUERY.search(part) or (system and PRICE_QUOTE.search(part) and PRICE_ANSWER.search(part)
                                                        and not TRANSACTION.search(part))
            if part and not information:
                kept.append(part)
    return ' '.join(kept)


def ground_venue(text):
    """Map clear place-denoting theatre mentions to a non-category noun."""
    spans = []
    for clause in CLAUSE.finditer(text):
        tokens = list(TOKEN.finditer(clause[0]))
        words = [m[0].casefold() for m in tokens]
        for i, word in enumerate(words):
            if word not in VENUES or i+1 < len(words) and words[i+1] in ARTS:
                continue
            before = i-1
            if before >= 0 and words[before] in DETERMINER:
                before -= 1
            place = PLACE.intersection(words[max(0, i-6):i+4])
            if place or before >= 0 and words[before] in PREPOSITION:
                spans.append((clause.start()+tokens[i].start(), clause.start()+tokens[i].end()))
    for start, end in reversed(spans):
        text = text[:start]+'venue'+text[end:]
    return text


def project(dialogue, *, price, venue):
    from_venue = venue and any(name in ('category', 'event_type') and VENUES.intersection(values)
                               for name, values in zip(dialogue.slots, dialogue.domains, strict=True))

    def text(value, system):
        if price:
            value = mask_price(value, system=system)
        return ground_venue(value) if from_venue else value

    return replace(dialogue, turns=tuple(replace(t, system=text(t.system, True), user=text(t.user, False)) for t in dialogue.turns))


def scopes(dialogue, turn, states, witness, *, price=False, venue=False):
    visible = project(dialogue, price=price, venue=venue) if price or venue else dialogue
    evidence, _ = terminal_bindings(visible, turn, only_requests=True)
    explicit = scoped(states, np.ones(len(states), dtype=bool), evidence)
    bindings = confirmed_values(witness(visible, turn))
    original = credible_states(states, explicit, bindings)
    terminal, _ = trace(visible, turn)
    return original, scoped(states, original, terminal[1])


def selection(states, scope, tables, supports, laws, baseline, margin, rate):
    permitted = [supported_states(t, s, scope) for t, s in zip(tables, supports, strict=True)]
    allowed = [permitted[baseline] <= candidate for candidate in permitted]
    forecasts = np.asarray([expected(channel, table, mask, joint, independent, scope, rate)
                            for (channel, joint, independent), table, mask in zip(laws, tables, supports, strict=True)])
    gain = (forecasts[:, 1:]-forecasts[baseline, 1:]).min(axis=1)
    q = max((i for i, ok in enumerate(allowed) if ok), key=gain.__getitem__)
    return q if gain[q] > margin else baseline, allowed, gain
