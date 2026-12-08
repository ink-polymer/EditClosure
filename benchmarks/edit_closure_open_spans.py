"""Extract and rank entity spans from an observable dialogue prefix."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import log1p
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .edit_closure_entities import SLOTS, TAXI, VENUE_REFERENCES, canonical, release_values
from .edit_closure_route_recovery import UNBOUND


TOKENS = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")
BREAK = re.compile(r'[,;:.!?\n]')
PADDING = frozenset('a an the to from at of is was are and or with for in on near please it this that'.split())
SENTENCE = frozenset('i we you can could would do how what where please thank thanks no yes sure hello'.split())
ENTITY_END = frozenset('hotel inn lodge restaurant cafe museum park palace theatre theater church temple gallery market station square tower zoo garden gardens airport university college'.split())
LEFT = (re.compile(r'\b(?:from|pick(?: me)? up(?: at)?|leaving)\s+(?:the\s+)?$', re.I),
        re.compile(r'\b(?:to|drop(?: me)? off(?: at)?|destination(?: is)?|arrive at)\s+(?:the\s+)?$', re.I))
BEFORE = re.compile(r'\b(?:called|named|recommend|book|suggest|name is|located at)\s+(?:the\s+)?$', re.I)
CORRECT = re.compile(r'\b(?:instead|actually|change|switch|rather|different)\b', re.I)


@dataclass(frozen=True)
class Span:
    name: str
    attributes: tuple


@lru_cache(maxsize=8192)
def spans(text):
    """Enumerate token spans by syntax, independent of the fitted name vocabulary."""
    tokens = list(TOKENS.finditer(text))
    candidates = []
    for i, first in enumerate(tokens):
        prefix = text[max(0, first.start()-55):first.start()]
        prior = tokens[i-1].group().casefold() if i else ''
        departures, destinations = (p.search(prefix) is not None for p in LEFT)
        named = BEFORE.search(prefix) is not None
        for j in range(i, min(i+9, len(tokens))):
            last = tokens[j]
            if j > i and BREAK.search(text[tokens[j-1].end():last.start()]):
                break
            words = [token.group() for token in tokens[i:j+1]]
            name = canonical(text[first.start():last.end()])
            if not name or name in UNBOUND:
                continue
            first_word, last_word = words[0].casefold(), words[-1].casefold()
            if first_word in SENTENCE or last_word in SENTENCE or last_word in PADDING:
                continue
            caps = sum(w[0].isupper() and w.casefold() not in PADDING for w in words)
            entity = last_word in ENTITY_END
            if not (caps or entity or departures or destinations or named):
                continue
            following = tokens[j+1].group().casefold() if j+1 < len(tokens) else ''
            right = text[last.end():tokens[j+1].start()] if following else text[last.end():]
            attrs = (len(words), caps/len(words), sum(w.isdigit() for w in words), first_word == 'the',
                     first_word in PADDING and first_word != 'the', entity, departures, destinations, named,
                     i == 0, not following or bool(BREAK.search(right)), following in PADDING,
                     following == 'to', prior in PADDING, bool(TAXI.search(text)), bool(CORRECT.search(text)),
                     *(bool(domain.search(name)) for domain in VENUE_REFERENCES),
                     *(bool(domain.search(text)) for domain in VENUE_REFERENCES))
            candidates.append(Span(name, attrs))
    return tuple(candidates)


@dataclass(frozen=True)
class Candidate:
    name: str
    stamp: int
    probability: float


def visible_prefix(raw, turn):
    """History ends at the current USER message and exposes no annotation values."""
    return tuple((int(r['turn_id']), r['speaker'] == 'USER', r['utterance'])
                 for r in raw['turns'] if int(r['turn_id']) < turn or
                 (int(r['turn_id']) == turn and r['speaker'] == 'USER'))


def samples(prefix):
    latest = prefix[-1][0]
    rows, mentions = [], []
    for stamp, user, text in prefix[-7:]:
        for candidate in spans(text):
            for slot in range(len(SLOTS)):
                rows.append([*candidate.attributes, *(slot == i for i in range(len(SLOTS))),
                             user, stamp == latest, log1p(latest-stamp)])
                mentions.append((slot, candidate.name, stamp))
    return rows, mentions


def fit_spans(raw, eligible):
    rng = np.random.default_rng(7831)
    x, y = [], []
    for dialogue in raw:
        for turn in dialogue['turns']:
            stamp = int(turn['turn_id'])
            if stamp not in eligible[dialogue['dialogue_id']]:
                continue
            rows, mentions = samples(visible_prefix(dialogue, stamp))
            reference = release_values(turn)
            hits = np.asarray([name in reference[slot] for slot, name, _ in mentions], dtype=bool)
            negative = np.flatnonzero(~hits)
            keep = np.r_[np.flatnonzero(hits), rng.choice(negative, min(48, len(negative)), replace=False)]
            x.extend(rows[i] for i in keep)
            y.extend(hits[keep])
    learner = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=27, learning_rate=.09, l2_regularization=1.5,
                                             min_samples_leaf=25, random_state=7831, early_stopping=False)
    return learner.fit(x, y), {'rows': len(y), 'positives': int(sum(y)), 'dialogues': len(raw)}


def predict_spans(model, prefix, limit=5):
    rows, mentions = samples(prefix)
    domains = [dict() for _ in SLOTS]
    if rows:
        probabilities = model.predict_proba(rows)[:, 1]
        for (slot, name, stamp), p in zip(mentions, probabilities, strict=True):
            best = domains[slot].get(name)
            if best is None or (p, stamp) > (best.probability, best.stamp):
                domains[slot][name] = Candidate(name, stamp, float(p))
    return tuple(tuple(sorted(options.values(), key=lambda c: (-c.probability, -c.stamp, c.name))[:limit]) for options in domains)


def field_text_hints(prefix, fields, public_candidates):
    """Only field keys, time, and observable text can imply a missing-slot opportunity."""
    text = {i: ' '+canonical(t)+' ' for i, _, t in prefix}
    hints = defaultdict(dict)
    for field in fields:
        line = text.get(field[1], '')
        for slot, candidates in enumerate(public_candidates):
            for span in candidates:
                if ' '+span.name+' ' in line:
                    hints[field][slot] = span
                    break
    return hints
