"""Rank public historical venues for an acknowledged pickup fragment."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log1p
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import edit_closure_route_fragment_anchor as fragment
from .edit_closure_entities import canonical


METHODS = ('unique_accepted', 'most_recent', 'learned', 'learned_majority')
FEATURES = ('abstain', 'menu_size_for_abstain', 'type_count_for_abstain', 'accepted_count_for_abstain',
            'address_age', 'later_than_pickup', 'newest_address', 'newest_of_type', 'has_explicit_offer',
            'accepted_offer', 'address_user_turn', 'last_user_mention', 'last_system_mention',
            'user_mention_count', 'system_mention_count', 'recently_made_named_choice',
            *(f'type_{a}_to_{b}' for a in range(3) for b in range(3)))
RIDGE = .01
OFFER_PREFIX = re.compile(r'(?:(?:you|to you|everyone to|take (?:a friend|you) to|'
                          r'(?:dine|eat|stay) (?:at|in)|visit|go to)(?: the| a)?|the)')
OFFER_SUFFIX = re.compile(r'(?:to (?:live|play|stay|visit)|'
                          r'with (?:a ticket price|per capita consumption) of \d+(?: \d+)? yuan|'
                          r'for (?:\d+(?: \d+)? yuan(?: per person)?|this [a-z ]+))')


@dataclass(frozen=True)
class Choice:
    domain: int
    name: str
    addresses: tuple


def offer_name(raw, declared, vocab):
    """Remove conversational scaffolding only around a unique licensed name."""
    if raw in vocab:
        return raw
    candidates = []
    for name in declared & vocab.keys():
        occurrence = re.fullmatch(rf'(?:(.*?) )?{re.escape(name)}(?: (.*))?', raw)
        if occurrence is None:
            continue
        prefix, suffix = occurrence.groups()
        if (prefix is None or OFFER_PREFIX.fullmatch(prefix)) and (suffix is None or OFFER_SUFFIX.fullmatch(suffix)):
            candidates.append(name)
    return candidates[0] if len(candidates) == 1 else raw


def bank(prefix, fields, extractor, pickup, origin, *, normalize_offers=False):
    """Build menus using only the state before the fragment was spoken."""
    context = tuple(entry for entry in prefix if entry[0] < pickup.stamp)
    lines = {t: canonical(text) for t, _, text in context}
    available = tuple(q for q in fields if q[1] in lines)
    if not available:
        features = np.zeros((1, len(FEATURES)))
        features[0, 0] = 1.
        return (None,), features, {'unique_accepted': 0, 'most_recent': 0}
    declared, offers = fragment.earlier.proven_venues(context, available, lines, extractor)
    by_address = defaultdict(set)
    for name, addresses in declared.items():
        for q in addresses:
            by_address[q].add(name)
    names = {q: offer_name(n, by_address[q], extractor.venue_counts[q[0]]) if normalize_offers else n
             for q, n in offers.items()}
    supported = defaultdict(list)
    for q in available:
        candidates = by_address[q]
        name = names.get(q) or (next(iter(candidates)) if len(candidates) == 1 else None)
        if name and not fragment.pair.witness.same_name(name, origin.surface):
            supported[q[0], name].append(q)
    selection = tuple(Choice(d, n, tuple(sorted(options))) for (d, n), options in sorted(supported.items()))
    accepted = fragment.accepted_offers(context, names, pickup.stamp)
    accepted_other = {i: v for i, v in accepted.items() if i != origin.addresses[0][0]
                      and not fragment.pair.witness.same_name(v.surface, origin.surface)}
    atype = origin.addresses[0][0]
    newest = [max(q[1] for q in c.addresses) for c in selection]
    recent = {}
    for c, stamp in zip(selection, newest, strict=True):
        recent[c.domain] = max(stamp, recent.get(c.domain, -1))
    latest = max(recent.values(), default=-1)
    origin_stamp = max(q[1] for q in origin.addresses)
    users = {i for i, user, _ in context if user}
    seen = fragment.pair.witness.route.names.mentions
    matrix = [[1., log1p(len(selection)), len(recent), len(accepted_other), *([0.]*(len(FEATURES)-4))]]
    baseline = {'unique_accepted': 0, 'most_recent': 0}
    if selection:
        baseline['most_recent'] = 1+int(np.argmax(newest))
    for i, (c, stamp) in enumerate(zip(selection, newest, strict=True), 1):
        mentioned = [[t for t, line in lines.items() if (t in users) == user and seen(line, c.name)] for user in (True, False)]
        ages = [1./(1.+pickup.stamp-max(m)) if m else 0. for m in mentioned]
        corroborated = c.domain in accepted and accepted[c.domain].surface == c.name
        if len(accepted_other) == 1 and c.domain in accepted_other and corroborated:
            baseline['unique_accepted'] = i
        cells = [0., 0., 0., 0., 1./(1.+pickup.stamp-stamp), stamp > origin_stamp,
                 stamp == latest, stamp == recent[c.domain], any(names.get(q) == c.name for q in c.addresses),
                 corroborated, stamp in users, *ages, *(log1p(len(m)) for m in mentioned),
                 bool(mentioned[0] and (not mentioned[1] or max(mentioned[0]) > max(mentioned[1])))]
        cells.extend(float(atype == a and c.domain == b) for a in range(3) for b in range(3))
        matrix.append(cells)
    return (None, *selection), np.asarray(matrix), baseline


def fit(records):
    """Learn one normalized decision per request, including the abstain alternative."""
    lengths = [len(r['features']) for r in records]
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    groups = np.repeat(np.arange(len(records)), lengths)
    target = starts + np.asarray([r['target'] for r in records])
    design = np.concatenate([np.asarray(r['features']) for r in records], axis=0)
    times = Counter(r['dialogue'] for r in records)
    weights = np.asarray([1./times[r['dialogue']] for r in records])
    weights /= weights.sum()

    def loss(beta):
        logits = design @ beta
        peak = np.maximum.reduceat(logits, starts)
        centered = np.exp(logits-peak[groups])
        total = np.add.reduceat(centered, starts)
        objective = weights @ (peak+np.log(total)-logits[target]) + .5*RIDGE*float(beta @ beta)
        gradient = design.T @ (weights[groups]*centered/total[groups])-design[target].T @ weights + RIDGE*beta
        return objective, gradient

    fitted = minimize(loss, np.zeros(len(FEATURES)), jac=True, method='L-BFGS-B', options={'gtol': 1e-10, 'ftol': 1e-13})
    if not fitted.success:
        raise ValueError(f'Destination fit failed: {fitted.message}')
    return fitted.x


def predict(features, coefficients, baseline):
    probability = softmax(np.asarray(features) @ coefficients)
    candidate = int(probability.argmax())
    return {**baseline, 'learned': candidate, 'learned_majority': candidate if probability[candidate] > .5 else 0}, probability
