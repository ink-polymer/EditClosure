"""Infer relative place references using only the public dialogue prefix."""

from collections import Counter
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import benchmark_edit_closure_relative_venue as previous
from .edit_closure_entities import VENUES, canonical, release_values


LOCATION = re.compile(r'\b(?:near(?:by)?|around|next to|close to|surrounding|walking distance|'
                      r'by the side of|in the vicinity of|beside)\b', re.I)
ANAPHORA = re.compile(r'\b(?:among|of|in|from) (?:these|those|the above)\b|\b(?:over there|in that area)\b', re.I)
ATTRIBUTE = re.compile(r'\b(?:address|phone|telephone|located|location|license plate|coordinates)\b', re.I)
FILTERS = tuple(re.compile(r'\b(?:' + cue + r')\b', re.I) for cue in (
    'lowest price|minimum price|room rates?|rooms? (?:at|for|with)|hot water|wake.up service|breakfast|wifi|wifii',
    'per capita|can eat|want to eat|consumption|serves|dishes|signature|yuan per person',
    'tickets?|fares?|duration|tour|play(?:ing)? for|stay for|to visit|free admission',
))
GENERIC_FILTER = re.compile(r'\b(?:rating|rated|score|points|price|yuan|free|hours?|between)\b', re.I)
TAXI = re.compile(r'\b(?:taxi|cab|license plate|rental car)\b', re.I)
CLAUSE = re.compile(r'[!?;]|(?<!\d)\.(?!\d)')


def task_order(prefix):
    """Number typed public search introductions, including taxi requests."""
    order = {}
    for _, user, line in prefix:
        if not user:
            continue
        if TAXI.search(line) or previous.directed.witness.CAR.search(line):
            order.setdefault(3, len(order) + 1)
            continue
        for clause in CLAUSE.split(line):
            if LOCATION.search(clause) or ATTRIBUTE.search(clause):
                continue
            domain = {i for i, kind in enumerate(previous.KINDS[:3]) if kind.search(clause)}
            if not domain:
                domain = {i for i, cue in enumerate(FILTERS) if cue.search(clause)}
            search = previous.REQUEST.search(clause) or GENERIC_FILTER.search(clause)
            if search and len(domain) == 1:
                order.setdefault(next(iter(domain)), len(order) + 1)
    return order


def evidence(prefix, extractor):
    """Build features only for possible relative goal events."""
    current = prefix[-1][2]
    linked, past, anaphora = LOCATION.search(current), None, bool(ANAPHORA.search(current))
    if not linked:
        for _, _, line in reversed(prefix[-6:-1]):
            if match := LOCATION.search(line):
                past = line[match.end():]
                break
        if not (past and anaphora):
            return
    left, right = (current[:linked.start()], current[linked.end():]) if linked else (current, past)
    typed = previous.previous.typed_mentions(extractor, right)
    anchor = {i for i, names in enumerate(typed) if names}
    anchor_types = {i for i, kind in enumerate(previous.KINDS[:3]) if kind.search(right)}
    if not anchor and right:
        # The right context may start with a typed generic reference.
        first_words = ' '.join(right.split()[:4])
        anchor = {i for i, kind in enumerate(previous.KINDS[:3]) if kind.search(first_words)}
    order = task_order(prefix[:-1])
    request = bool(previous.REQUEST.search(current))
    generic = bool(GENERIC_FILTER.search(current))
    filters = [bool(expr.search(current)) for expr in FILTERS]
    target = {i for i, kind in enumerate(previous.KINDS[:3]) if kind.search(left) or filters[i]}
    for i in range(3):
        if (not generic and not filters[i]) or i not in target:
            continue
        other_anchors = anchor - {i}
        j = next(iter(anchor)) if len(anchor) == 1 else next(iter(other_anchors)) if len(other_anchors) == 1 else None
        order_id = order.get(j, 0)
        old = previous.structure(prefix, i, extractor)
        view = {k: v for k, v in old.items() if 'prefix_length' not in k}
        view.update({'slot': str(i), 'explicit_location': bool(linked), 'anaphora': anaphora, 'request': request,
                     'generic_filter': generic, 'specific_filter': filters[i], 'other_filters': sum(filters) - filters[i],
                     'target_on_left': bool(previous.KINDS[i].search(left)), 'targets': str(len(target)),
                     'target_is_anchor': i in anchor, 'anchor_domain': str(j), 'anchor_candidates': str(len(anchor)),
                     'anchor_visible_type': bool(anchor_types), 'anchor_order': str(order_id),
                     'typed_anchor': any(typed), 'anchor_name_length': min(len(canonical(right).split()), 12) / 12,
                     'has_taxi': 3 in order, 'tasks': str(len(order)), 'turn': min(prefix[-1][0], 20) / 20,
                     'asks_attribute': bool(ATTRIBUTE.search(current))})
        yield i, view, order_id


def fit(receipts, raw, extractor):
    examples, labels, totals = [], [], Counter()
    for key, turn in sorted(receipts):
        dialogue = raw[key]
        prefix = previous.directed.visible_prefix(dialogue, turn)
        reference = release_values(dialogue['turns'][turn])
        gold = [previous.relation_id(names, i) for i, names in enumerate(reference[:3])]
        totals['positive'] += sum(y > 0 for y in gold)
        for slot, view, _ in evidence(prefix, extractor):
            examples.append(view)
            labels.append(gold[slot])
    y = np.asarray(labels)
    positive = y > 0
    vec = DictVectorizer()
    x = vec.fit_transform(examples)
    event = LogisticRegression(C=.5, max_iter=300).fit(x, positive)
    ids = LogisticRegression(C=.5, max_iter=300).fit(x[positive], y[positive])
    info = {'eligible': len(y), 'eligible_positive': int(positive.sum()), 'total_positive': totals['positive'],
            'eligible_by_label': dict(sorted(Counter(map(int, y)).items()))}
    return (vec, event, ids), info


def predict(prefix, extractor, model):
    items = list(evidence(prefix, extractor))
    if not items:
        return {}
    vec, event, ids = model
    x = vec.transform(view for _, view, _ in items)
    probability = event.predict_proba(x)[:, 1]
    identifiers = ids.predict(x)
    return {i: (float(p), int(k), ordinal) for (i, _, ordinal), p, k in zip(items, probability, identifiers, strict=True)}


def choices(prediction, turn, threshold, use_ordinal):
    result = [None] * 3
    for slot, (event, learned, ordinal) in prediction.items():
        identifier = (ordinal or learned) if use_ordinal else learned
        if event >= threshold:
            result[slot] = turn, f'appearing in {VENUES[slot]}s near id {identifier}'
    return tuple(result)


def grounded_choices(prefix, extractor, proposed):
    """Retain only named anchors, then exclude a same-domain ambiguity witness."""
    view = {i: row for i, row, _ in evidence(prefix, extractor)}
    named = tuple(item if item and view[i]['typed_anchor'] and view[i]['anchor_candidates'] == '1' else None
                  for i, item in enumerate(proposed))
    route = previous.directed.witness.request(prefix[:-1], prefix[-1][0] - 1)
    ambiguous = set()
    if route is not None:
        first, second = route[1]
        ambiguous = {str(i) for i, known in enumerate(extractor.venue_counts) if first in known and second in known}
    supported = tuple(item if item and view[i]['anchor_domain'] not in ambiguous else None
                      for i, item in enumerate(named))
    return named, supported
