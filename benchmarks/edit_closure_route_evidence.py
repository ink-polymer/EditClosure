"""Rank taxi endpoint names using only mentions in the public dialogue prefix."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import log1p
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .edit_closure_entities import NULLS, TAXI, canonical, matcher, release_values
from .edit_closure_open_spans import ENTITY_END, spans
from .edit_closure_route_recovery import UNBOUND, route_pair


ROLE_CUE = (
    re.compile(r'\b(?:from|pick me up(?: at)?|pick us up(?: at)?|pick up(?: at)?|leaving(?: from)?|departure(?: is)?|pickup(?: is)?) (?:the )?$'),
    re.compile(r'\b(?:to|drop me off(?: at)?|drop us off(?: at)?|drop off(?: at)?|going to|destination(?: is)?|arrive at) (?:the )?$'),
)
ROUTE_WORD = re.compile(r'\b(?:ride|pickup|dropoff|departure|destination|pick me up|drop me off)\b', re.I)
REVISION_WORD = re.compile(r'\b(?:actually|instead|change|switch|correction|rather)\b', re.I)


@dataclass(frozen=True)
class Mention:
    name: str
    stamp: int
    user: bool
    route_context: bool
    correction: bool
    direct: tuple
    pair: tuple
    shape: tuple


@dataclass(frozen=True)
class Endpoint:
    name: str
    probability: float


class RouteEvidence:
    def __init__(self, place_names, venue_names):
        self.place_names = frozenset(place_names)-NULLS
        self.venue_names = tuple(frozenset(names) for names in venue_names)
        self._lookup = matcher(self.place_names)

    def catalog_matches(self, normalized):
        for match in self._lookup.finditer(normalized):
            yield match.group(0), match.start()

    @lru_cache(maxsize=4096)
    def mentions(self, text):
        normalized = canonical(text)
        proposals = defaultdict(set)
        for name, start in self.catalog_matches(normalized):
            proposals[name].add(start)
        pair = route_pair(text)
        literals = {span.name for span in spans(text)}
        if pair is not None:
            literals.update(pair)
        for literal in sorted(literals):
            # Preserve the endpoint boundary of the literal in the visible text.
            # The existing span generator also contributes names outside the lexicon.
            needle = ' '+literal+' '
            padded = ' '+normalized+' '
            position = padded.find(needle)
            while position >= 0:
                proposals[literal].add(position)
                position = padded.find(needle, position+1)
        route_context = bool(TAXI.search(text) or ROUTE_WORD.search(text))
        correction = bool(REVISION_WORD.search(text))
        rows = []
        for name, starts in proposals.items():
            if len(name) <= 1 or name in UNBOUND or name in NULLS:
                continue
            for start in sorted(starts):
                prefix = normalized[max(start-55, 0):start]
                suffix = normalized[start+len(name):].strip().split()
                direct = tuple(pattern.search(prefix) is not None for pattern in ROLE_CUE)
                shape = (not suffix, bool(suffix and suffix[0] in ('to', 'from', 'please', 'and')),
                         name.split()[-1] in ENTITY_END, len(name.split()), name in self.place_names,
                         *(name in group for group in self.venue_names))
                rows.append((name, route_context, correction, direct,
                             tuple(pair is not None and name == pair[i] for i in range(2)), shape))
        return tuple(rows)

    def features(self, prefix):
        latest = prefix[-1][0]
        values = defaultdict(list)
        for stamp, user, text in prefix:
            for name, route, revision, direct, pair, shape in self.mentions(text):
                values[name].append(Mention(name, stamp, user, route, revision, direct, pair, shape))
        names, features = [''], [[1., *([0.] * 29)]]
        for name, rows in sorted(values.items()):
            last = rows[-1]
            attributes = [False, log1p(latest-last.stamp), log1p(len({r.stamp for r in rows})), last.user,
                          last.route_context, last.correction, *last.shape]
            for role in range(2):
                active = [r for r in rows if r.direct[role]]
                bound = [r for r in active if r.user and r.route_context]
                paired = [r for r in rows if r.user and r.pair[role]]
                attributes.extend((bool(active), log1p(latest-active[-1].stamp) if active else 9.,
                                   len({r.stamp for r in active}), bool(bound), bound[-1].correction if bound else False,
                                   log1p(latest-bound[-1].stamp) if bound else 9., bool(paired),
                                   log1p(latest-paired[-1].stamp) if paired else 9.))
            names.append(name)
            features.append(attributes)
        return names, np.asarray(features, dtype=float)


def fit_rankers(extractor, dialogues, eligible, visible_prefix):
    rng = np.random.default_rng(18704)
    features, labels, counts = [[], []], [[], []], [0, 0]
    for dialog in dialogues:
        for turn in dialog['turns']:
            stamp = int(turn['turn_id'])
            if stamp not in eligible[dialog['dialogue_id']]:
                continue
            names, matrix = extractor.features(visible_prefix(dialog, stamp))
            values = release_values(turn)
            for role in range(2):
                outcome = np.asarray([name in values[role+3] for name in names])
                negatives = np.flatnonzero(~outcome)
                # Retain near misses with directional evidence. Random stale names
                # retain support for alternatives outside the immediate request.
                near = negatives[np.argsort(matrix[negatives, 1], kind='stable')[:24]]
                sampled = rng.choice(negatives, min(len(negatives), 40), replace=False)
                keep = np.unique(np.r_[near, sampled, np.flatnonzero(outcome), 0])
                features[role].extend(matrix[keep])
                labels[role].extend(outcome[keep])
                counts[role] += bool(outcome.any())
    models = tuple(HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=20, learning_rate=.07,
                                                min_samples_leaf=30, l2_regularization=2., random_state=18704,
                                                early_stopping=False).fit(x, y)
                   for x, y in zip(features, labels, strict=True))
    stats = {'rows': [len(y) for y in labels], 'positives': [int(sum(y)) for y in labels],
             'covered_training_frames': counts}
    return models, stats


def predict(extractor, models, prefix, depth=4):
    names, matrix = extractor.features(prefix)
    ranked = []
    for model in models:
        probability = model.predict_proba(matrix)[:, 1]
        chosen = np.argsort(-probability, kind='stable')[:depth]
        ranked.append(tuple(Endpoint(names[i], float(probability[i])) for i in chosen))
    return tuple(ranked)
