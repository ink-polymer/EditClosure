"""Rank legal reads by their additional gated source corrections over an anchor."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from . import edit_closure_frames_challenger as decoder


def describe(alternatives, margin):
    available = [(c, g) for c, g in alternatives if g > margin]
    best = max(alternatives, key=lambda p: p[0].match_probability * max(p[1], 0.), default=None)
    return {
        'nominations': len(alternatives),
        'admissible_nominations': len(available),
        'best_confirmation_gain': max((g for _, g in alternatives), default=0.),
        'admissible_confirmation_mass': sum(c.match_probability for c, _ in available),
        'estimated_source_gain': sum(c.match_probability * g for c, g in available),
        'estimated_report_match': max((c.match_probability for c, _ in available), default=0.),
        **({**best[0].features, 'best_proposal_gain': best[1]} if best is not None else {}),
    }


def options(fallback, candidates, anchor, anchor_floor, margin):
    old, targeted = decoder.legacy_address(fallback, candidates, anchor, anchor_floor)
    by_address = defaultdict(list)
    for c, gain in candidates:
        by_address[c.address].append((c, gain))
    by_address.setdefault(fallback, [])
    reference = describe(by_address[old], margin)
    choices = {}
    for address, proposals in by_address.items():
        if address == old:
            continue
        observed = describe(proposals, margin)
        choices[address] = {
            **observed,
            **{f'anchor_{key}': v for key, v in reference.items()},
            **{f'difference_{key}': float(v) - float(reference.get(key, 0.)) for key, v in observed.items()},
            'same_frame_as_anchor': address[0] == old[0],
            'same_field_as_anchor': address[1] == old[1],
            'is_original_fallback': address == fallback,
            f'field={address[1]}': 1,
            f'anchor_field={old[1]}': 1,
        }
    return old, targeted, choices


@dataclass(frozen=True)
class ReadUtility:
    anchor: object
    anchor_floor: float
    source_margin: float
    vectorizer: DictVectorizer
    regressor: Ridge

    def score(self, features):
        return self.regressor.predict(self.vectorizer.transform(features))

    def choose_address(self, fallback, candidates, floor):
        old, targeted, choices = options(fallback, candidates, self.anchor, self.anchor_floor, self.source_margin)
        if choices:
            estimates = self.score(list(choices.values()))
            best = int(np.argmax(estimates))
            if estimates[best] > floor:
                address = list(choices)[best]
                return address, any(c.address == address for c, _ in candidates)
        return old, targeted


def fit(examples, anchor, anchor_floor, margin, weight):
    features = [item['features'] for item in examples]
    outcome = np.array([item['source_delta'] for item in examples])
    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform(features)
    per_frame = defaultdict(int)
    for row in examples:
        per_frame[tuple(row['key'])] += 1
    sample_weight = np.array([(weight if abs(y) > 1e-10 else 1.) / per_frame[tuple(row['key'])]
                              for row, y in zip(examples, outcome, strict=True)])
    regressor = Ridge(alpha=4., solver='lsqr', max_iter=2000)
    regressor.fit(x, outcome, sample_weight=sample_weight)
    return ReadUtility(anchor, anchor_floor, margin, vectorizer, regressor)
