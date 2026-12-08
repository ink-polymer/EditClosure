"""Train acquisition directly on report values that distinguish a true challenger."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import edit_closure_frames_challenger as previous
from . import edit_closure_frames_native as native


@dataclass(frozen=True)
class TrainingRow:
    alternatives: tuple
    confirmation: tuple
    labels: tuple
    deceptive: tuple


@dataclass(frozen=True)
class Acquisition:
    vectorizer: DictVectorizer
    direct: LogisticRegression
    pairwise: LogisticRegression
    calibration: LogisticRegression
    legacy_floor: float

    def scores(self, alternatives, confirmation):
        x = self.vectorizer.transform(features(alternatives, confirmation))
        direct = self.direct.decision_function(x)
        paired = self.pairwise.decision_function(x)
        design = np.column_stack((direct, paired, confirmation))
        return self.calibration.predict_proba(design)[:, 1]


def features(alternatives, confirmation):
    duplicates = Counter(c.address for c in alternatives)
    links = Counter(c.link for c in alternatives)
    slots = Counter((c.link, c.address[1]) for c in alternatives)
    return [{**c.features, 'previous_confirmation_gain': float(g),
             'previous_acquisition_estimate': float(g*c.match_probability),
             'predicted_report_match': c.match_probability,
             'address_public_link_support': duplicates[c.address], 'candidate_count_for_link': links[c.link],
             'candidates_with_same_cue': slots[c.link, c.address[1]]}
            for c, g in zip(alternatives, confirmation, strict=True)]


def training_rows(cases, heads):
    assets, state, _, channel, probe, minimum = heads
    for public, history, turn in cases:
        _, _, locked, alternatives = previous.before(public, assets, state, channel, minimum, include_disputed=True)
        if not alternatives:
            continue
        _, truth = native.target(turn, public)
        native_log = {(frame['frame_id'], s): value for frame in history
                      for s, value in native.info(frame['info']).items()}
        labels, deceptive = [], []
        for a in alternatives:
            incumbent = locked[True][1][a.link]
            requested = set(a.signature)
            old = incumbent, a.address[1]
            observed = bool(requested.intersection(native_log.get(a.address, ())))
            # Supervise the read before the report: a gold challenger must
            # report the cue while the incumbent's legal counterpart would not.
            label = a.frame == truth[a.link] and observed and old in native_log and not requested.intersection(native_log[old])
            labels.append(bool(label))
            deceptive.append(observed and a.frame != truth[a.link])
        yield TrainingRow(tuple(alternatives), tuple(previous.gains(probe, alternatives)), tuple(labels), tuple(deceptive))


def fit(train, calibration, old_floor):
    examples = list(train)
    feats, labels, sample = [], [], []
    pair_products, pair_weights = [], []
    for group in examples:
        offset = len(feats)
        feats.extend(features(group.alternatives, group.confirmation))
        labels.extend(group.labels)
        sample.extend(2. if p or d else 1. for p, d in zip(group.labels, group.deceptive, strict=True))
        positives = [i for i, p in enumerate(group.labels) if p]
        negatives = [i for i, p in enumerate(group.labels) if not p]
        negatives.sort(key=lambda i: (group.deceptive[i], group.confirmation[i]), reverse=True)
        # Hard negatives are cheap and relevant: wrong sources that would
        # confirm the same clue or would be preferred by the archived selector.
        negatives = negatives[:16]
        for good in positives:
            for bad in negatives:
                pair_products.append((offset+good, offset+bad))
                pair_weights.append(1./(max(1, len(positives))*max(1, len(negatives))))
    if len(pair_products) < 30:
        raise ValueError('Not enough train-only strict acquisition preferences')
    model_x = DictVectorizer()
    data = model_x.fit_transform(feats)
    direct = LogisticRegression(C=.7, solver='liblinear', random_state=737, max_iter=1000)
    direct.fit(data, labels, sample_weight=sample)
    good, bad = np.asarray(pair_products).T
    diff = data[good]-data[bad]
    pairwise = LogisticRegression(C=3., fit_intercept=False, solver='liblinear', random_state=737, max_iter=1000)
    pairwise.fit(sparse.vstack((diff, -diff)), np.r_[np.ones(diff.shape[0]), np.zeros(diff.shape[0])],
                 sample_weight=np.tile(pair_weights, 2))
    check = list(calibration)
    cx = model_x.transform([r for row in check for r in features(row.alternatives, row.confirmation)])
    conf = [g for row in check for g in row.confirmation]
    cy = [v for row in check for v in row.labels]
    if len(set(cy)) < 2:
        raise ValueError('The disjoint calibration fold needs positive and negative witnesses')
    calibrator = LogisticRegression(C=.5, solver='liblinear', random_state=737)
    calibrator.fit(np.column_stack((direct.decision_function(cx), pairwise.decision_function(cx), conf)), cy)
    report = {'fit_candidate_addresses': len(labels), 'fit_direct_witnesses': sum(labels),
              'fit_hard_negative_witnesses': sum(sum(x.deceptive) for x in examples),
              'fit_pairwise_rank_targets': len(pair_products), 'calibration_candidate_addresses': len(cy),
              'calibration_direct_witnesses': sum(cy), 'fit_frames_with_witnesses': sum(any(r.labels) for r in examples)}
    return Acquisition(model_x, direct, pairwise, calibrator, old_floor), report
