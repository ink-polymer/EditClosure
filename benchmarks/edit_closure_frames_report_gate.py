"""Estimate the value of rebinding after a single cue-matching report."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import edit_closure_frames_challenger as engine
from . import edit_closure_frames_native as native


@dataclass(frozen=True)
class GatedConfirmation(engine.Confirmation):
    report_gate: object = None


def features(public, value, c, old_gain, pending):
    slot = c.address[1]
    cue, report = set(c.signature), set(value)
    hit = cue & report
    f, old = c.frame, c.incumbent
    alternative = set(public.bank[f].get(slot, ()))
    incumbent = set(public.bank.get(old, {}).get(slot, ()))
    competing = [r for r in pending if r.link == c.link and r.address[1] == slot and r.frame != f]
    matches = [r for r in competing if hit.intersection(public.bank[r.frame].get(slot, ()))]
    link = public.links[c.link]
    other = {s: set(v) for s, v in link.cues.items() if s != slot}
    def corroboration(frame):
        bank = public.bank.get(frame, {})
        return sum(bool(values.intersection(bank.get(s, ()))) for s, values in other.items())
    alt_support, old_support = corroboration(f), corroboration(old)
    return {**c.features, 'old_gain': old_gain, 'exact_requested': report == cue,
            'requested_fraction': len(hit) / len(cue), 'reported_fraction': len(hit) / len(report),
            'agrees_with_public_alternative': bool(report & alternative),
            'agrees_with_public_incumbent': bool(report & incumbent),
            'separates_public_sources': bool(hit & alternative) and not bool(hit & incumbent),
            'public_rival_matches': len(matches), 'public_rival_count': len(competing),
            'rival_max_prior': max((r.features['prior_alternative'] for r in matches), default=0.),
            'other_cue_advantage': alt_support - old_support,
            'rival_cue_advantage': alt_support - max((corroboration(r.frame) for r in competing), default=0),
            'prior_disadvantage': c.features['prior_incumbent'] - c.features['prior_alternative'],
            'recency_advantage': c.features['alt_public_recency'] - c.features['incumbent_public_recency'],
            'similarity_advantage': c.features['alt_public_similarity'] - c.features['incumbent_public_similarity'],
            'shared_offer_and_ambiguous': bool(matches) and c.features['same_offer_turn']}


def examples(cases, heads, floor):
    assets, state, _, channel, probe, minimum = heads
    rows, receipt = [], Counter()
    for public, past, turn in cases:
        _, gold = native.target(turn, public)
        if not any(gold):
            continue
        fallback, _, _, pending = engine.before(public, assets, state, channel, minimum,
                                                include_disputed=probe.include_disputed)
        actual_q, _, _ = engine.select(fallback, pending, probe, floor)
        for c, g in zip(pending, engine.gains(probe, pending), strict=True):
            truth = gold[c.link]
            if not truth:
                continue
            clean = native.read_log(past, c.address)
            role = 'alternative' if c.frame == truth else 'incumbent' if c.incumbent == truth else 'neither'
            alphabet = set(assets[-1].get(c.address[1], (native.EMPTY,)))
            cue = set(c.signature)
            if cue.intersection(clean):
                receipt['clean_' + role] += 1
                if actual_q == c.address:
                    receipt['purchased_clean_' + role] += 1
            for value in sorted(alphabet | {clean}):
                if not cue.intersection(value):
                    continue
                mass = .75 * (value == clean) + .25 * (value in alphabet) / len(alphabet)
                rows.append((features(public, value, c, g, pending), role, mass, actual_q == c.address))
    return rows, dict(receipt)


@dataclass(frozen=True)
class Gate:
    vectorizer: DictVectorizer
    estimator: object
    temperature: float
    mix: float = 1.

    def rescore(self, public, value, eligible, pending):
        x = self.vectorizer.transform([features(public, value, c, g, pending) for c, g in eligible])
        logits = np.log(np.maximum(self.estimator.predict_proba(x), 1e-12))
        p = softmax(logits / self.temperature, axis=1)
        labels = list(self.estimator.classes_)
        net = p[:, labels.index('alternative')] - p[:, labels.index('incumbent')]
        return [(c, float(self.mix * s + (1. - self.mix) * g)) for (c, g), s in zip(eligible, net, strict=True)]


def fit(train, calibration, kind):
    vectorizer = DictVectorizer(sparse=False)
    x = vectorizer.fit_transform([r[0] for r in train])
    estimator = (LogisticRegression(C=.5, max_iter=2000, random_state=737) if kind == 'linear' else
                 HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=7, min_samples_leaf=24,
                                                early_stopping=False, l2_regularization=3., random_state=737))
    # Counterfactual examples expand coverage. Give deployed addresses extra
    # weight while preserving cue-matching negatives and the response channel.
    estimator.fit(x, [r[1] for r in train], sample_weight=[r[2]*(1+r[3]) for r in train])
    cx = vectorizer.transform([r[0] for r in calibration])
    logits = np.log(np.maximum(estimator.predict_proba(cx), 1e-12))
    y = np.array([list(estimator.classes_).index(r[1]) for r in calibration])
    w = np.array([r[2]*(1+r[3]) for r in calibration])
    def loss(t):
        p = softmax(logits/t, axis=1)
        return np.average(-np.log(p[np.arange(len(y)), y]), weights=w)
    result = minimize_scalar(loss, bounds=(.5, 3.), method='bounded')
    return Gate(vectorizer, estimator, float(result.x))
