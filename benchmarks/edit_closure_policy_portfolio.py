"""Select one historical field by cross-fitted terminal-state utility."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold


FAMILIES = ('ridge', 'trees', 'mixed')
FALLBACKS = ('ec2', 'mi', 'analytic')
MARGINS = (0., .025, .075)


def relative_features(row):
    raw = np.asarray(row, dtype=float)
    return np.column_stack((raw, raw-raw.mean(axis=0), raw-raw.max(axis=0), np.full(len(raw), len(raw))))


@dataclass(frozen=True)
class Portfolio:
    scale: np.ndarray
    ridge: object
    trees: object
    family: str
    fallback: str
    margin: float

    def scores(self, features):
        x = relative_features(features)/self.scale
        if self.family == 'ridge':
            return self.ridge.predict(x)
        if self.family == 'trees':
            return self.trees.predict(x)
        return .5*(self.ridge.predict(x)+self.trees.predict(x))

    def choose(self, features, alternatives):
        values = self.scores(features)
        return switch(values, alternatives[self.fallback], self.margin)


def switch(scores, fallback, margin):
    index = int(np.argmax(scores))
    return index if scores[index]-scores[fallback] > margin else fallback


def train_components(features, measured, selection):
    x = np.concatenate([relative_features(features[i]) for i in selection])
    y = np.concatenate([measured[i]-measured[i].mean() for i in selection])
    weight = np.concatenate([np.full(len(features[i]), 1./len(features[i])) for i in selection])
    scale = np.maximum(x.std(axis=0), 1e-5)
    x /= scale
    ridge = Ridge(alpha=2.).fit(x, y, sample_weight=weight)
    trees = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=10, max_depth=8,
                                max_features=.8, random_state=9107, n_jobs=1).fit(x, y, sample_weight=weight)
    return scale, ridge, trees


def select_portfolio(features, measured, fallbacks, groups, strata):
    """Select by out-of-fold improvement over every prior selector in both strata."""
    outcomes = {combo: np.zeros(len(features)) for combo in
                ((model, fallback, margin) for model in FAMILIES for fallback in FALLBACKS for margin in MARGINS)}
    folds = []
    for training, validation in GroupKFold(n_splits=5).split(features, groups=groups):
        if {groups[i] for i in training} & {groups[i] for i in validation}:
            raise ValueError('A development dialogue crossed the training boundary')
        scale, ridge, trees = train_components(features, measured, training)
        folds.append({'fit_groups': len({groups[i] for i in training}), 'eval_groups': len({groups[i] for i in validation})})
        for i in validation:
            matrix = relative_features(features[i])/scale
            line, nonlinear = ridge.predict(matrix), trees.predict(matrix)
            predict = {'ridge': line, 'trees': nonlinear, 'mixed': .5*(line+nonlinear)}
            for key, recorded in outcomes.items():
                family, fallback, margin = key
                recorded[i] = measured[i][switch(predict[family], fallbacks[i][fallback], margin)]
    blocks = {s: np.asarray([x == s for x in strata]) for s in dict.fromkeys(strata)}
    baselines = {c: np.asarray([measured[i][choice[c]] for i, choice in enumerate(fallbacks)]) for c in FALLBACKS}
    records = []
    for (family, fallback, margin), y in outcomes.items():
        gains = {s: {baseline: float(np.mean((y-b)[mask])) for baseline, b in baselines.items()} for s, mask in blocks.items()}
        records.append({'family': family, 'fallback': fallback, 'margin': margin, 'gains': gains,
                        'accuracy': {s: float(y[mask].mean()) for s, mask in blocks.items()},
                        'worst_gain': min(v for row in gains.values() for v in row.values()),
                        'mean_gain': float(np.mean([v for row in gains.values() for v in row.values()]))})
    choice = max(records, key=lambda r: (r['worst_gain'], r['mean_gain']))
    suite = train_components(features, measured, range(len(features)))
    learned = Portfolio(*suite, choice['family'], choice['fallback'], choice['margin'])
    return learned, choice, records, folds
