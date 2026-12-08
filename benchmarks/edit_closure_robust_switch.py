"""Train conservative read changes relative to a precommitted strong selector."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .edit_closure_policy_portfolio import relative_features


@dataclass(frozen=True)
class StateRead:
    dialogue: str
    section: str
    inputs: np.ndarray
    exact: np.ndarray
    sources: np.ndarray
    controls: dict
    fallback: str


SETTINGS = [('unchanged', 0., 0., 'all'),
            *product(('ridge',), (1.,), (.002, .015, .045, .09), ('controls', 'all')),
            *product(('separate',), (1., 1.5, 2.5), (.002, .02, .06), ('controls', 'all'))]


def matrix(row):
    features = row.inputs
    base = features[row.controls[row.fallback]]
    votes = np.column_stack([np.arange(len(features)) == i for i in row.controls.values()])
    return np.column_stack((relative_features(features), features-base,
                            np.broadcast_to(base, features.shape), votes, votes.sum(axis=1)))


def fit(rows):
    x, gains, harms, w = [], [], [], []
    for row in rows:
        anchor = row.controls[row.fallback]
        others = np.arange(len(row.exact)) != anchor
        delta = row.exact[others]-row.exact[anchor]
        x.extend(matrix(row)[others])
        gains.extend(np.maximum(delta, 0.))
        harms.extend(np.maximum(-delta, 0.))
        w.extend((1.+2.*np.abs(delta))/len(delta))
    x, gains, harms, w = map(np.asarray, (x, gains, harms, w))
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=30.)).fit(x, gains-harms, ridge__sample_weight=w)

    def model(y):
        return HistGradientBoostingRegressor(max_iter=95, max_leaf_nodes=10, min_samples_leaf=35, learning_rate=.075,
                                             l2_regularization=1.75, random_state=8804, early_stopping=False).fit(x,y,sample_weight=w)

    return ridge, model(gains), model(harms)


def forecasts(rows, models):
    arrays = [matrix(row) for row in rows]
    dense = np.concatenate(arrays)
    values = np.column_stack((models[0].predict(dense), *[np.clip(m.predict(dense), 0., 1.) for m in models[1:]]))
    return np.split(values, np.cumsum([len(m) for m in arrays[:-1]]))


def selected(row, estimates, rule):
    mode, penalty, margin, scope = rule
    anchor = row.controls[row.fallback]
    if mode == 'unchanged':
        return anchor
    if scope == 'controls':
        alternatives = sorted(set(row.controls.values())-{anchor})
    else:
        alternatives = [i for i in range(len(row.exact)) if i != anchor]
    if not alternatives:
        return anchor
    delta = estimates[:, 0] if mode == 'ridge' else estimates[:, 1]-penalty*estimates[:, 2]
    q = max(alternatives, key=delta.__getitem__)
    return q if delta[q] > margin else anchor


def calibrate(train, validation):
    sections = np.asarray([v.section for v in validation])
    identities = [v.dialogue for v in validation]
    controls = tuple(validation[0].controls)
    outcomes = np.empty((len(SETTINGS), len(validation), len(controls)+2))
    for step, (a, b) in enumerate(GroupKFold(n_splits=5).split(validation, groups=identities), 1):
        fitted = fit([*train, *(validation[i] for i in a)])
        for i, predictions in zip(b, forecasts([validation[j] for j in b], fitted), strict=True):
            row = validation[i]
            anchor = row.controls[row.fallback]
            for k, settings in enumerate(SETTINGS):
                q = selected(row, predictions, settings)
                outcomes[k,i] = (*[row.exact[q]-row.exact[row.controls[m]] for m in controls],
                                 row.sources[q]-row.sources[anchor], int(q != anchor))
        print('paired selection fold', step, 'development groups', len({identities[i] for i in b}), flush=True)
    table = []
    for setting, evidence in zip(SETTINGS, outcomes, strict=True):
        by_section = {s: evidence[sections == s].mean(axis=0) for s in dict.fromkeys(sections)}
        worst = min(float(np.min(v[:-2])) for v in by_section.values())
        base = controls.index(validation[0].fallback)
        smallest = min(v[base] for v in by_section.values())
        source = min(v[-2] for v in by_section.values())
        overall = evidence.mean(axis=0)
        table.append({'setting': setting, 'minimum_vs_any': worst, 'minimum_vs_fallback': float(smallest),
                      'minimum_source_gain': float(source), 'average_vs_fallback': float(overall[base]),
                      'total_folds': {s: dict(zip((*controls,'sources','switched'), v.tolist(),strict=True))
                                      for s, v in by_section.items()}})
    winner = max(table, key=lambda r: (r['minimum_vs_fallback'] >= -1e-12 and r['minimum_source_gain'] >= -1e-12,
                                       r['minimum_vs_any'], r['average_vs_fallback'], r['minimum_vs_fallback']))
    print('frozen robust selector', winner, flush=True)
    return {'winner': winner, 'models': fit([*train, *validation])}, table
