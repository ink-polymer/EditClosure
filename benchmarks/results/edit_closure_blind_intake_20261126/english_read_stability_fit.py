"""Cross-fit separate clean and corruption gains on frozen English menus."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from benchmarks.edit_closure_holdout_intake import read
from benchmarks.results.edit_closure_blind_intake_20261126 import english_read_value_crossfit as earlier
from benchmarks.results.edit_closure_directed_endpoints_20261124.verify import intervals
from experiments.io import atomic_json, sha


CONTROLS = (*earlier.CONTROLS, 'guarded_gain')
POLICIES = ('peer_agreement', 'split_targets', 'split_features', 'split_guarded')
RATE = .25


def targets(row):
    points, factual = np.asarray(row['expected']), np.asarray(row['clean'])
    uniform = (points-(1.-RATE)*factual)/RATE
    if not np.isfinite(uniform).all() or np.any(uniform < -1e-12) or np.any(uniform > np.array([1., 2.])+1e-12):
        raise ValueError('A conditional score could not have produced the archived noise expectation')
    paid = row['selected']['frozen']
    dc, du = factual[:, 0]-factual[paid, 0], uniform[:, 0]-uniform[paid, 0]
    return np.column_stack((np.maximum(dc, 0.), np.maximum(-dc, 0.), np.maximum(du, 0.),
                            np.maximum(-du, 0.), points[:, 1]-points[paid, 1]))


def select(gains, incumbent, eligible):
    values = np.where(eligible, gains, -np.inf)
    q = int(values.argmax())
    return q if values[q] > values[incumbent]+1e-12 else incumbent


def choose(forecast, incumbent, *, guard):
    cg, cl, ug, ul, copy_delta = forecast.T
    risk = 2. if guard else 1.
    clean = np.clip(cg, 0., 1.)-risk*np.clip(cl, 0., 1.)
    uniform = np.clip(ug, 0., 1.)-risk*np.clip(ul, 0., 1.)
    gain = (1.-RATE)*clean+RATE*uniform
    gain[incumbent] = 0.
    eligible = copy_delta >= -1e-12 if guard else np.ones(len(gain), dtype=bool)
    eligible[incumbent] = True
    return select(gain, incumbent, eligible)


def peer_agreement(matrix, paid):
    states = (1.-RATE)*matrix[:, 0]+RATE*matrix[:, 1]
    sources = (1.-RATE)*matrix[:, 2]+RATE*matrix[:, 3]
    return select(states, paid, sources >= sources[paid]-1e-12)


def train(features, truth, indices, labels, rows):
    counts = Counter(labels[i] for i in indices)
    matrices, values, weights = [], [], []
    for i in indices:
        x = features[i]
        other = np.arange(len(x)) != rows[i]['selected']['frozen']
        matrices.append(x[other])
        values.append(truth[i][other])
        weights.extend([1./(counts[labels[i]]*other.sum())]*other.sum())
    x = np.concatenate(matrices)
    scale = StandardScaler().fit(x, sample_weight=weights)
    model = Ridge(alpha=20.).fit(scale.transform(x), np.concatenate(values), sample_weight=weights)
    return scale, model


def predictions(rows, stability, folds):
    names = [earlier.original_dialogue(r) for r in rows]
    base, public, rich = [], [], []
    for row in rows:
        key, paid = tuple(row['key']), row['selected']['frozen']
        features = stability[key]
        if features['frozen'] != paid or features['fields'] != row['fields']:
            raise ValueError('A public feature row altered the locked address menu')
        view = np.asarray(features['stability'])
        if len(view) != len(row['fields']) or not np.isfinite(view).all():
            raise ValueError('Invalid public read-stability features')
        x, _ = earlier.design(row)
        public.append(view)
        base.append(x)
        rich.append(np.column_stack((x, view, view-view[paid])))
    labels = [targets(r) for r in rows]
    pred, seen = {}, set()
    for fold in folds:
        held = set(fold['held_dialogues'])
        if seen & held:
            raise ValueError('Previous development folds repeat an original dialogue')
        seen.update(held)
        fit = [i for i, name in enumerate(names) if name not in held]
        if len({names[i] for i in fit}) != fold['fit_dialogues']:
            raise ValueError('Previous development fitting roster was altered')
        basic, richer = (train(x, labels, fit, names, rows) for x in (base, rich))
        for i, name in enumerate(names):
            if name in held:
                row = rows[i]
                paid = row['selected']['frozen']
                extra = richer[1].predict(richer[0].transform(rich[i]))
                old = basic[1].predict(basic[0].transform(base[i]))
                pred[tuple(row['key'])] = {
                    'choices': {'peer_agreement': peer_agreement(public[i], paid),
                                'split_targets': choose(old, paid, guard=False),
                                'split_features': choose(extra, paid, guard=False),
                                'split_guarded': choose(extra, paid, guard=True)},
                    'base_forecasts': old.tolist(), 'feature_forecasts': extra.tolist(),
                }
    if pred.keys() != stability.keys() or seen != set(names):
        raise ValueError('Not all original development inputs had out-of-fold predictions')
    return pred


def summarize(rows, pred, baseline, family):
    methods = (*POLICIES, *CONTROLS)
    chosen = []
    for r in rows:
        key = tuple(r['key'])
        chosen.append({**r['selected'], **pred[key]['choices'], 'guarded_gain': baseline[key]})
    expected = np.asarray([[r['expected'][m[n]] for n in methods] for r, m in zip(rows, chosen, strict=True)])
    factual = np.asarray([[r['clean'][m[n]] for n in methods] for r, m in zip(rows, chosen, strict=True)])
    diff = (expected[:, :len(POLICIES), None] - expected[:, None, len(POLICIES):]).reshape(len(rows), -1, 2)
    diff[np.abs(diff) < 1e-12] = 0.
    bounds = intervals(rows, diff, family).transpose(1, 2, 0)
    contrasts = {}
    for j, p in enumerate(POLICIES):
        for k, c in enumerate(CONTROLS, len(POLICIES)):
            i = j*len(CONTROLS)+k-len(POLICIES)
            contrasts[f'{p}/{c}'] = {'paired_pp': bounds[i].tolist(), 'regressions': (diff[:, i] < 0.).sum(axis=0).tolist(),
                                     'improvements': (diff[:, i] > 0.).sum(axis=0).tolist(),
                                     'clean_state_losses': int((factual[:, j, 0] < factual[:, k, 0]).sum())}
    counts = [len(rows), sum(r['endpoints'] for r in rows)]
    return {'accuracy': dict(zip(methods, (100.*expected.sum(axis=0)/counts).tolist(), strict=True)),
            'contrasts': contrasts, 'switched': {n: sum(m[n] != m['frozen'] for m in chosen) for n in POLICIES},
            'factual_accuracy': dict(zip(methods, (100.*factual.sum(axis=0)/counts).tolist(), strict=True)),
            'records': [{'key': r['key'], **pred[tuple(r['key'])]} for r in rows]}


def run(paths):
    score, features, prior = map(read, (paths.address_scores, paths.features, paths.crossfit))
    if (features['stage'] != 'pre_read_development_features' or prior['stage'] != 'cross_fitted_development_diagnostic'
            or features['address_scores'] != sha(paths.address_scores) or prior['source'] != sha(paths.address_scores)
            or score['groups'].keys() != features['groups'].keys() or score['groups'].keys() != prior['groups'].keys()):
        raise ValueError('Expected matched and frozen development features and folds')
    rows = [r for v in score['groups'].values() for r in v['records']]
    index = {tuple(r['key']): r for view in features['groups'].values() for r in view}
    baseline = {tuple(r['key']): r['choices']['guarded_gain'] for v in prior['groups'].values() for r in v['records']}
    choices = predictions(rows, index, prior['folds'])
    family = prior['family']+len(score['groups'])*2*len(POLICIES)*len(CONTROLS)
    result = {g: summarize(v['records'], choices, baseline, family) for g, v in score['groups'].items()}
    for g, r in result.items():
        print(g, r['switched'], {k: v for k, v in r['contrasts'].items() if k.endswith('/frozen')}, flush=True)
    atomic_json(paths.output, {'stage': 'cross_fitted_development_diagnostic', 'family': family,
                               'source': sha(__file__), 'address_scores': sha(paths.address_scores),
                               'features': sha(paths.features), 'crossfit': sha(paths.crossfit), 'groups': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('address-scores', 'features', 'crossfit', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
