"""Estimate sparse pair rewards and enforce a coherent SGD read ranking."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_expected_reward as reward
from .edit_closure_dialogue import fit_reader, plans, read_split


temporal, paired, calibrated, noisy = reward.temporal, reward.paired, reward.calibrated, reward.noisy
DESIGNS = ('direct_pair', 'projected_pair', 'direct_hurdle', 'projected_hurdle')
RULES = tuple(product(DESIGNS, (0., .5, 2.), (.005, .02, .05)))


def edge_view(rows):
    """Build ordered legal comparisons from public features before any read."""
    features, indices = [], []
    for r in rows:
        n = len(r.history)
        if n < 2 or len(r.features[1]) != n:
            raise ValueError('Expected two or more legal, paired field rows')
        i, j = np.nonzero(~np.eye(n, dtype=bool))
        features.append(paired.pairs(r.features[1], i, j))
        indices.append((i, j))
    return np.concatenate(features), indices


def fit(rows):
    x, edges = edge_view(rows)
    y = np.concatenate([np.maximum(r.returns[i] - r.returns[j], 0.) for r, (i, j) in zip(rows, edges, strict=True)])
    w = np.concatenate([np.full(len(i), 1. / len(i)) for i, _ in edges])
    success = y > 0.
    if len(np.unique(success)) != 2:
        raise ValueError('Need foreground gains and zero-gain pairs')
    direct = paired.tree(12, 43).fit(x, y, sample_weight=w)
    chance = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=45,
                                            learning_rate=.065, l2_regularization=2., early_stopping=False,
                                            random_state=43).fit(x, success, sample_weight=w)
    magnitude = paired.tree(12, 43).fit(x[success], y[success], sample_weight=w[success])
    field_x, _, lengths = temporal.training_view(rows, 1)
    centered = np.concatenate([r.returns - r.returns.mean() for r in rows])
    field_weights = np.repeat([np.ptp(r.returns) for r in rows], lengths) / np.repeat(lengths, lengths)
    pointwise = paired.tree(12, 43).fit(field_x, centered, sample_weight=field_weights)
    return direct, chance, magnitude, pointwise


def project(net, effect):
    """Find centered least-squares field scores with one value for all inert fields."""
    if net.shape != (len(effect), len(effect)) or not np.allclose(net, -net.T, atol=1e-12, rtol=0.):
        raise ValueError('Expected one skew-symmetric score for each legal pair')
    potential = net.mean(axis=1)
    inert = ~effect
    if np.any(inert):
        potential[inert] = potential[inert].mean()
    return potential


def direction_models(rows, models):
    x, shapes = edge_view(rows)
    direct, chance, magnitude, pointwise = models
    estimated = np.column_stack((np.clip(direct.predict(x), 0., 1.),
                                 chance.predict_proba(x)[:, 1] * np.clip(magnitude.predict(x), 0., 1.)))
    splits = np.cumsum([len(i) for i, _ in shapes[:-1]])
    fields = np.concatenate([r.features[1] for r in rows])
    field_splits = np.cumsum([len(r.history) for r in rows[:-1]])
    point_scores = np.split(6. * pointwise.predict(fields), field_splits)
    for r, (i, j), values, point in zip(rows, shapes, np.split(estimated, splits), point_scores, strict=True):
        n = len(r.history)
        gains = np.zeros((2, n, n))
        gains[:, i, j] = values.T
        for matrix in gains:
            matrix[np.ix_(~r.effect, ~r.effect)] = 0.
        yield gains, point


def estimate(gains, effect, anchor):
    vectors, harmonized = [], []
    for matrix in gains:
        net = matrix - matrix.T
        projected = project(net, effect)
        vectors.extend((net[:, anchor], projected))
        harmonized.append(float(np.max(np.abs(net - (projected[:, None] - projected[None, :])))))
    harm = np.repeat(gains[:, anchor, :], 2, axis=0)
    return np.array(vectors), harm, harmonized


def develop(train, dev, earlier, threshold):
    receipts = {tuple(r['key']): r for r in earlier['records']}
    if {r.key for r in dev} != receipts.keys() or len(dev) != len(receipts):
        raise ValueError('The pinned development roster has changed')
    selected = earlier['chosen_index']
    records = [None] * len(dev)
    for i, (a, b) in enumerate(GroupKFold(n_splits=5).split(dev, groups=[r.key[0] for r in dev]), 1):
        training = [*train, *(dev[j] for j in a)]
        held = [dev[j] for j in b]
        models = fit(training)
        for row, index, (gains, default) in zip(held, b, direction_models(held, models), strict=True):
            receipt = receipts[row.key]
            if row.history != tuple(map(tuple, receipt['history'])):
                raise ValueError('A legal historical address changed on replay')
            np.testing.assert_array_equal(row.returns, receipt['values'])
            anchor = receipt['choices'][selected]
            predictions, harm, residual = estimate(gains, row.effect, anchor)
            controls = {**receipt['controls'], 'expected_reward': anchor,
                        'matched_temporal_pointwise': temporal.select(default, row.effect, receipt['controls']['robust'], threshold)}
            choices = [reward.choose(row, predictions[DESIGNS.index(d)], harm[DESIGNS.index(d)], anchor, risk, margin)
                       for d, risk, margin in RULES]
            records[index] = {'key': row.key, 'history': row.history, 'values': row.returns.tolist(), 'controls': controls,
                              'choices': choices, 'effect': row.effect.tolist(), 'pair_mass': gains.tolist(),
                              'projection_residual': residual, 'fold': i}
        print('grouped development fold', i, len(training), 'fit frames and', len(b), 'held frames', flush=True)
    return records


def summarize(records):
    names = tuple(records[0]['controls'])
    baseline = np.asarray([[r['values'][r['controls'][name]] for name in names] for r in records])
    outcomes = np.asarray([[r['values'][i] for i in r['choices']] for r in records])
    best_controls = baseline.mean(axis=0)
    alternatives = []
    for i, rule in enumerate(RULES):
        values = (outcomes[:, i, None] - baseline).mean(axis=0)
        alternatives.append({'rule': rule, 'accuracy': float(outcomes[:, i].mean()), 'minimum': float(values.min()),
                             'gains': dict(zip(names, values.tolist(), strict=True)),
                             'switches': sum(r['choices'][i] != r['controls']['expected_reward'] for r in records)})
    selected = max(range(len(RULES)), key=lambda i: (alternatives[i]['minimum'], -alternatives[i]['switches']))
    return {'baseline': dict(zip(names, best_controls.tolist(), strict=True)), 'alternatives': alternatives,
            'selected': selected, 'winner': alternatives[selected]}


def run(args):
    source = {name: sha(getattr(args, name)) for name in ('prior', 'calibrated', 'temporal', 'baseline')}
    baseline = json.loads(args.baseline.read_bytes())
    prior = json.loads(args.prior.read_bytes())
    decoder = json.loads(args.calibrated.read_bytes())
    old = json.loads(args.temporal.read_bytes())
    if (baseline['implementation'] != sha(reward.__file__) or old['implementation'] != sha(temporal.__file__)
            or decoder['source'] != sha(calibrated.__file__)
            or any(baseline['sources'][name] != source[name] for name in ('prior', 'calibrated', 'temporal'))):
        raise ValueError('The former field selector and decoder archive do not match')
    data = [read_split(args.data / stage) for stage in ('train', 'dev')]
    if [d[2] for d in data] != prior['datasets'][:2] or {noisy.fingerprint(r) for r in data[0][0]} & {noisy.fingerprint(r) for r in data[1][0]}:
        raise ValueError('The original separate train and development inputs changed')
    hasher, reader, fitted = fit_reader(data[0][0])
    if fitted != decoder['training']['reader']:
        raise ValueError('The original reader did not reproduce')
    floor = prior['floor']['floor']
    parameters = decoder['arms']['query_likelihood']['parameters']
    train, dev = [list(temporal.collect(plans(d[0], hasher, reader), floor, parameters)) for d in data]
    if [len(train), len(dev)] != [baseline['data']['train'], baseline['data']['dev']]:
        raise ValueError('Mismatched regression supervision')
    design, _, threshold = old['winner']['rule']
    if design != 'temporal_text':
        raise ValueError('Expected the same temporal feature baseline')
    records = develop(train, dev, baseline, threshold)
    summary = summarize(records)
    print('development winner', summary['winner'], flush=True)
    atomic_json(args.output, {**summary, 'records': records, 'rules': RULES, 'data': baseline['data'],
                              'sources': source, 'implementation': sha(__file__)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'prior', 'calibrated', 'temporal', 'baseline', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh output path')
    run(args)
