"""Separate flat, one-positive and multi-positive SGD field decisions."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_pair_projection as projection
from .edit_closure_dialogue import fit_reader, plans, read_split


reward, temporal, paired = projection.reward, projection.temporal, projection.paired
calibrated, noisy = projection.calibrated, projection.noisy
TOLERANCE = 1e-12
DESIGNS = ('variable_pairs', 'split_pairs', 'single_field')
RULES = tuple(product(DESIGNS, (0., .5, 2.), (.005, .02, .05)))


def category(values):
    if np.ptp(values) <= TOLERANCE:
        return 0
    return 1 if np.count_nonzero(values > TOLERANCE) == 1 else 2


def frame_view(rows):
    activity = np.array([(sum(r.effect), np.mean(r.effect)) for r in rows])
    return np.column_stack((activity, reward.frame_features(rows)))


def fit(rows):
    kinds = np.array([category(r.returns) for r in rows])
    if set(kinds) != {0, 1, 2}:
        raise ValueError('Need all three exact-return support patterns')
    gate = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=45,
                                         learning_rate=.065, l2_regularization=2., early_stopping=False,
                                         random_state=43).fit(frame_view(rows), kinds)
    edge_x, indices = projection.edge_view(rows)
    lengths = np.array([len(i) for i, _ in indices])
    weights = np.repeat(1. / lengths, lengths)
    edge_y = np.concatenate([np.maximum(r.returns[i] - r.returns[j], 0.)
                             for r, (i, j) in zip(rows, indices, strict=True)])
    modes = np.repeat(kinds, lengths)
    pair_heads = []
    for selection in (modes != 0, modes == 1, modes == 2):
        pair_heads.append(paired.tree(12, 43).fit(edge_x[selection], edge_y[selection], sample_weight=weights[selection]))
    field_x, field_y, sizes = temporal.training_view(rows, 1)
    unique = np.repeat(kinds == 1, sizes)
    single = paired.tree(12, 43).fit(field_x[unique], field_y[unique], sample_weight=np.repeat(1. / sizes, sizes)[unique])
    return gate, pair_heads, single


def expected_positive(prob, edge_predictions, field, shape, effect):
    """Combine conditional positive pair rewards under the three public predictions."""
    i, j = shape
    n = len(effect)
    w = np.clip(field, 0., 1.)
    w /= max(1., float(w.sum()))
    raw, one, many = edge_predictions.T
    gains = np.zeros((len(DESIGNS), n, n))
    gains[:, i, j] = ((prob[1] + prob[2]) * raw, prob[1] * one + prob[2] * many, prob[1] * w[i] + prob[2] * many)
    for matrix in gains:
        matrix[np.ix_(~effect, ~effect)] = 0.
    return gains


def predict(rows, models):
    gate, heads, single = models
    kinds = gate.predict_proba(frame_view(rows))
    x, shapes = projection.edge_view(rows)
    edge = np.column_stack([np.clip(model.predict(x), 0., 1.) for model in heads])
    edges = np.split(edge, np.cumsum([len(i) for i, _ in shapes[:-1]]))
    fields = np.concatenate([r.features[1] for r in rows])
    values = np.split(single.predict(fields), np.cumsum([len(r.history) for r in rows[:-1]]))
    for r, prob, scores, field, shape in zip(rows, kinds, edges, values, shapes, strict=True):
        yield prob, expected_positive(prob, scores, field, shape, r.effect)


def choose(row, gain, anchor, rule):
    design, risk, margin = rule
    scores = gain[DESIGNS.index(design)]
    return reward.choose(row, scores[:, anchor] - scores[anchor], scores[anchor], anchor, risk, margin)


def develop(train, dev, previous):
    known = {tuple(r['key']): r for r in previous['records']}
    if {r.key for r in dev} != known.keys() or len(dev) != len(known):
        raise ValueError('Use the pinned SGD development roster')
    fold_for = {}
    for row in previous['records']:
        group = row['key'][0]
        if fold_for.setdefault(group, row['fold']) != row['fold']:
            raise ValueError('An earlier dialogue crosses two development folds')
    result = [None] * len(dev)
    for fold in sorted(set(fold_for.values())):
        train_rows = [*train, *(r for r in dev if fold_for[r.key[0]] != fold)]
        indexes = [i for i, r in enumerate(dev) if fold_for[r.key[0]] == fold]
        held = [dev[i] for i in indexes]
        models = fit(train_rows)
        for index, row, (prob, gain) in zip(indexes, held, predict(held, models), strict=True):
            reference = known[row.key]
            if row.history != tuple(map(tuple, reference['history'])) or row.effect.tolist() != reference['effect']:
                raise ValueError('A prior legal address or public effect flag changed')
            np.testing.assert_array_equal(row.returns, reference['values'])
            controls = {**reference['controls'], 'pair_hurdle': reference['choices'][previous['selected']]}
            anchor = controls['expected_reward']
            decisions = [choose(row, gain, anchor, rule) for rule in RULES]
            result[index] = {'key': row.key, 'history': row.history, 'values': reference['values'], 'effect': reference['effect'],
                             'fold': fold, 'controls': controls, 'choices': decisions, 'gate': prob.tolist(), 'pair_mass': gain.tolist()}
        print('matched development fold', fold, len(train_rows), 'training frames', len(held), 'held frames', flush=True)
    return result


def summarize(rows):
    methods = tuple(rows[0]['controls'])
    base = np.array([[row['values'][row['controls'][m]] for m in methods] for row in rows])
    data = np.array([[row['values'][j] for j in row['choices']] for row in rows])
    options = []
    for i, rule in enumerate(RULES):
        gains = (data[:, i, None] - base).mean(axis=0)
        options.append({'rule': rule, 'accuracy': float(data[:, i].mean()), 'minimum': float(gains.min()),
                        'gains': dict(zip(methods, gains.tolist(), strict=True)),
                        'switches': sum(r['choices'][i] != r['controls']['expected_reward'] for r in rows)})
    winner = max(range(len(options)), key=lambda k: (options[k]['minimum'], -options[k]['switches']))
    return {'baseline': dict(zip(methods, base.mean(axis=0).tolist(), strict=True)), 'selected': winner,
            'winner': options[winner], 'alternatives': options}


def run(args):
    paths = ('prior', 'calibrated', 'baseline')
    stamps = {p: sha(getattr(args, p)) for p in paths}
    prior = json.loads(args.prior.read_bytes())
    decoder = json.loads(args.calibrated.read_bytes())
    previous = json.loads(args.baseline.read_bytes())
    if (previous['implementation'] != sha(projection.__file__) or decoder['source'] != sha(calibrated.__file__)
            or any(previous['sources'][p] != stamps[p] for p in paths[:2])):
        raise ValueError('Use the preceding selector and decoder archive')
    data = [read_split(args.data / name) for name in ('train', 'dev')]
    if [r[2] for r in data] != prior['datasets'][:2]:
        raise ValueError('The pinned SGD revisions changed')
    if {noisy.fingerprint(d) for d in data[0][0]} & {noisy.fingerprint(d) for d in data[1][0]}:
        raise ValueError('Development and training share an original transcript')
    hasher, reader, receipt = fit_reader(data[0][0])
    if receipt != decoder['training']['reader']:
        raise ValueError('The text reader did not reproduce')
    floor = prior['floor']['floor']
    parameters = decoder['arms']['query_likelihood']['parameters']
    train, dev = [list(temporal.collect(plans(part[0], hasher, reader), floor, parameters)) for part in data]
    if {'train': len(train), 'dev': len(dev)} != previous['data']:
        raise ValueError('Training supervision changed')
    records = develop(train, dev, previous)
    outcome = summarize(records)
    print('development winner', outcome['winner'], flush=True)
    atomic_json(args.output, {**outcome, 'records': records, 'rules': RULES, 'data': previous['data'],
                              'implementation': sha(__file__), 'sources': stamps})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'prior', 'calibrated', 'baseline', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    paths = cli.parse_args()
    if paths.output.exists():
        cli.error('Use a new output path')
    run(paths)
