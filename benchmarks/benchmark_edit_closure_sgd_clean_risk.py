"""Estimate clean-response harm separately from the randomized read responses."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_reward_gate as gate
from .edit_closure_dialogue import fit_reader, plans, read_split


projection, temporal, paired = gate.projection, gate.temporal, gate.paired
reward, calibrated, noisy = gate.reward, gate.calibrated, gate.noisy
RATE = temporal.repair.RATE
MODES = ('expected_loss', 'clean_loss', 'clean_cap', 'prior_frame_clean_cap')
RULES = (*product(MODES[:2], (0., .5, 2.), (.005, .02, .05)),
         *product(MODES[2:], (.03, .10, .25), (.005, .02, .05)))
TEMPERATURES = (.7, .85, 1., 1.2, 1.4, 1.7, 2.)


def separate(returns):
    exact = np.asarray(returns)
    if not 0. < RATE < .5:
        raise ValueError('A majority clean component is required to recover its exact indicator')
    clean = (exact > .5).astype(int)
    chance = (exact - (1. - RATE) * clean) / RATE
    if not np.isfinite(chance).all() or np.any((chance < -1e-12) | (chance > 1. + 1e-12)):
        raise ValueError('The exact return is outside the clean/noisy channel support')
    return clean, np.clip(chance, 0., 1.)


def train_labels(row, indices):
    i, j = indices
    clean, chance = separate(row.returns)
    difference = clean[i] - clean[j]
    small = np.where(chance[i] > chance[j] + 1e-12, 3, np.where(chance[i] < chance[j] - 1e-12, 1, 2))
    kind = np.where(difference == 1, 4, np.where(difference == -1, 0, small))
    return kind, np.maximum(row.returns[i] - row.returns[j], 0.)


def classifier():
    return HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=12, min_samples_leaf=45,
                                          learning_rate=.065, l2_regularization=2., early_stopping=False,
                                          random_state=43)


def temperature(probability, value):
    z = np.log(np.maximum(probability, 1e-12)) / value
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def fit(rows):
    x, edges = projection.edge_view(rows)
    labels = [train_labels(r, shape) for r, shape in zip(rows, edges, strict=True)]
    kind, positive = (np.concatenate(values) for values in zip(*labels, strict=True))
    lengths = np.array([len(i) for i, _ in edges])
    weights = np.repeat(1. / lengths, lengths)
    partition = [sha256(f'clean-loss:{r.key[0]}'.encode()).digest()[0] % 5 == 0 for r in rows]
    cal = np.repeat(partition, lengths)
    if (set(kind) != set(range(5)) or set(kind[~cal]) != set(range(5)) or not np.any(cal)):
        raise ValueError('Missing an outcome category during calibration')
    training_only = classifier().fit(x[~cal], kind[~cal], sample_weight=weights[~cal])
    forecasts = training_only.predict_proba(x[cal])
    y = kind[cal]
    t = min(TEMPERATURES, key=lambda value: float(-np.dot(weights[cal], np.log(temperature(forecasts, value)[np.arange(len(y)), y]))))
    heads = [paired.tree(12, 43).fit(x[kind == q], positive[kind == q], sample_weight=weights[kind == q]) for q in (4, 3)]
    return classifier().fit(x, kind, sample_weight=weights), heads, t


def distribution(p, amplitudes, shape, effect):
    n = len(effect)
    i, j = shape
    ordered = np.zeros((n, n, 5))
    ordered[i, j] = p
    mass = .5 * (ordered + ordered.transpose(1, 0, 2)[:, :, ::-1])
    forbidden = np.eye(n, dtype=bool) | ((~effect)[:, None] & (~effect)[None, :])
    mass[forbidden] = (0., 0., 1., 0., 0.)
    strong, weak = np.zeros((2, n, n))
    strong[i, j] = np.clip(amplitudes[:, 0], 1. - 2. * RATE, 1.)
    weak[i, j] = np.clip(amplitudes[:, 1], 0., RATE)
    positive = mass[:, :, 4] * strong + mass[:, :, 3] * weak
    return mass, positive, mass[:, :, 4] * strong


def predict(rows, model):
    cv, heads, t = model
    x, shapes = projection.edge_view(rows)
    likelihood = cv.predict_proba(x)
    softened = temperature(likelihood, t)
    gains = np.column_stack([head.predict(x) for head in heads])
    splits = np.cumsum([len(i) for i, _ in shapes[:-1]])
    for r, origin, scaled, magnitude, shape in zip(rows, np.split(likelihood, splits), np.split(softened, splits),
                                                     np.split(gains, splits), shapes, strict=True):
        mass, reward, severe = distribution(scaled, magnitude, shape, r.effect)
        untreated, _, _ = distribution(origin, magnitude, shape, r.effect)
        yield mass, reward, severe, untreated


def choose(row, mass, positive, severe, broad, anchor, rule):
    mode, risk, margin = rule
    if mode == 'prior_frame_clean_cap':
        positive = broad
    direct = positive[:, anchor] - positive[anchor]
    harm = np.zeros(len(direct))
    if mode == 'expected_loss':
        harm = positive[anchor]
    elif mode == 'clean_loss':
        harm = severe[anchor]
    else:
        direct[mass[:, anchor, 0] > risk] = -np.inf
        risk = 0.
    return reward.choose(row, direct, harm, anchor, risk, margin)


def develop(train, dev, earlier):
    reference = {tuple(r['key']): r for r in earlier['records']}
    if len(dev) != len(reference) or {r.key for r in dev} != reference.keys():
        raise ValueError('The earlier development roster has changed')
    by_dialogue = {}
    for r in earlier['records']:
        if by_dialogue.setdefault(r['key'][0], r['fold']) != r['fold']:
            raise ValueError('The recorded folds divide an original dialogue')
    results = [None] * len(dev)
    for fold in sorted(set(by_dialogue.values())):
        training = [*train, *(r for r in dev if by_dialogue[r.key[0]] != fold)]
        indices = [i for i, r in enumerate(dev) if by_dialogue[r.key[0]] == fold]
        held = [dev[i] for i in indices]
        model = fit(training)
        for i, r, (mass, positive, severe, raw) in zip(indices, held, predict(held, model), strict=True):
            old = reference[r.key]
            if old['history'] != list(map(list, r.history)) or old['effect'] != r.effect.tolist():
                raise ValueError('The held legal choices or effect flags have changed')
            np.testing.assert_array_equal(r.returns, old['values'])
            broad = np.asarray(old['pair_mass'])[0]
            controls = {**old['controls'], 'reward_gate': old['choices'][earlier['selected']]}
            anchor = controls['pair_hurdle']
            options = [choose(r, mass, positive, severe, broad, anchor, rule) for rule in RULES]
            results[i] = {'key': r.key, 'history': r.history, 'values': old['values'], 'effect': old['effect'], 'fold': fold,
                          'controls': controls, 'choices': options, 'mass': mass.tolist(), 'positive': positive.tolist(),
                          'severe': severe.tolist(), 'uncalibrated': raw.tolist()}
        print('matched SGD fold', fold, len(training), 'fit frames and', len(held), 'held frames, temperature', model[2], flush=True)
    return results


def run(paths):
    inputs = {k: sha(getattr(paths, k)) for k in ('prior', 'calibrated', 'baseline')}
    earlier = json.loads(paths.baseline.read_bytes())
    previous = json.loads(paths.prior.read_bytes())
    decoder = json.loads(paths.calibrated.read_bytes())
    if (earlier['implementation'] != sha(gate.__file__) or decoder['source'] != sha(calibrated.__file__)
            or any(inputs[k] != earlier['sources'][k] for k in ('prior', 'calibrated'))):
        raise ValueError('Use the recorded SGD selector and decoder controls')
    data = [read_split(paths.data / s) for s in ('train', 'dev')]
    if ([r[2] for r in data] != previous['datasets'][:2]
            or {noisy.fingerprint(r) for r in data[0][0]} & {noisy.fingerprint(r) for r in data[1][0]}):
        raise ValueError('Training and development must use the original disjoint sources')
    hasher, reader, receipt = fit_reader(data[0][0])
    if receipt != decoder['training']['reader']:
        raise ValueError('The fixed text reader has changed')
    parameters = decoder['arms']['query_likelihood']['parameters']
    train, dev = [list(temporal.collect(plans(part[0], hasher, reader), previous['floor']['floor'], parameters)) for part in data]
    if {'train': len(train), 'dev': len(dev)} != earlier['data']:
        raise ValueError('Requested labels and folds were not reproduced')
    records = develop(train, dev, earlier)
    atomic_json(paths.output, {'records': records, 'rules': RULES, 'data': earlier['data'], 'sources': inputs,
                               'implementation': sha(__file__)})
    print('Replayed all 758 exact one-read returns for the clean risk study', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('data', 'prior', 'calibrated', 'baseline', 'output'):
        parser.add_argument('--' + k, type=Path, required=True)
    paths = parser.parse_args()
    if paths.output.exists():
        parser.error('Use a fresh output path')
    run(paths)
