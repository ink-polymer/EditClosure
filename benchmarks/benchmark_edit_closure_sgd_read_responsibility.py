"""Calibrate the clean-response responsibility at the fixed original SGD address."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_component_utility as prior


energy, joint, rank, shared = prior.energy, prior.joint, prior.rank, prior.shared
RATE = prior.RATE
INPUTS = ('component', *prior.INPUTS)
ARMS = ('ec2_decoder', 'clean_only', 'no_read', 'scalar', 'text_calibrated', 'protect_likely_clean',
        'protect_text_supported', 'boundary_scalar', 'boundary_text', 'boundary_protected')


@dataclass(frozen=True)
class Response:
    states: np.ndarray
    prior: np.ndarray
    conditional: np.ndarray
    clean_weight: np.ndarray
    noisy_joint: np.ndarray
    design: np.ndarray
    witnessed: np.ndarray


def branches(d, p, models, weights):
    states, mass, x, _ = energy.public(d, p, models)
    probability = softmax(np.log(mass) + x @ weights)
    public = shared.previous.masked(d, p.turn)
    evidence = prior.cross.own.frame_witnesses(public, p)
    for ((paid, channel), (slot, anchor), (past, now)) in zip(joint.transport(p), p.anchors, evidence, strict=True):
        if paid != slot:
            raise ValueError('The historical alphabet no longer matches the read address')
        kernel = channel[:, states[:, paid]]
        joint_noisy = kernel * probability
        clean = kernel - RATE / len(kernel)
        if clean.min() < -1e-11:
            raise ValueError('Original channel lost its uniform corruption component')
        joint_clean = np.maximum(clean, 0.) * probability
        clean_evidence = joint_clean.sum(axis=1)
        normalized = np.broadcast_to(probability, kernel.shape).copy()
        np.divide(joint_clean, clean_evidence[:, None], out=normalized, where=clean_evidence[:, None] > 0.)
        response_weight = clean_evidence / (clean_evidence + RATE / len(kernel))
        witness_rows = np.column_stack((past[2:], now[2:]))
        if len(witness_rows) != len(kernel):
            raise ValueError('The text evidence refers to a different response alphabet')
        kinds = rank.slot.slot_type(d.domains[paid])
        lag = 1. / (1. + p.turn - anchor[0])
        shared_meta = np.broadcast_to([lag, anchor[2], 1. / len(kernel),
                                       *(float(kinds == k) for k in ('numeric', 'boolean', 'enum'))], (len(kernel), 6))
        residual = np.column_stack((response_weight, response_weight**2, witness_rows, shared_meta))
        rebuilt = response_weight[:, None] * normalized + (1. - response_weight[:, None]) * probability
        np.testing.assert_allclose(rebuilt * joint_noisy.sum(axis=1)[:, None], joint_noisy, atol=2e-12, rtol=0.)
        yield Response(states, probability, normalized, response_weight, joint_noisy, residual, past[2:, 0] > 0.)


def label_components(count, value):
    if not 0 <= value < count:
        raise ValueError('Observed clean reading is outside the legal alphabet')
    clean = (1. - RATE) * (np.arange(count) == value)
    mass = clean + RATE / count
    return clean / mass, mass


def fit(rows):
    service_counts = Counter(service for service, *_ in rows)
    features, initial, targets, mass = [], [], [], []
    for service, addresses, design, clean, log, _ in rows:
        y, probability = label_components(len(clean), log)
        features.append(design)
        targets.append(y)
        initial.append(clean)
        mass.append(probability / (service_counts[service] * addresses))
    x, b, y, w = (np.concatenate(parts) for parts in (features, initial, targets, mass))
    w /= w.sum()
    constant = prior.fit_head(np.zeros((len(x), 0)), b, y, w)
    fitted = prior.fit_head(x, b, y, w)
    return constant, fitted


def fit_boundary(rows, *, use_text):
    counts = Counter(service for service, *_ in rows)
    features, base, bounds, weights = [], [], [], []
    for service, addresses, design, clean, log, (lower, upper, feasible) in rows:
        use = feasible & (clean > 0.) & ((lower > 1e-12) | (upper < 1. - 1e-12))
        if not use.any():
            continue
        _, mass = label_components(len(clean), log)
        features.append(design[use] if use_text else np.zeros((use.sum(), 0)))
        base.append(prior.offset(clean[use]))
        lo = np.where(lower[use] > 0., prior.offset(lower[use]), -np.inf)
        hi = np.where(upper[use] < 1., prior.offset(upper[use]), np.inf)
        bounds.append(np.column_stack((lo, hi)))
        weights.append(mass[use] / (counts[service] * addresses))
    x, offset, limits, weight = map(np.concatenate, (features, base, bounds, weights))
    design = np.column_stack((np.ones(len(x)), x))
    weight /= weight.sum()
    ridge = .01

    def objective(beta):
        prediction = offset + design @ beta
        error = prediction - np.clip(prediction, limits[:, 0], limits[:, 1])
        return .5 * (weight @ error**2 + ridge * (beta @ beta)), design.T @ (weight * error) + ridge * beta

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success:
        raise ValueError(f'Decision boundary calibration failed: {result.message}')
    return result.x, len(x)


def select(menu, models):
    base = menu.noisy_joint.argmax(axis=1)
    pure, none = menu.conditional.argmax(axis=1), np.full(len(base), menu.prior.argmax())
    intercept, full, boundary_scalar, boundary_text = models
    z = prior.offset(menu.clean_weight)
    clean_support = menu.clean_weight > 0.
    scalar = np.where(clean_support, expit(z + intercept[0]), 0.)
    shifted = np.where(clean_support, expit(z + full[0] + menu.design @ full[1:]), 0.)
    decision_scalar = np.where(clean_support, expit(z + boundary_scalar[0]), 0.)
    decision_text = np.where(clean_support, expit(z + boundary_text[0] + menu.design @ boundary_text[1:]), 0.)
    def decode(weight):
        return (weight[:, None] * menu.conditional + (1. - weight[:, None]) * menu.prior).argmax(axis=1)
    fitted = decode(shifted)
    boundary = decode(decision_text)
    chosen = np.column_stack((base, pure, none, decode(scalar), fitted,
                              np.where(menu.clean_weight >= .5, base, fitted),
                              np.where(menu.witnessed, base, fitted), decode(decision_scalar), boundary,
                              np.where(menu.witnessed | (menu.clean_weight >= .5), base, boundary)))
    return chosen, np.column_stack((menu.clean_weight, scalar, shifted, decision_scalar, decision_text))


def window(menu, target):
    """Find the interval of mixture weights making the target a maximum."""
    start = menu.prior[target] - menu.prior
    slope = menu.conditional[:, target, None] - menu.conditional - start
    crossing = np.divide(-start, slope, out=np.zeros_like(slope), where=slope != 0.)
    lower = np.where(slope > 0., crossing, 0.).max(axis=1)
    upper = np.where(slope < 0., crossing, 1.).min(axis=1)
    inconsistent = ((slope == 0.) & (start < 0.)).any(axis=1)
    return lower, upper, (~inconsistent) & (lower <= upper + 1e-12)


def reachable(menu, target):
    return window(menu, target)[2]


def evaluate(d, p, archive, component, frozen, shape_weights, models):
    history = [[i, t] for i, (t, *_) in p.anchors]
    if history != archive['history'] or any(t > p.turn for _, t in history):
        raise ValueError('The original one-read history changed')
    picked = archive['selected'][4]
    menus = tuple(branches(d, p, frozen, shape_weights))
    menu = menus[picked]
    decoded, weight = select(menu, models)
    label, observed = rank.factual(d, p)
    correct = np.all(menu.states[decoded] == label, axis=2)
    actual = observed[picked] - 2
    _, mass = label_components(len(correct), actual)
    scores = mass @ correct
    clean = correct[actual].astype(int)
    np.testing.assert_allclose(scores[0], archive['score'][4], atol=1e-12, rtol=0.)
    if int(clean[0]) != archive['clean'][4] or component['selected'][2] != picked:
        raise ValueError('The archived EC² read or raw decoder changed')
    exact_truth = np.flatnonzero(np.all(menu.states == label, axis=1))
    possible = reachable(menu, exact_truth[0]) if len(exact_truth) else np.zeros(len(correct), dtype=bool)
    if (correct.any(axis=1) & ~possible).any():
        raise ValueError('A fitted hypothesis exceeded its exact mixture opportunity')
    y, _ = label_components(len(correct), actual)
    likelihood = weight[:, :3]
    loss = -(y[:, None] * np.log(likelihood.clip(1e-12, 1.))
             + (1. - y[:, None]) * np.log1p(-np.minimum(likelihood, 1. - 1e-12)))
    other = np.arange(len(label)) != history[picked][0]
    different_unread = (menu.states[decoded][:, :, other] != menu.states[decoded[:, :1]][:, :, other]).any(axis=2)
    return {'key': archive['key'], 'history': history, 'address': picked, 'score': scores.tolist(), 'clean': clean.tolist(),
            'replacement': correct.mean(axis=0).tolist(), 'responsibility_loss': (mass @ loss).tolist(),
            'responsibilities': weight.tolist(), 'unread_changes': (mass @ different_unread).tolist(),
            'oracle': [float(mass @ possible), int(possible[actual])],
            'correct': correct.astype(int).tolist(), 'observed': actual, 'witnessed': menu.witnessed.tolist(),
            'unread_proposals': different_unread.astype(int).tolist()}


def run(paths):
    component, old, tree, base, lock, calibration = map(
        rank.load, (paths.component, paths.energy, paths.joint, paths.unary, paths.reader_freeze, paths.calibration))
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (component['stage'] != 'development' or component['source'] != sha(prior.__file__)
            or any(component['inputs'][k] != inputs[k] for k in prior.INPUTS) or lock['model'] != inputs['reader']):
        raise ValueError('Expected the original reader, calibrated decoder, and service folds')
    reader = joblib.load(paths.reader)
    train, dev = (rank.read_split(paths.data / s) for s in ('train', 'dev'))
    ids = [{rank.noisy.fingerprint(d) for d in part[0]} for part in (train, dev)]
    if ids[0] & ids[1] or set.union(*ids) != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('Original training or development sources changed')
    fitting = list(shared.previous.frame_rows(train[0], reader, calibration))
    groups = np.asarray([d.service for d, _ in fitting])
    frozen = (np.asarray(base['fit']['weights']), [tuple(k) for k in tree['named_pairs']],
              {k: np.asarray(v['weights']) for k, v in tree['fit']['uncertain'].items()})
    samples, folds = [], []
    for i, (left, right) in enumerate(GroupKFold(n_splits=4).split(fitting, groups=groups)):
        signed = component['folds'][i]
        if sorted(set(groups[left])) != signed['fit'] or sorted(set(groups[right])) != signed['held']:
            raise ValueError('Changed the original held-service correction fits')
        models, _, unsupported = energy.learn([fitting[j] for j in left], frozen)
        if unsupported:
            raise ValueError('A service fold lost the training terminal support')
        cut = len(samples)
        for j in right:
            d, p = fitting[j]
            possible = tuple(branches(d, p, frozen, models[1]))
            truth, actual = rank.factual(d, p)
            exact = np.flatnonzero(np.all(possible[0].states == truth, axis=1))
            if len(exact) != 1:
                raise ValueError('A training terminal was not in the original closed support')
            samples.extend((d.service, len(possible), menu.design, menu.clean_weight, y - 2, window(menu, exact[0]))
                           for menu, y in zip(possible, actual, strict=True))
        count = len(samples) - cut
        if count != signed['held_addresses']:
            raise ValueError('Changed the original training address count')
        folds.append({'held': signed['held'], 'frames': len(right), 'addresses': count})
        print('Fold', i + 1, 'held', len(right), 'frames', count, 'addresses', flush=True)
    nominal = fit(samples)
    boundaries = [fit_boundary(samples, use_text=b) for b in (False, True)]
    weights = (*nominal, *(weights for weights, _ in boundaries))
    references = {tuple(r['key']): r for r in old['records']}
    controls = {tuple(r['key']): r for r in component['records']}
    rows = []
    frozen_model = np.asarray(old['fit'][1]['weights'])
    for d, p in shared.previous.frame_rows(dev[0], reader, calibration):
        key = (p.cluster, p.service, p.turn)
        rows.append(evaluate(d, p, references.pop(key), controls.pop(key), frozen, frozen_model, weights))
    if references or controls or len(rows) != lock['frames'][1] or len(fitting) != component['training_frames']:
        raise ValueError('Original training or development frame roster changed')
    atomic_json(paths.output, {'source': sha(__file__), 'stage': 'development', 'inputs': inputs, 'methods': ARMS,
                               'training_frames': len(fitting), 'training_addresses': len(samples), 'folds': folds,
                               'weights': [w.tolist() for w in weights], 'boundary_training_responses': [n for _, n in boundaries],
                               'reader_training_services': old['reader_training_services'],
                               'records': rows})
    print('Development', len(rows), 'accuracy', np.mean([r['score'] for r in rows], axis=0).tolist(), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + arg.replace('_', '-'), dest=arg, type=Path, required=True)
    run(cli.parse_args())
