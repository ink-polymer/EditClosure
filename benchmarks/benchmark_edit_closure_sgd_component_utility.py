"""Calibrate factual and uniform-replacement success for the same frozen one-read decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax, xlogy
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_state_energy as energy


joint, cross, rank, shared = energy.joint, energy.cross, energy.rank, energy.shared
RATE = rank.RATE
INPUTS = ('energy', 'joint', 'unary', 'reader', 'reader_freeze', 'calibration')
METHODS = ('frozen_tree', 'analytic_utility', 'ec2', 'mi', 'matched_independent',
           'direct_calibration', 'component_calibration', 'guarded_component', 'service_agreement', 'pair_residual')


@dataclass(frozen=True)
class Menu:
    addresses: tuple
    utility: np.ndarray
    clean_features: np.ndarray
    replacement_features: np.ndarray
    predicted_components: np.ndarray
    answers: tuple
    constant: np.ndarray


def profiles(dialogue, prefix, frozen, coefficients):
    states, prior, design, _ = energy.public(dialogue, prefix, frozen)
    mass = softmax(np.log(prior) + design @ coefficients)
    mode = states[mass.argmax()]
    utilities, model_components, replacement, factual, answers, constant = [], [], [], [], [], []
    addresses = tuple((i, t) for i, (t, *_) in prefix.anchors)
    for (i, k), (slot, (_, _, keep, _)) in zip(joint.transport(prefix), prefix.anchors, strict=True):
        if i != slot:
            raise ValueError('Mismatched response kernel and address')
        kernel = k[:, states[:, i]].T
        pair, utility = cross.decisions(states, mass, kernel, i)
        selected = pair[:, 0]
        ids = np.ravel_multi_index(selected.T, tuple(map(len, dialogue.domains)))
        state_ids = np.ravel_multi_index(states.T, tuple(map(len, dialogue.domains)))
        indices = np.searchsorted(state_ids, ids)
        wins = mass[indices]
        alphabet = len(selected)
        draws = kernel.T @ mass
        chance = float(wins.mean())
        expected = float((utility[0] - RATE * chance) / (1. - RATE))
        if not -1e-12 <= expected <= 1. + 1e-12:
            raise ValueError('Expected clean correctness left [0, 1]')
        unique, counts = np.unique(ids, return_counts=True)
        static = len(unique) == 1
        response_frequency = counts / alphabet
        emit = np.searchsorted(state_ids, unique)
        coverage = float(mass[emit].sum())
        # These features depend on the response histogram, not on the address or order of responses.
        uniform = [chance, coverage, response_frequency.max(), float(-xlogy(response_frequency, response_frequency).sum()),
                   float(mass.max()), float(np.sum(response_frequency * (states[emit] == mode).mean(axis=1)))]
        extras = [expected, float(draws.max()), float(draws @ (selected[:, i] == np.arange(2, 2 + alphabet))),
                  float(draws @ (selected[:, i] != mode[i])), keep, 1. / (1. + prefix.turn - addresses[len(answers)][1]),
                  1. / alphabet, *(float(rank.slot.slot_type(dialogue.domains[i]) == kind)
                                   for kind in ('enum', 'boolean', 'numeric'))]
        replacement.append(uniform)
        factual.append([*uniform, *([0.] * len(extras) if static else extras)])
        model_components.append((np.clip(expected, 0., 1.), chance))
        utilities.append(utility)
        answers.append(selected)
        constant.append(static)
    return Menu(addresses, np.asarray(utilities), np.asarray(factual), np.asarray(replacement),
                np.asarray(model_components), tuple(answers), np.asarray(constant))


def realized(dialogue, prefix, menu):
    truth, logs = rank.factual(dialogue, prefix)
    outcomes = []
    for table, value in zip(menu.answers, logs, strict=True):
        correct = np.all(table == truth, axis=1)
        if not 0 <= value - 2 < len(correct):
            raise ValueError('Factual storage value is outside the original channel')
        outcomes.append((int(correct[value - 2]), float(correct.mean())))
    return np.asarray(outcomes)


def offset(probability):
    return logit(np.clip(probability, .001, .999))


def fit_head(x, initial, target, weights):
    bias = offset(initial)
    design = np.column_stack((np.ones(len(x)), x))
    ridge = .01

    def objective(beta):
        logits = bias + design @ beta
        loss = weights @ (np.logaddexp(0., logits) - target * logits)
        error = weights * (expit(logits) - target)
        return float(loss + .5 * ridge * (beta @ beta)), design.T @ error + ridge * beta

    fit = minimize(objective, np.zeros(design.shape[1]), method='L-BFGS-B', jac=True)
    if not fit.success:
        raise ValueError(f'Component calibration failed: {fit.message}')
    return fit.x


def fit(ledger):
    counts = Counter(name for name, _, _ in ledger)
    weights = np.concatenate([np.full(len(m.addresses), 1. / (counts[name] * len(m.addresses))) for name, m, _ in ledger])
    weights /= weights.sum()
    common = np.concatenate([m.clean_features for _, m, _ in ledger])
    randomized = np.concatenate([m.replacement_features for _, m, _ in ledger])
    expected = np.concatenate([m.predicted_components for _, m, _ in ledger])
    values = np.concatenate([truth for _, _, truth in ledger])
    mix = np.array([1. - RATE, RATE])
    return (fit_head(common, expected @ mix, values @ mix, weights),
            fit_head(common, expected[:, 0], values[:, 0], weights),
            fit_head(randomized, expected[:, 1], values[:, 1], weights))


def fit_pairs(ledger):
    """Fit the residual signed difference, without an address-specific intercept."""
    mix = np.array([1. - RATE, RATE])
    counts = Counter(s for s, _, _ in ledger)
    inputs, targets, weights = [], [], []
    for service, menu, outcome in ledger:
        i, j = np.triu_indices(len(menu.addresses), 1)
        x = menu.clean_features
        residual = outcome @ mix - menu.utility[:, 0]
        inputs.append(x[i] - x[j])
        targets.append(residual[i] - residual[j])
        weights.append(np.full(len(i), 1. / (counts[service] * len(i))))
    mass = np.concatenate(weights)
    model = Ridge(alpha=.01, fit_intercept=False)
    model.fit(np.concatenate(inputs), np.concatenate(targets), sample_weight=mass / mass.sum())
    return model.coef_


def estimate(menu, weights):
    direct, factual, replacement = weights
    apply = lambda x, p, w: expit(offset(p) + w[0] + x @ w[1:])
    clean, uniform = menu.predicted_components.T
    x, z = menu.clean_features, menu.replacement_features
    randomized = apply(z, uniform, replacement)
    predicted_clean = np.where(menu.constant, randomized, apply(x, clean, factual))
    predicted = (1. - RATE) * predicted_clean + RATE * randomized
    whole = apply(x, menu.utility[:, 0], direct)
    return whole, predicted, np.column_stack((predicted_clean, randomized))


def choices(menu, original, model, ensemble, pairs):
    expected, ec2, mi, _ = energy.unary.best_addresses(menu.utility, original)
    direct, component, parts = estimate(menu, model)
    winner, proposed = [energy.unary.best_addresses(x[:, None], ec2)[0] for x in (direct, component)]
    selected = proposed if component[proposed] > component[ec2] + 1e-12 else ec2
    guarded = selected if menu.utility[selected, 0] >= menu.utility[ec2, 0] - 1e-12 else ec2
    gains = np.array([estimate(menu, each)[1] for each in ensemble])
    agreement = guarded if np.all(gains[:, guarded] > gains[:, ec2] + 1e-12) else ec2
    pair_potential = menu.utility[:, 0] + menu.clean_features @ pairs
    pair_pick = energy.unary.best_addresses(pair_potential[:, None], ec2)[0]
    return (expected, ec2, mi, winner, selected, guarded, agreement, pair_pick), (direct, component, parts, pair_potential)


def run(paths):
    previous, tree, base, lock, calibration = map(rank.load, (paths.energy, paths.joint, paths.unary,
                                                             paths.reader_freeze, paths.calibration))
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (previous['stage'] != 'development' or previous['source'] != sha(energy.__file__)
            or lock['model'] != inputs['reader'] or any(previous['inputs'][k] != inputs[k]
               for k in ('joint', 'unary', 'reader', 'reader_freeze', 'calibration'))):
        raise ValueError('Expected the verified SGD development run')
    reader = joblib.load(paths.reader)
    train, dev = (rank.read_split(paths.data / s) for s in ('train', 'dev'))
    identities = [{rank.noisy.fingerprint(d) for d in x[0]} for x in (train, dev)]
    if identities[0] & identities[1] or set.union(*identities) != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('Training and development inputs changed')
    frames = list(shared.previous.frame_rows(train[0], reader, calibration))
    if len(frames) != previous['training_frames']:
        raise ValueError('The original SGD training roster changed')
    groups = np.asarray([d.service for d, _ in frames])
    frozen = (np.asarray(base['fit']['weights']), [tuple(k) for k in tree['named_pairs']],
              {k: np.asarray(v['weights']) for k, v in tree['fit']['uncertain'].items()})
    ledger, folds, partitions = [], [], []
    for fit_indices, held in GroupKFold(n_splits=4).split(frames, groups=groups):
        training, held_services = set(groups[fit_indices]), set(groups[held])
        if training & held_services:
            raise ValueError('Terminal correction overlaps held services')
        w, _, unsupported = energy.learn([frames[i] for i in fit_indices], frozen)
        if unsupported:
            raise ValueError('Original terminal support changed in folding')
        entries = []
        for i in held:
            d, p = frames[i]
            menu = profiles(d, p, frozen, w[1])
            entries.append((d.service, menu, realized(d, p, menu)))
        partitions.append(entries)
        ledger.extend(entries)
        folds.append({'fit': sorted(training), 'held': sorted(held_services), 'fit_frames': len(fit_indices),
                      'held_frames': len(held), 'held_addresses': sum(len(m.addresses) for _, m, _ in entries)})
        print('Fold', len(folds), folds[-1], flush=True)
    model = fit(ledger)
    ensemble = [fit([row for part in partitions if part is not excluded for row in part]) for excluded in partitions]
    pairs = fit_pairs(ledger)
    archived = {tuple(r['key']): r for r in previous['records']}
    original = {tuple(r['key']): r['original'] for r in tree['records']}
    weights = np.asarray(previous['fit'][1]['weights'])
    rows = []
    for d, p in shared.previous.frame_rows(dev[0], reader, calibration):
        key = (p.cluster, p.service, p.turn)
        saved = archived.pop(key)
        menu = profiles(d, p, frozen, weights)
        if saved['history'] != list(map(list, menu.addresses)) or any(t > p.turn for _, t in menu.addresses):
            raise ValueError('The legal one-read interface changed')
        selected, prediction = choices(menu, original.pop(key), model, ensemble, pairs)
        truth = realized(d, p, menu)
        observed = truth @ np.array([1. - RATE, RATE])
        np.testing.assert_allclose(menu.utility, saved['shape_utility'], atol=2e-11, rtol=0.)
        np.testing.assert_allclose(observed, np.asarray(saved['shape_scores'])[:, 0], atol=1e-12, rtol=0.)
        if list(selected[:3]) != [saved['selected'][i] for i in (2, 4, 5)]:
            raise ValueError('The frozen utility and matched controls changed')
        all_choices = [saved['selected'][0], *selected[:3], saved['selected'][3], *selected[3:]]
        score = [saved['score'][0], *observed[list(selected[:3])], saved['score'][3], *observed[list(selected[3:])]]
        rows.append({'key': key, 'history': menu.addresses, 'selected': all_choices, 'score': score,
                     'predicted': [v.tolist() for v in prediction], 'actual_components': truth.tolist(),
                     'model_components': menu.predicted_components.tolist()})
    if archived or original or len(rows) != lock['frames'][1] or len(ledger) != len(frames):
        raise ValueError('The original training or development roster was omitted')
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': inputs,
                'training_frames': len(ledger), 'training_addresses': sum(r['held_addresses'] for r in folds),
                'fit': [w.tolist() for w in model], 'pair_fit': pairs.tolist(), 'folds': folds, 'methods': METHODS,
                'reader_training_services': previous['reader_training_services'], 'records': rows})
    print('Development', len(rows), 'mean', np.mean([r['score'] for r in rows], axis=0).tolist(), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + arg.replace('_', '-'), dest=arg, type=Path, required=True)
    run(cli.parse_args())
