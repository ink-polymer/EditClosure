"""Fit cross-slot dependence around the existing closed SGD reading channel."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_slot_posterior as unary
from . import edit_closure_sgd_coupling as coupling
from .benchmark_edit_closure_sgd_information import information


branch, rank, shared = unary.branch, unary.rank, unary.shared
INPUTS = ('development', 'reader', 'reader_freeze', 'calibration')
FITS = ('balanced', 'uncertain')
VARIANTS = ('independent', *(f'{f}_{k}' for f in FITS for k in (*coupling.KINDS, 'mixed')))
SELECTORS = ('utility', 'ec2', 'mi', 'local')
UNCERTAIN_RIDGE = .002


def public_inputs(dialogue, prefix, weights):
    visible = shared.previous.masked(dialogue, prefix.turn)
    design, declared = unary.features(visible, prefix)
    posterior = [softmax(np.where(p > 0., np.log(np.maximum(p, shared.FLOOR)) + x @ weights, -np.inf))
                 for p, x in zip(prefix.posterior, design, strict=True)]
    ages = np.zeros(len(posterior))
    for slot, (t, *_) in prefix.anchors:
        ages[slot] = 1. / (1. + prefix.turn - t)
    return posterior, [rank.slot.slot_type(d) for d in dialogue.domains], ages, [x.any() for x in declared]


def learn(frames, weights):
    counts = Counter(key for d, _ in frames for key in coupling.pairs(d).values())
    vocabulary = sorted(k for k, n in counts.items() if n >= 128)
    sizes = Counter(d.service for d, _ in frames)
    services = {s: i for i, s in enumerate(sorted(sizes))}
    xs, ms, gs, probabilities, labels = [], [], [], {k: [] for k in coupling.KINDS}, {k: [] for k in coupling.KINDS}
    for d, p in frames:
        posterior, kinds, ages, explicit = public_inputs(d, p, weights)
        truth = d.turns[p.turn].reference
        keys = coupling.pairs(d)
        for i, j in keys:
            xs.append(coupling.pair_context(kinds, posterior, ages, explicit, keys, vocabulary, i, j))
            ms.append(1. / (len(keys) * sizes[d.service]))
            gs.append(services[d.service])
            for k in coupling.KINDS:
                a, b = (coupling.membership(posterior[h], k) for h in (i, j))
                probabilities[k].append((posterior[i][a].sum(), posterior[j][b].sum()))
                labels[k].append(2 * int(a[truth[i]]) + int(b[truth[j]]))
    x, sample_weight, group = map(np.asarray, (xs, ms, gs))
    np.testing.assert_allclose(np.bincount(group, weights=sample_weight), 1., atol=1e-12, rtol=0.)
    coefficients, log = {f: {} for f in FITS}, {f: {} for f in FITS}
    for k in coupling.KINDS:
        a, b = np.asarray(probabilities[k]).T
        informative = np.sqrt(np.maximum(0., a * (1. - a) * b * (1. - b)))
        weighted = sample_weight * (.01 + informative)
        weighted /= np.bincount(group, weights=weighted)[group]
        for f, mass, ridge in zip(FITS, (sample_weight, weighted), (coupling.RIDGE, UNCERTAIN_RIDGE), strict=True):
            coeff, objective = coupling.fit_odds(a, b, np.asarray(labels[k]), x, mass, group, ridge=ridge)
            coefficients[f][k] = coeff
            log[f][k] = {'objective': objective, 'weights': coeff.tolist(), 'ridge': ridge}
    print('Train', len(frames), 'frames', len(xs), 'paired labels', len(vocabulary), 'named pairs', flush=True)
    return vocabulary, coefficients, log, len(xs)


def edge_tables(dialogue, posterior, kinds, ages, explicit, vocabulary, coefficients):
    names = coupling.pairs(dialogue)
    tables = {k: [] for k in coupling.KINDS}
    for i, j in names:
        x = np.asarray(coupling.pair_context(kinds, posterior, ages, explicit, names, vocabulary, i, j))
        for k in coupling.KINDS:
            a, b = posterior[i], posterior[j]
            odds = 4. * np.tanh((x @ coefficients[k]) / 4.)
            factor, info = coupling.edge_factor(a, b, coupling.membership(a, k), coupling.membership(b, k), odds)
            tables[k].append((i, j, factor, info, k))
    return tables


def transport(prefix):
    for slot, (_, prior, keep, writes) in prefix.anchors:
        joint, _, _, _ = rank.noisy.joint_readout(prior, keep, writes, rank.RATE)
        p = prefix.posterior[slot]
        np.testing.assert_allclose(joint.sum(axis=0), p, atol=1e-12, rtol=0.)
        yield slot, np.divide(joint[2:], p, out=np.zeros_like(joint[2:]), where=p > 0.)


def response(states, mass, channel, paid, initial):
    table = mass[None, :] * channel[:, states[:, paid]]
    rate = table.sum(axis=1)
    np.testing.assert_allclose(table.sum(axis=0), mass, atol=1e-12, rtol=0.)
    allowed = np.all((states == initial) | (np.arange(states.shape[1]) == paid), axis=1)
    best = table.argmax(axis=1)
    local = np.where(allowed, table, -np.inf).argmax(axis=1)
    scores = (table[np.arange(len(table)), best].sum(), -rank.noisy.ec2_remaining(table, rate, 1.),
              information(table, rate), table[np.arange(len(table)), local].sum())
    return np.stack((states[best], states[local]), axis=1), scores, rate


def marginal_certificate(posterior, states, channel, paid, answers):
    """Certify response decisions uniformly over all couplings of the fixed marginals."""
    marginal = np.asarray([p[states[:, i]] for i, p in enumerate(posterior)])
    lower = np.maximum(0., marginal.sum(axis=0) - (len(posterior) - 1))
    upper = marginal.min(axis=0)
    mass = channel[:, states[:, paid]]
    target = np.ravel_multi_index(answers.T, tuple(map(len, posterior)))
    guarantee = mass[np.arange(len(answers)), target] * lower[target]
    competitor = mass * upper
    competitor[np.arange(len(answers)), target] = 0.
    other = np.arange(len(posterior)) != paid
    different_unread = (states[:, other][None, :, :] != answers[:, other][:, None, :]).any(axis=2)
    full = guarantee > competitor.max(axis=1) + 1e-12
    unread = guarantee > np.where(different_unread, competitor, 0.).max(axis=1) + 1e-12
    return np.column_stack((full, unread))


def public_policies(dialogue, prefix, weights, vocabulary, coefficients):
    posterior, kinds, ages, explicit = public_inputs(dialogue, prefix, weights)
    graphs = [[]]
    for f in FITS:
        tables = edge_tables(dialogue, posterior, kinds, ages, explicit, vocabulary, coefficients[f])
        graphs.extend([tables[k] for k in coupling.KINDS])
        graphs.append([t for table in tables.values() for t in table])
    channels = list(transport(prefix))
    decoded, statistics, modes, probabilities, graphs_used, rates = [], [], [], [], [], []
    for edges in graphs:
        states, p, picked = coupling.tree_law(posterior, edges)
        initial = states[p.argmax()]
        predictions, utilities, observed = zip(*(response(states, p, law, slot, initial) for slot, law in channels), strict=True)
        rates.append(observed)
        decoded.append(predictions)
        statistics.append(utilities)
        modes.append(initial)
        probabilities.append(p)
        graphs_used.append(picked)
    statistics = np.asarray(statistics)
    np.testing.assert_allclose(statistics[:, :, 2], np.broadcast_to(statistics[0, :, 2], statistics[:, :, 2].shape),
                               atol=2e-11, rtol=0.)
    for variant in rates[1:]:
        for observed, prior in zip(variant, rates[0], strict=True):
            np.testing.assert_allclose(observed, prior, atol=1e-11, rtol=0.)
    certificates = [marginal_certificate(posterior, states, law, slot, answers[:, 0])
                    for (slot, law), answers in zip(channels, decoded[0], strict=True)]
    return decoded, statistics, modes, probabilities, states, graphs_used, certificates


def evaluate(dialogue, prefix, before, weights, vocabulary, coefficients):
    history = [[i, t] for i, (t, *_) in prefix.anchors]
    if history != before['history'] or any(t > prefix.turn for _, t in history):
        raise ValueError('Original legal addresses changed')
    by_model, expected, initial, probabilities, states, graphs, certificates = public_policies(
        dialogue, prefix, weights, vocabulary, coefficients)
    choices = [dict(zip(SELECTORS, unary.best_addresses(stats, before['original']), strict=True)) for stats in expected]
    # True states and actual stored field values enter only after all addresses and answers are fixed.
    truth, observed = rank.factual(dialogue, prefix)
    target = np.ravel_multi_index(truth, tuple(map(len, prefix.posterior)))
    assert tuple(states[target]) == truth
    scores, clean, effects = [], [], []
    for decoded, start, choice in zip(by_model, initial, choices, strict=True):
        factory = [[(2 + y, pred) for y, pred in enumerate(answers)] for answers in decoded]
        value, exact = unary.factual(dialogue, prefix, factory)
        scores.append(value.tolist())
        clean.append(exact.astype(int).tolist())
        q = choice['utility']
        other = np.arange(len(truth)) != history[q][0]
        answers = decoded[q][:, 0, :][:, other]
        cross = (answers != start[other]).any(axis=1)
        gains = ((answers == np.asarray(truth)[other]) & (start[other] != np.asarray(truth)[other])).any(axis=1)
        losses = ((answers != np.asarray(truth)[other]) & (start[other] == np.asarray(truth)[other])).any(axis=1)
        weights_y = rank.RATE / len(answers) + (1. - rank.RATE) * (np.arange(len(answers)) == observed[q] - 2)
        effects.append([float(weights_y @ v) for v in (cross, gains, losses)])
    certified = [rank.RATE * cert.mean(axis=0) + (1. - rank.RATE) * cert[y - 2]
                 for cert, y in zip(certificates, observed, strict=True)]
    np.testing.assert_allclose(np.asarray(scores)[0, :, 0], np.asarray(before['score'])[:, 3], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(np.asarray(clean)[0, :, 0], np.asarray(before['clean'])[:, 3])
    return {'key': before['key'], 'history': history, 'original': before['original'], 'choices': choices,
            'utility': expected.tolist(), 'scores': scores, 'clean': clean, 'modes': np.asarray(initial).tolist(),
            'label': truth, 'observed': observed, 'graph': graphs, 'effect': effects, 'certified': np.asarray(certified).tolist(),
            'probability': [float(p[target]) for p in probabilities]}


def run(paths):
    before, lock, calibration = map(rank.load, (paths.development, paths.reader_freeze, paths.calibration))
    identity = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (before['stage'] != 'development' or before['source'] != sha(unary.__file__) or lock['model'] != identity['reader']
            or any(before['inputs'][k] != identity[k] for k in INPUTS if k != 'development')):
        raise ValueError('Expected the pinned SGD reader, split and unary calibrator')
    reader = joblib.load(paths.reader)
    train, dev = [branch.replay.screen.read_split(paths.data/s) for s in ('train', 'dev')]
    train_keys, dev_keys = ({rank.noisy.fingerprint(d) for d in part[0]} for part in (train, dev))
    if train_keys & dev_keys or train_keys | dev_keys != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('Training and development sources overlap or changed')
    train_frames = list(shared.previous.frame_rows(train[0], reader, calibration))
    if len(train_frames) != lock['frames'][0] or len(train_frames) != before['training_frames']:
        raise ValueError('Supervision roster changed')
    weights = np.asarray(before['fit']['weights'])
    vocabulary, coefficients, fit, labels = learn(train_frames, weights)
    archive = {tuple(r['key']): r for r in before['records']}
    rows = [evaluate(d, p, archive.pop((p.cluster, p.service, p.turn)), weights, vocabulary, coefficients)
            for d, p in shared.previous.frame_rows(dev[0], reader, calibration)]
    if archive or len(rows) != lock['frames'][1]:
        raise ValueError('Development roster changed')
    seen = set(before['reader_training_services'])
    for group, panel in (('all', rows), ('unseen', [r for r in rows if r['key'][1] not in seen])):
        print(group, {k: 100. * float(np.mean([r['scores'][i][r['choices'][i]['utility']][0] for r in panel]))
                      for i, k in enumerate(VARIANTS)}, flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(coupling.__file__),
                 'inputs': identity, 'variants': VARIANTS, 'selectors': SELECTORS, 'training_frames': len(train_frames),
                 'pair_labels': labels, 'named_pairs': vocabulary, 'fit': fit, 'reader_training_services': sorted(seen), 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + arg.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
