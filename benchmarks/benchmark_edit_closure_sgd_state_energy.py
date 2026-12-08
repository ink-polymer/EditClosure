"""Fit whole-state corrections with the original closed SGD response kernel."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_cross_channel as cross


joint, unary, rank, shared = cross.joint, cross.unary, cross.rank, cross.shared
INPUTS = ('joint', 'unary', 'cross', 'reader', 'reader_freeze', 'calibration')
METHODS = ('frozen_tree', 'additive', 'state_shape', 'matched_independent', 'state_shape_ec2', 'state_shape_mi', 'state_shape_local')
CORE = ('slot_confidence', 'active', 'selected', 'unbacked', 'cleared_anchor')
INTERACTIONS = ('active_pair', 'miss_pair', 'unbacked_pair', 'selected_pair', 'literal_collision', 'active_uncertainty')


def pair_rate(value):
    count = value.sum(axis=1)
    n = value.shape[1]
    return count * (count - 1.) / max(n * (n - 1.), 1)


def features(dialogue, prefix, states, posterior, kinds, explicit):
    columns = np.arange(states.shape[1])
    active = states > 0
    top = np.array([p.argmax() for p in posterior])
    deviates = states != top
    support = np.column_stack([table[states[:, i]] for i, table in enumerate(explicit)])
    evidence_exists = np.array([bool(table.any()) for table in explicit])
    contradicted = evidence_exists & ~support
    anchored = np.isin(columns, [i for i, _ in prefix.anchors])
    confidence = np.column_stack([np.log(np.maximum(p[states[:, i]], shared.FLOOR) / p.max())
                                  for i, p in enumerate(posterior)])
    collisions, pairs = np.zeros(len(states)), 0
    for i, kind in enumerate(kinds):
        for j in range(i):
            if kind != 'enum' or kinds[j] != 'enum':
                continue
            a, b = (np.asarray(dialogue.domains[k])[states[:, k]] for k in (i, j))
            collisions += (states[:, i] >= 2) & (states[:, j] >= 2) & (a == b)
            pairs += 1
    uncertainty = float(np.mean([1. - p.max() for p in posterior]))
    return np.column_stack((confidence.clip(-10., 0.).mean(axis=1) / 10., active.mean(axis=1), support.mean(axis=1),
                            contradicted.mean(axis=1), ((states == 0) & anchored).mean(axis=1),
                            pair_rate(active), pair_rate(deviates), pair_rate(contradicted), pair_rate(support),
                            collisions / max(pairs, 1), pair_rate(active) * uncertainty))


def public(dialogue, prefix, frozen):
    dialogue = shared.previous.masked(dialogue, prefix.turn)
    weights, vocabulary, coefficients = frozen
    x, evidence = unary.features(dialogue, prefix)
    marginals = [softmax(np.where(p > 0, np.log(np.maximum(p, shared.FLOOR)) + row @ weights, -np.inf))
                 for p, row in zip(prefix.posterior, x, strict=True)]
    kinds = [rank.slot.slot_type(d) for d in dialogue.domains]
    ages = np.zeros(len(marginals))
    for i, (t, *_) in prefix.anchors:
        ages[i] = 1. / (1. + prefix.turn - t)
    tables = joint.edge_tables(dialogue, marginals, kinds, ages, [a.any() for a in evidence], vocabulary, coefficients)
    states, mass, graph = joint.coupling.tree_law(marginals, [edge for entries in tables.values() for edge in entries])
    used = mass > 0.
    states, mass = states[used], mass[used]
    x = features(dialogue, prefix, states, marginals, kinds, evidence)
    return states, mass, x, graph


def learn(rows, frozen):
    counts = Counter(d.service for d, _ in rows)
    groups = {s: i for i, s in enumerate(sorted(counts))}
    parts, designs, masses, positions = [], [], [], []
    unsupported = Counter()
    for dialogue, prefix in rows:
        states, mass, x, _ = public(dialogue, prefix, frozen)
        label = dialogue.turns[prefix.turn].reference
        match = np.flatnonzero(np.all(states == label, axis=1))
        if len(match) == 0:
            unsupported[dialogue.service] += 1
            continue
        designs.append(x)
        masses.append(np.log(mass))
        positions.append(int(match[0]))
        parts.append(groups[dialogue.service])
    lengths = [len(p) for p in masses]
    starts = np.r_[0, np.cumsum(lengths[:-1])]
    segments = np.repeat(np.arange(len(lengths)), lengths)
    service = np.asarray(parts)
    weights = 1. / np.bincount(service)[service]
    batch = (np.concatenate(designs), np.concatenate(masses), starts, segments, starts + positions, weights, service)
    fits = [shared.trial.prior.fit(batch, tuple(range(n))) for n in (len(CORE), len(CORE) + len(INTERACTIONS))]
    print('Fitted', len(rows), 'training decisions', len(service), 'supported', len(segments), 'candidate states', flush=True)
    return [v for v, _ in fits], [r for _, r in fits], dict(unsupported)


def independent(mass, states, dimensions):
    marginals = [np.bincount(states[:, i], weights=mass, minlength=n) for i, n in enumerate(dimensions)]
    probability = np.prod([p[states[:, i]] for i, p in enumerate(marginals)], axis=0)
    np.testing.assert_allclose(probability.sum(), 1., atol=1e-12, rtol=0.)
    for i, p in enumerate(marginals):
        np.testing.assert_allclose(np.bincount(states[:, i], weights=probability, minlength=len(p)), p, atol=1e-12, rtol=0.)
    return probability


def evaluate(d, p, old, frozen, fit):
    states, mass, design, graph = public(d, p, frozen)
    if [list(edge) for edge in graph] != old['graph'][-1]:
        raise ValueError('The original joint graph changed')
    history = [[i, t] for i, (t, *_) in p.anchors]
    if history != old['history'] or any(t > p.turn for _, t in history):
        raise ValueError('The original legal single read changed')
    additive, shape = (softmax(np.log(mass) + design @ w) for w in fit)
    factorized = independent(shape, states, tuple(map(len, d.domains)))
    options, statistics = [], []
    for model in (mass, additive, shape, factorized):
        result = [cross.decisions(states, model, law[:, states[:, paid]].T, paid) for paid, law in joint.transport(p)]
        predictions, utility = zip(*result, strict=True)
        options.append(predictions)
        statistics.append(utility)
    values = np.asarray(statistics)
    # The same marginals and same paid-slot kernel imply the same mutual information.
    np.testing.assert_allclose(values[2, :, 2], values[3, :, 2], atol=1e-11, rtol=0.)
    picks = [unary.best_addresses(stats, old['original']) for stats in values]
    target, observed = rank.factual(d, p)
    score, clean = zip(*(unary.factual(d, p, [[(i + 2, r) for i, r in enumerate(a)] for a in responses])
                         for responses in options), strict=True)
    np.testing.assert_allclose(score[0], old['scores'][-1], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(clean[0], old['clean'][-1])
    np.testing.assert_allclose(values[0], old['utility'][-1], atol=2e-11, rtol=0.)
    arms = [(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (2, 2), (2, 3)]
    selected = [picks[m][k] for m, k in arms]
    outcome = [float(score[m][q, int(k == 3)]) for (m, k), q in zip(arms, selected, strict=True)]
    exact = [int(clean[m][q, int(k == 3)]) for (m, k), q in zip(arms, selected, strict=True)]
    q = selected[2]
    y = observed[q] - 2
    paid = history[q][0]
    joint_answer = options[2][q][:, 0]
    independent_answer = options[3][q][:, 0]
    local_answer = options[2][q][:, 1]
    initial = states[shape.argmax()]
    others = np.arange(len(target)) != paid
    weights = rank.RATE / len(joint_answer) + (1. - rank.RATE) * (np.arange(len(joint_answer)) == y)
    effects = ((joint_answer[:, others] != independent_answer[:, others]).any(axis=1),
               (joint_answer == target).all(axis=1) & ~(independent_answer == target).all(axis=1),
               (independent_answer == target).all(axis=1) & ~(joint_answer == target).all(axis=1))
    supports = np.all(states == target, axis=1)
    likelihood = [float(pv[supports].sum()) for pv in (mass, additive, shape, factorized)]
    return {'key': old['key'], 'history': history, 'selected': selected, 'score': outcome, 'clean': exact,
            'factual_likelihood': likelihood, 'same_address_comparison': [float(weights @ a) for a in effects],
            'read_effects': [float(weights @ a) for a in ((joint_answer[:, others] != initial[others]).any(axis=1),
                                                         (joint_answer != local_answer).any(axis=1))],
            'shape_scores': score[2].tolist(), 'shape_utility': values[2].tolist(), 'shape_clean': clean[2].astype(int).tolist(),
            'frozen_scores': score[0].tolist(), 'frozen_utility': values[0].tolist()}


def run(paths):
    tree, unary_doc, previous, lock, calibration = map(rank.load, (paths.joint, paths.unary, paths.cross,
                                                                  paths.reader_freeze, paths.calibration))
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (tree['stage'] != 'development' or previous['stage'] != 'development'
            or previous['source'] != sha(cross.__file__) or lock['model'] != inputs['reader']
            or any(previous['inputs'][k] != inputs[k] for k in ('joint', 'unary', 'reader', 'reader_freeze', 'calibration'))):
        raise ValueError('Expected the previously verified model and data split')
    reader = joblib.load(paths.reader)
    training, development = (rank.read_split(paths.data / s) for s in ('train', 'dev'))
    groups = [{rank.noisy.fingerprint(d) for d in x[0]} for x in (training, development)]
    if groups[0] & groups[1] or set.union(*groups) != set(reader['fit_text']) or [training[2], development[2]] != lock['datasets'][:2]:
        raise ValueError('Original development or fitting inputs changed')
    frozen = (np.asarray(unary_doc['fit']['weights']), [tuple(k) for k in tree['named_pairs']],
              {k: np.asarray(v['weights']) for k, v in tree['fit']['uncertain'].items()})
    rows = list(shared.previous.frame_rows(training[0], reader, calibration))
    if len(rows) != tree['training_frames'] or len(rows) != lock['frames'][0]:
        raise ValueError('Changed the original training frame count')
    models, fit, unsupported = learn(rows, frozen)
    original = {tuple(r['key']): r for r in tree['records']}
    records = [evaluate(d, p, original.pop((p.cluster, p.service, p.turn)), frozen, models)
               for d, p in shared.previous.frame_rows(development[0], reader, calibration)]
    if original or len(records) != lock['frames'][1]:
        raise ValueError('Changed the original development roster')
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': inputs,
                'training_frames': len(rows), 'unsupported_training': unsupported,
                'fit': fit, 'features': [*CORE, *INTERACTIONS], 'methods': METHODS,
                'reader_training_services': tree['reader_training_services'], 'records': records})
    print('Development decisions', len(records), 'mean', np.mean([r['score'] for r in records], axis=0).tolist(), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + arg.replace('_', '-'), dest=arg, type=Path, required=True)
    run(cli.parse_args())
