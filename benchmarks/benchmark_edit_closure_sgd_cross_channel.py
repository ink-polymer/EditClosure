"""Test state-dependent historical log evidence beyond the slot being read."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_joint_posterior as joint
from . import benchmark_edit_closure_sgd_read_conditional as own
from .benchmark_edit_closure_sgd_information import information


unary, rank, shared = joint.unary, joint.rank, joint.shared
INPUTS = ('joint', 'unary', 'conditional', 'reader', 'reader_freeze', 'calibration')
MODELS = ('tree_original', 'tree_own', 'tree_context', 'tree_cross', 'independent_context')
SELECTORS = joint.SELECTORS


def slot_profiles(dialogue, prefix, posterior):
    tables = own.witnesses(dialogue, prefix.turn)
    profiles = []
    for p, t in zip(posterior, tables, strict=True):
        values = np.arange(len(p))
        surprise = np.log(np.maximum(p, shared.FLOOR) / p.max()).clip(-8., 0.) / 8.
        profiles.append(np.column_stack((values > 0, values == p.argmax(), surprise, t[:, 0], t[:, 2])))
    return profiles


def bases(anchor, turn, witness, coefficient):
    columns = []
    for value in range(len(anchor[1])):
        _, logp, x = own.log_value_features(anchor, value, turn, witness)
        columns.append(logp + x @ coefficient)
    return np.asarray(columns)


def offslot_design(dialogue, prefix, posterior, profiles, q, states, contextual=False):
    """Represent other slots as hypotheses or as their public marginal means."""
    paid, anchor = prefix.anchors[q]
    anchor_time = anchor[0]
    keep = anchor[2]
    count = len(dialogue.domains[paid]) - 2
    others = [i for i in range(len(profiles)) if i != paid]
    active = {i for i, (t, *_) in prefix.anchors if t == anchor_time and i != paid}
    if not others:
        raise ValueError('Off-slot evidence requires another legal slot in the schema')
    n = len(states)
    data = {i: np.broadcast_to(posterior[i] @ profiles[i], (n, profiles[i].shape[1]))
            if contextual else profiles[i][states[:, i]] for i in others}
    other = np.mean(list(data.values()), axis=0)
    concurrent = np.mean([data[i] for i in sorted(active)], axis=0) if active else np.zeros_like(other)
    time = prefix.turn - anchor_time
    age = time / (1. + time)
    paid_value = states[:, paid]
    candidate = np.arange(2, 2 + count)
    own_match = paid_value[:, None] == candidate
    # Match surface values only when both slots are named categorical fields. Numeric and Boolean alphabets are shared for unrelated reasons.
    literal_match = np.zeros((n, count))
    concurrent_match = np.zeros((n, count))
    if rank.slot.slot_type(dialogue.domains[paid]) == 'enum':
        labels = np.asarray(dialogue.domains[paid][2:])
        for i in others:
            if rank.slot.slot_type(dialogue.domains[i]) != 'enum':
                continue
            same = np.asarray(dialogue.domains[i])[:, None] == labels
            hint = (posterior[i] @ same)[None, :] if contextual else same[states[:, i]]
            literal_match += hint
            if i in active:
                concurrent_match += hint
    same = own_match[:, :, None]
    own_context = np.column_stack((np.ones(n), np.full(n, age), np.full(n, 1. - keep)))
    return np.concatenate((same * np.column_stack((own_context, other, concurrent))[:, None, :],
                           np.stack((literal_match, concurrent_match, literal_match * (1. - own_match)), axis=2)), axis=2)


def fit(training, unary_weights, channel_weights):
    groups = Counter(d.service for d, _ in training)
    partition = {name: i for i, name in enumerate(sorted(groups))}
    design = [[], []]
    base, targets, sizes, average, services = [], [], [], [], []
    disagreement = Counter()
    for dialogue, prefix in training:
        visible = shared.previous.masked(dialogue, prefix.turn)
        posterior, *_ = joint.public_inputs(visible, prefix, unary_weights)
        profiles = slot_profiles(visible, prefix, posterior)
        witnesses = own.frame_witnesses(visible, prefix)
        truth, values = rank.factual(dialogue, prefix)
        state = np.asarray([truth])
        for q, ((paid, anchor), witness) in enumerate(zip(prefix.anchors, witnesses, strict=True)):
            _, logp, x = own.log_value_features(anchor, truth[paid], prefix.turn, witness)
            logits = logp + x @ channel_weights
            for i, contextual in enumerate((True, False)):
                design[i].append(offslot_design(visible, prefix, posterior, profiles, q, state, contextual)[0])
            base.append(logits)
            targets.append(values[q] - 2)
            sizes.append(len(logits))
            average.append(1. / (groups[dialogue.service] * len(prefix.anchors)))
            services.append(partition[dialogue.service])
            if values[q] != truth[paid]:
                disagreement[dialogue.service] += 1
    start = np.r_[0, np.cumsum(sizes[:-1])]
    common = (np.concatenate(base), start, np.repeat(np.arange(len(start)), sizes), start + np.asarray(targets),
              np.asarray(average), np.asarray(services))
    weights, receipts = [], []
    for batch in design:
        x = np.concatenate(batch)
        coefficient, received = own.branch.trial.prior.fit((x, *common), tuple(range(x.shape[1])))
        weights.append(coefficient)
        receipts.append(received)
    print('Trained on', len(training), 'frames and', len(start), 'historical log values', flush=True)
    return weights, receipts, len(start), dict(sorted(disagreement.items()))


def reading_channel(base, design=None, weights=None):
    clean = softmax(base if design is None else base + design @ weights, axis=1)
    return clean, (1. - rank.RATE) * clean + rank.RATE / clean.shape[1]


def decisions(states, probability, channel, paid):
    mass = (probability[:, None] * channel).T
    initial = states[probability.argmax()]
    local = np.all((states == initial) | (np.arange(states.shape[1]) == paid), axis=1)
    hit = mass.argmax(axis=1)
    own_only = np.where(local, mass, -np.inf).argmax(axis=1)
    responses = mass.sum(axis=1)
    area = np.arange(len(responses))
    scores = (mass[area, hit].sum(), -rank.noisy.ec2_remaining(mass, responses, 1.),
              information(mass, responses), mass[area, own_only].sum())
    np.testing.assert_allclose(mass.sum(axis=0), probability, atol=1e-12, rtol=0.)
    return np.stack((states[hit], states[own_only]), axis=1), scores


def public_policies(dialogue, prefix, fit_state, channel_weights, fit_channel):
    visible = shared.previous.masked(dialogue, prefix.turn)
    unary_weights, vocabulary, coefficients = fit_state
    posterior, kinds, ages, explicit = joint.public_inputs(visible, prefix, unary_weights)
    tables = joint.edge_tables(visible, posterior, kinds, ages, explicit, vocabulary, coefficients)
    states, tree, graph = joint.coupling.tree_law(posterior, [t for rows in tables.values() for t in rows])
    _, independent, _ = joint.coupling.tree_law(posterior, [])
    profiles = slot_profiles(visible, prefix, posterior)
    witnesses = own.frame_witnesses(visible, prefix)
    options, stats, likelihood = [], [], []
    for q, ((paid, anchor), (_, original), witness) in enumerate(zip(prefix.anchors, joint.transport(prefix), witnesses, strict=True)):
        base = bases(anchor, prefix.turn, witness, channel_weights)[states[:, paid]]
        laws = [reading_channel(base)]
        for i, contextual in enumerate((True, False)):
            evidence = offslot_design(visible, prefix, posterior, profiles, q, states, contextual)
            laws.append(reading_channel(base, evidence, fit_channel[i]))
        channels = [original[:, states[:, paid]].T, *(noisy for _, noisy in laws), laws[1][1]]
        predictions, values = zip(*(decisions(states, p, k, paid) for p, k in zip((tree, tree, tree, tree, independent), channels, strict=True)), strict=True)
        options.append(predictions)
        stats.append(values)
        likelihood.append([clean for clean, _ in laws])
    return options, np.asarray(stats).transpose(1, 0, 2), likelihood, states, tree, independent, graph


def evaluate(dialogue, prefix, old, fit_state, channel_weights, fit_channel):
    options, expected, likelihood, states, tree, independent, graph = public_policies(
        dialogue, prefix, fit_state, channel_weights, fit_channel)
    history = [[i, t] for i, (t, *_) in prefix.anchors]
    original = old['original']
    if history != old['history'] or any(t > prefix.turn for _, t in history):
        raise ValueError('A candidate changed the original legal address set')
    selection = [dict(zip(SELECTORS, unary.best_addresses(u, original), strict=True)) for u in expected]
    # The logged values appear below only in factual scoring and the conditional likelihood diagnostic.
    truth, observed = rank.factual(dialogue, prefix)
    index = np.ravel_multi_index(truth, tuple(map(len, prefix.posterior)))
    scores, clean = [], []
    for by_model in zip(*options, strict=True):
        value, exact = unary.factual(dialogue, prefix, [[(2 + i, r) for i, r in enumerate(v)] for v in by_model])
        scores.append(value.tolist())
        clean.append(exact.astype(int).tolist())
    prev = old['graph'][-1]
    assert [list(e) for e in graph] == prev
    np.testing.assert_allclose(expected[0], old['utility'][-1], atol=2e-11, rtol=0.)
    np.testing.assert_allclose(scores[0], old['scores'][-1], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(clean[0], old['clean'][-1])
    q = selection[3]['utility']
    paid = history[q][0]
    others = np.arange(len(truth)) != paid
    prediction = options[q][3][:, 0, :]
    control = options[q][2][:, 0, :]
    changed = prediction[:, others] != control[:, others]
    corrected = (prediction[:, others] == np.asarray(truth)[others]) & changed
    regressed = (control[:, others] == np.asarray(truth)[others]) & changed
    mass = rank.RATE / len(prediction) + (1. - rank.RATE) * (np.arange(len(prediction)) == observed[q] - 2)
    effect = [float(mass @ x.any(axis=1)) for x in (changed, corrected, regressed)]
    return {'key': old['key'], 'history': history, 'original': original, 'choices': selection,
            'utility': expected.tolist(), 'scores': scores, 'clean': clean, 'effect': effect,
            'mismatch': [x != truth[i] for x, (i, _) in zip(observed, history, strict=True)],
            'alphabet': [len(x[0]) for x in options],
            'likelihood': [[float(k[index, y - 2]) for k in laws] for laws, y in zip(likelihood, observed, strict=True)]}


def run(paths):
    tree, base, read, lock, calibration = map(rank.load, (paths.joint, paths.unary, paths.conditional,
                                                          paths.reader_freeze, paths.calibration))
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (tree['stage'] != base['stage'] or read['stage'] != base['stage'] or base['stage'] != 'development'
            or tree['source'] != sha(joint.__file__) or tree['implementation'] != sha(joint.coupling.__file__)
            or tree['inputs']['development'] != inputs['unary'] or read['source'] != sha(own.__file__)
            or any(doc['inputs'][k] != inputs[k] for doc in (tree, base, read) for k in ('reader', 'reader_freeze', 'calibration'))
            or lock['model'] != inputs['reader']):
        raise ValueError('Expected the original frozen SGD models and development receipts')
    reader = joblib.load(paths.reader)
    train, dev = [rank.read_split(paths.data/s) for s in ('train', 'dev')]
    left, right = ({rank.noisy.fingerprint(d) for d in x[0]} for x in (train, dev))
    if left & right or left | right != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('Pinned training and development sources changed or overlap')
    training = list(shared.previous.frame_rows(train[0], reader, calibration))
    if len(training) != tree['training_frames'] or len(training) != read['training_frames'] or len(training) != lock['frames'][0]:
        raise ValueError('Changed the original training frame roster')
    fit_state = (np.asarray(base['fit']['weights']), [tuple(k) for k in tree['named_pairs']],
                 {k: np.asarray(v['weights']) for k, v in tree['fit']['uncertain'].items()})
    channel_weights = np.asarray(read['fit']['weights'])
    weights, fit_stats, labels, mismatch = fit(training, fit_state[0], channel_weights)
    if labels != read['training_labels']:
        raise ValueError('Changed the matched channel supervision count')
    before = {tuple(r['key']): r for r in tree['records']}
    rows = [evaluate(d, p, before.pop((p.cluster, p.service, p.turn)), fit_state, channel_weights, weights)
            for d, p in shared.previous.frame_rows(dev[0], reader, calibration)]
    if before or len(rows) != lock['frames'][1]:
        raise ValueError('Changed the original development frame roster')
    print('Development frames', len(rows), 'train disagreements', sum(mismatch.values()), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': inputs, 'models': MODELS,
                 'selectors': SELECTORS, 'training_frames': len(training), 'training_labels': labels,
                 'training_disagreement': mismatch, 'fit': fit_stats, 'reader_training_services': tree['reader_training_services'],
                 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + arg.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
