"""Calibrate the historical-value conditional inside the shared-state one-read law."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_shared_posterior as shared
from .results.edit_closure_sgd_service_robust_20261125.verify import intervals


branch, rank, previous = shared.branch, shared.rank, shared.previous
INPUTS = ('development', 'shared', 'numeric', 'backbone', 'reader', 'reader_freeze', 'calibration')
METHODS = ('read_only', 'joint', 'joint_margin', 'joint_agreement')
CONTROLS = ('original', 'ec2', 'mi', 'reweighted', 'shared')


def witnesses(dialogue, stamp):
    _, typed, numeric = branch.trial.text_tables(dialogue, stamp)
    expanded = branch.compounds.evidence(dialogue, stamp, numeric)
    return tuple(t if scope is None else scope for t, scope in zip(typed, expanded, strict=True))


def frame_witnesses(dialogue, prefix):
    row = {t: witnesses(dialogue, t) for t in {prefix.turn, *(t for _, (t, *_) in prefix.anchors)}}
    return tuple((row[stamp][slot], row[prefix.turn][slot]) for slot, (stamp, *_) in prefix.anchors)


def log_value_features(anchor, terminal, turn, evidence):
    stamp, prior, keep, writes = anchor
    if stamp > turn:
        raise ValueError('An acquisition feature accessed a future call')
    candidates = np.arange(2, len(prior))
    joint, _, _, _ = rank.noisy.joint_readout(prior, keep, writes, 0.)
    column = joint[2:, terminal]
    total = column.sum()
    base = column / total if total > 0. else prior[2:] / prior[2:].sum()
    marginal = np.log(np.maximum(prior[2:], shared.FLOOR))
    logp = np.log(np.maximum(base, shared.FLOOR))
    equality = candidates == terminal
    age = (turn - stamp) / (1. + turn - stamp)
    design = np.column_stack((logp, marginal, equality, equality * age, logp * age, equality * (1. - keep),
                              evidence[0][2:], evidence[1][2:]))
    return base, logp, design


def response_law(anchor, terminal, turn, evidence, weights):
    _, logp, x = log_value_features(anchor, terminal, turn, evidence)
    observed = softmax(logp + x @ weights)
    # This is the fixed physical corruption channel, applied to the calibrated clean-log law.
    return (1. - rank.RATE) * observed + rank.RATE / len(observed)


def train_channel(training):
    groups = Counter(d.service for d, _ in training)
    labels, x, logits, lengths, weights, parts = [], [], [], [], [], []
    identifiers = {name: i for i, name in enumerate(sorted(groups))}
    for dialogue, prefix in training:
        visible = previous.masked(dialogue, prefix.turn)
        public = frame_witnesses(visible, prefix)
        terminal, receipts = rank.factual(dialogue, prefix)
        for q, (slot, anchor) in enumerate(prefix.anchors):
            _, baseline, design = log_value_features(anchor, terminal[slot], prefix.turn, public[q])
            label = receipts[q] - 2
            if not 0 <= label < len(design):
                raise ValueError('A supervised log value lies outside the categorical alphabet')
            logits.append(baseline)
            x.append(design)
            labels.append(label)
            lengths.append(len(design))
            weights.append(1. / (groups[dialogue.service] * len(prefix.anchors)))
            parts.append(identifiers[dialogue.service])
    start = np.r_[0, np.cumsum(lengths[:-1])]
    samples = (np.concatenate(x), np.concatenate(logits), start, np.repeat(np.arange(len(start)), lengths),
               start + np.asarray(labels), np.asarray(weights), np.asarray(parts))
    coefficients, receipt = branch.trial.prior.fit(samples, tuple(range(samples[0].shape[1])))
    return coefficients, receipt, len(labels)


def choose(utilities, anchor):
    _, state, read, joint = (v - v[anchor] for v in utilities.T)
    estimates = (read, joint, joint, np.minimum(state, joint))
    decisions = []
    for gain, margin in zip(estimates, (1e-12, 1e-12, branch.MARGIN, branch.MARGIN), strict=True):
        best = int(np.round(gain, 14).argmax())
        decisions.append(best if gain[best] > margin else anchor)
    return dict(zip(METHODS, decisions, strict=True))


def score(dialogue, prefix, models, local, pooled, seen, saved, old_score, weights):
    visible = previous.masked(dialogue, prefix.turn)
    public = frame_witnesses(visible, prefix)
    frame, cases = shared.collect(dialogue, prefix, models, local, pooled, seen)
    np.testing.assert_array_equal(frame.states, saved['states'])
    np.testing.assert_allclose(frame.response_kernel, saved['kernel'], atol=1e-12, rtol=0.)
    weights_state = np.column_stack((saved['prior'], saved['posterior']))
    read = np.zeros_like(frame.response_kernel)
    keys = {tuple(int(v) for v in x): i for i, x in enumerate(frame.states)}
    for q, ((slot, anchor), options) in enumerate(zip(prefix.anchors, cases, strict=True)):
        candidate_values = {s[2, slot] for _, s in options}
        observed = {x: response_law(anchor, x, prefix.turn, public[q], weights) for x in candidate_values}
        for y, output in options:
            state = output[2]
            read[q, keys[tuple(int(v) for v in state)]] += observed[state[slot]][y - 2]
    if (read < 0.).any() or (read > 1. + 1e-12).any():
        raise ValueError('Invalid probability for a calibrated response policy')
    utility = np.column_stack((frame.response_kernel @ weights_state, read @ weights_state))
    np.testing.assert_allclose(utility[:, :2], saved['forecast'], atol=1e-12, rtol=0.)
    choices = choose(utility, saved['original'])
    expected, clean, _ = branch.fact_scores(dialogue, prefix, cases)
    np.testing.assert_allclose(expected[:, 2], saved['score'], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(clean[:, 2], saved['clean'])
    terminal, receipts = rank.factual(dialogue, prefix)
    likelihood = []
    for q, (slot, anchor) in enumerate(prefix.anchors):
        state, y = terminal[slot], receipts[q] - 2
        baseline, logp, x = log_value_features(anchor, state, prefix.turn, public[q])
        likelihood.append([float(baseline[y]), float(softmax(logp + x @ weights)[y])])
    control = {name: old_score['choices'][1][name] for name in CONTROLS if name != 'shared'}
    control['shared'] = saved['selected']['shared']
    return {'key': saved['key'], 'history': saved['history'], 'original': saved['original'], 'controls': control,
            'selected': choices, 'score': saved['score'], 'forecast': utility.tolist(), 'true_log_likelihood': likelihood}


def run(paths):
    read = branch.replay.screen.read
    before, prior, numeric, backbone, reader_lock, calibration = map(read, (paths.development, paths.shared, paths.numeric,
                                                                          paths.backbone, paths.reader_freeze, paths.calibration))
    inputs = {name: sha(getattr(paths, name)) for name in INPUTS}
    if (prior['source'] != sha(shared.__file__) or prior['stage'] != 'development' or prior['inputs']['grounded'] != inputs['development']
            or any(prior['inputs'][k] != inputs[k] for k in ('numeric', 'backbone', 'reader', 'reader_freeze', 'calibration'))
            or reader_lock['model'] != inputs['reader']):
        raise ValueError('The shared-state or frozen reader inputs changed')
    reader = joblib.load(paths.reader)
    train, dev = [branch.replay.screen.read_split(paths.data/split) for split in ('train', 'dev')]
    left, right = ({rank.noisy.fingerprint(d) for d in p[0]} for p in (train, dev))
    if left & right or left | right != set(reader['fit_text']) or [train[2], dev[2]] != reader_lock['datasets'][:2]:
        raise ValueError('The original train/development partitions changed')
    training = list(previous.frame_rows(train[0], reader, calibration))
    if len(training) != prior['training_frames'] or len(training) != reader_lock['frames'][0]:
        raise ValueError('Changed the one-read supervision roster')
    weights, fit, labels = train_channel(training)
    print('Historical-value conditional', len(training), 'frames', labels, 'categorical reads', 'fit', fit['objective'], flush=True)
    models, local, pooled = branch.replay.train(paths, reader, calibration, reader_lock, numeric, backbone)
    rows = []
    known = set(prior['reader_training_services'])
    history = {tuple(r['key']): r for r in prior['records']}
    archive = {tuple(r['key']): r for r in before['records']}
    for d, p in previous.frame_rows(dev[0], reader, calibration):
        key = p.cluster, p.service, p.turn
        rows.append(score(d, p, models, local, pooled, d.service in known, history.pop(key), archive.pop(key), weights))
    if history or archive or len(rows) != reader_lock['frames'][1]:
        raise ValueError('Changed the original development frame roster')
    cohorts = {'all': rows, 'seen': [r for r in rows if r['key'][1] in known], 'unseen': [r for r in rows if r['key'][1] not in known]}
    comparisons = [(m, c) for m in METHODS for c in CONTROLS]
    family, results = len(cohorts) * len(comparisons), {}
    for name, examples in cohorts.items():
        values = {m: np.asarray([r['score'][{**r['selected'], **r['controls']}[m]] for r in examples]) for m in (*METHODS, *CONTROLS)}
        delta = np.column_stack([values[m] - values[c] for m, c in comparisons])
        delta[np.abs(delta) < 1e-12] = 0.
        bounds, count = intervals(examples, delta, family)
        nll = -np.log(np.maximum(np.concatenate([r['true_log_likelihood'] for r in examples]), shared.FLOOR)).mean(axis=0)
        result = {'frames': len(examples), 'dialogues': count, 'percent': {m: 100. * float(v.mean()) for m, v in values.items()},
                  'nll': nll.tolist(), 'delta_lo_hi_pp': {f'{m}/{c}': b.tolist() for (m, c), b in zip(comparisons, bounds, strict=True)},
                  'switches': {m: sum(r['selected'][m] != r['original'] for r in examples) for m in METHODS}}
        results[name] = result
        print(name, result['percent'], 'log NLL', result['nll'], flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': inputs, 'training_frames': len(training),
                 'training_labels': labels, 'fit': fit, 'family': family, 'results': results, 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + key.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
