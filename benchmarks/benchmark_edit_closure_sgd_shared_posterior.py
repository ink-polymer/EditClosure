"""Choose one SGD read using one terminal-state posterior for every address."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_crossfit_acquisition as previous


branch, trial, rank = previous.branch, previous.trial, previous.rank
MODES = ('shared', 'shared_margin', 'mixture', 'agreement')
CONTROLS = ('original', 'reweighted', 'ec2', 'mi', 'analytic', 'rerank_veto')
INPUTS = ('grounded', 'numeric', 'backbone', 'crossfit', 'reader', 'reader_freeze', 'calibration')
FLOOR = 1e-12


@dataclass(frozen=True)
class Frame:
    states: np.ndarray
    mass: np.ndarray
    features: np.ndarray
    response_kernel: np.ndarray


def compatible_kernel(prefix, cases, states):
    """Compute P(decoder outputs s | terminal s, chosen address)."""
    kernel = np.zeros((len(cases), len(states)))
    votes = np.zeros_like(kernel)
    indices = {tuple(int(v) for v in row): i for i, row in enumerate(states)}
    for q, ((slot, (_, prior, keep, writes)), outcomes) in enumerate(zip(prefix.anchors, cases, strict=True)):
        joint, mass, _, _ = rank.noisy.joint_readout(prior, keep, writes, rank.RATE)
        marginal = joint.sum(axis=0)
        np.testing.assert_allclose(marginal, prefix.posterior[slot], atol=1e-12, rtol=0.)
        for response, decoded in outcomes:
            proposed = decoded[2]
            key = indices[tuple(int(v) for v in proposed)]
            value = proposed[slot]
            if marginal[value] <= 0.:
                raise ValueError('A terminal response cannot arise under this kernel')
            kernel[q, key] += joint[response, value] / marginal[value]
            votes[q, key] += mass[response]
    if not ((0. <= kernel) & (kernel <= 1. + 1e-12)).all():
        raise ValueError('Response-conditioned correctness must be a probability')
    return kernel, votes


def public_frame(dialogue, prefix, cases):
    baseline = np.asarray([p.argmax() for p in prefix.posterior])
    states = np.unique(np.vstack((baseline, *[answer[2] for outcomes in cases for _, answer in outcomes])), axis=0)
    probabilities = np.column_stack([p[states[:, i]] for i, p in enumerate(prefix.posterior)])
    mass = probabilities.prod(axis=1)
    remainder = 1. - mass.sum()
    if remainder < -1e-12:
        raise ValueError('Distinct terminal states cannot exceed one unit of probability mass')
    kernel, votes = compatible_kernel(prefix, cases, states)
    _, typed, numeric = trial.text_tables(dialogue, prefix.turn)
    grounded = branch.compounds.evidence(dialogue, prefix.turn, numeric)
    evidence = tuple(table if extra is None else extra for table, extra in zip(typed, grounded, strict=True))
    cues = np.stack([table[states[:, j]] for j, table in enumerate(evidence)], axis=1)
    relative = np.log(np.maximum(probabilities, FLOOR))
    selected = np.column_stack((np.zeros(len(states)), relative.sum(axis=1), relative.min(axis=1), relative.mean(axis=1),
                                (states != baseline).mean(axis=1), (states <= 1).mean(axis=1),
                                cues.mean(axis=1), cues.max(axis=1), votes.mean(axis=0), votes.max(axis=0),
                                kernel.mean(axis=0), kernel.max(axis=0)))
    unknown = np.zeros(selected.shape[1])
    unknown[0] = 1.
    return Frame(states, np.r_[mass, max(0., remainder)], np.vstack((selected, unknown)),
                 np.column_stack((kernel, np.zeros(len(cases)))))


def target(frame, terminal):
    matches = np.flatnonzero(np.all(frame.states == terminal, axis=1))
    return int(matches[0]) if matches.size else len(frame.states)


def collect(dialogue, prefix, models, local, pooled, known):
    visible = previous.masked(dialogue, prefix.turn)
    forecast, _, cases = branch.collect(visible, prefix, models, local, pooled, known)
    frame = public_frame(visible, prefix, cases)
    # A single generative law must reproduce the existing hypothetical-response forecast.
    np.testing.assert_allclose(frame.response_kernel @ frame.mass, forecast[:, 1, 0], atol=1e-12, rtol=0.)
    return frame, cases


def build_train(fitting):
    groups = np.asarray([d.service for d, _ in fitting])
    folds, records = [], []
    for fold, (train, held) in enumerate(GroupKFold(n_splits=previous.learned.FOLDS).split(fitting, groups=groups), 1):
        left, right = set(groups[train]), set(groups[held])
        if left & right:
            raise ValueError('Terminal fitting labels overlapped the calibrator service')
        models, local, pooled, receipt = previous.fit_fold([fitting[i] for i in train])
        if set(receipt) != left:
            raise ValueError('The terminal fit did not preserve the assigned services')
        print('Terminal fold', fold, 'training', len(train), 'held', len(held), sorted(right), flush=True)
        for i in held:
            d, p = fitting[i]
            frame, _ = collect(d, p, models, local, pooled, False)
            expected = target(frame, d.turns[p.turn].reference)
            records.append(((p.cluster, p.service, p.turn), frame, expected))
        folds.append({'fit': sorted(left), 'held': sorted(right), 'train_frames': len(train), 'held_frames': len(held)})
    if len(records) != len(fitting) or len({key for key, *_ in records}) != len(fitting):
        raise ValueError('Each original training frame must supply one held-service label')
    return records, folds


def fit_state(records):
    totals = Counter(k[1] for k, *_ in records)
    services = {name: i for i, name in enumerate(sorted(totals))}
    length = np.asarray([len(frame.mass) for _, frame, _ in records])
    starts = np.r_[0, np.cumsum(length[:-1])]
    features = np.concatenate([frame.features for _, frame, _ in records])
    base = np.log(np.maximum(np.concatenate([frame.mass for _, frame, _ in records]), FLOOR))
    labels = starts + np.asarray([index for _, _, index in records])
    weights = np.asarray([1. / totals[k[1]] for k, *_ in records])
    partition = np.asarray([services[k[1]] for k, *_ in records])
    samples = features, base, starts, np.repeat(np.arange(len(starts)), length), labels, weights, partition
    return trial.prior.fit(samples, tuple(range(features.shape[1])))


def choose(utility, anchor):
    original, shared = (u - u[anchor] for u in utility.T)
    scores = (shared, shared, .5 * (original + shared), np.minimum(original, shared))
    cutoffs = (1e-12, branch.MARGIN, branch.MARGIN, branch.MARGIN)
    decisions = []
    for score, margin in zip(scores, cutoffs, strict=True):
        best = int(np.round(score, 14).argmax())
        decisions.append(best if score[best] > margin else anchor)
    return dict(zip(MODES, decisions, strict=True))


def score(dialogue, prefix, models, local, pooled, known, saved, fitted, weights):
    public, cases = collect(dialogue, prefix, models, local, pooled, known)
    mass = softmax(np.log(np.maximum(public.mass, FLOOR)) + public.features @ weights)
    forecast = public.response_kernel @ np.column_stack((public.mass, mass))
    anchor = saved['original']
    chosen = choose(forecast, anchor)
    # The second decision model was calibrated on held-service state labels, not on this true response.
    expected = target(public, dialogue.turns[prefix.turn].reference)
    result, clean, _ = branch.fact_scores(dialogue, prefix, cases)
    np.testing.assert_allclose(result, saved['scores'], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(clean, saved['clean'])
    history = [[i, t] for i, (t, *_) in prefix.anchors]
    if history != saved['history'] or history != fitted['history'] or fitted['original'] != anchor:
        raise ValueError('The shared law changed the original legal address window')
    keep = {k: saved['choices'][1][k] for k in CONTROLS if k != 'rerank_veto'}
    keep['rerank_veto'] = fitted['selected']['rerank_veto']
    return {'key': saved['key'], 'history': history, 'original': anchor, 'controls': keep, 'selected': chosen,
            'states': public.states.tolist(), 'kernel': public.response_kernel.tolist(), 'prior': public.mass.tolist(),
            'posterior': mass.tolist(), 'label': expected, 'forecast': forecast.tolist(),
            'score': result[:, 2].tolist(), 'clean': clean[:, 2].astype(int).tolist()}


def run(paths):
    read = branch.replay.screen.read
    history, numeric, old, fitted, lock, calibration = map(read, (paths.grounded, paths.numeric, paths.backbone,
                                                                  paths.crossfit, paths.reader_freeze, paths.calibration))
    identity = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (history['stage'] != 'development' or history['source'] != sha(branch.__file__)
            or tuple(fitted['methods']) != previous.DEV_MODES or fitted['source'] != sha(previous.__file__)
            or any(fitted['inputs'][k] != identity[k] for k in fitted['inputs']) or lock['model'] != identity['reader']):
        raise ValueError('Expected the matched, pinned acquisition and decoder receipts')
    reader = joblib.load(paths.reader)
    train, dev = [branch.replay.screen.read_split(paths.data/s) for s in ('train', 'dev')]
    left, right = ({rank.noisy.fingerprint(d) for d in part[0]} for part in (train, dev))
    if left & right or left | right != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('Training and development sources overlap or changed')
    training = list(previous.frame_rows(train[0], reader, calibration))
    records, folds = build_train(training)
    if len(records) != lock['frames'][0] or any({k: f[k] for k in g} != g for f, g in zip(fitted['folds'], folds, strict=True)):
        raise ValueError('Changed the held-service or supervision roster')
    weights, model_fit = fit_state(records)
    in_support = sum(label < len(frame.states) for _, frame, label in records)
    print('State calibrator', len(records), 'supervised frames, support', in_support, 'fit', model_fit['objective'], flush=True)
    models, local, pooled = branch.replay.train(paths, reader, calibration, lock, numeric, old)
    receipts = {tuple(r['key']): r for r in history['records']}
    baselines = {tuple(r['key']): r for r in fitted['records']}
    seen = set(history['reader_training_services'])
    rows = []
    for d, p in previous.frame_rows(dev[0], reader, calibration):
        key = p.cluster, p.service, p.turn
        rows.append(score(d, p, models, local, pooled, d.service in seen, receipts.pop(key), baselines.pop(key), weights))
    if receipts or baselines or len(rows) != lock['frames'][1]:
        raise ValueError('Development roster changed')
    for label, subset in (('all', rows), ('unseen', [r for r in rows if r['key'][1] not in seen])):
        print(label, {m: 100. * float(np.mean([r['score'][r['selected'][m]] for r in subset])) for m in MODES}, flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': identity, 'methods': MODES,
                 'controls': CONTROLS, 'folds': folds, 'training_frames': len(records), 'training_support': in_support,
                 'fit': model_fit, 'reader_training_services': sorted(seen), 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + key.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
