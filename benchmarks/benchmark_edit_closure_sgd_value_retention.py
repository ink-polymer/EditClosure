"""Closed SGD transitions with retention conditioned on the previous value."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_refit_selection as previous
from .edit_closure_dialogue import TOKEN, fit_reader, mentions, plans, read_split


slot, noisy = previous.slot, previous.slot.noisy
RATE = previous.RATE
MODES = ('frozen', 'context', 'by_value')
WIDTH = 7


def features(turn, domain):
    user, system = (tuple(TOKEN.findall(s.casefold())) for s in (turn.user, turn.system))
    shape = len(domain)
    u, s = (np.asarray([bool(mentions(tokens, value)) for value in domain], dtype=int) for tokens in (user, system))
    return np.column_stack((np.ones(shape), np.arange(shape) == 0, np.arange(shape) == 1,
                            u, s, u.sum() > u, s.sum() > s))


def decoder(dialogue, edits, calibration):
    t = {k: v['parameters'] for k, v in calibration['calibration']['type'].items() if 'parameters' in v}
    s = {tuple(k.split('/')): v['parameters'] for k, v in calibration['calibration']['slot'].items() if 'parameters' in v}
    return slot.calibrated_edits(dialogue, edits, calibration['global'], t, s)


def batches(trajectories, calibration):
    grouped = defaultdict(list)
    for d, raw in trajectories:
        edits = decoder(d, raw, calibration)
        present = np.cumsum([[k in turn.earlier_call for k in d.slots] for turn in d.turns], axis=0) > 0
        total = present.sum(axis=1)
        for j, (name, domain) in enumerate(zip(d.slots, d.domains, strict=True)):
            odds, writes = slot.local.action_logits(np.asarray([np.r_[k, w] for k, w in (row[j] for row in edits)]))
            probability = np.exp(writes - writes.max(axis=1, keepdims=True))
            probability /= probability.sum(axis=1, keepdims=True)
            report = [domain.index(r.earlier_call[name]) - 2 if name in r.earlier_call else -1 for r in d.turns]
            if any(name in r.earlier_call and q < 0 for r, q in zip(d.turns, report, strict=True)):
                raise ValueError('A logged value is outside the read vocabulary')
            grouped[len(edits), len(domain)].append((odds, probability, [features(r, domain) for r in d.turns],
                                                   [r.reference[j] for r in d.turns], report, total))
    return [tuple(np.swapaxes(arr, 0, 1) for arr in map(np.asarray, zip(*rows, strict=True)))
            for _, rows in sorted(grouped.items())]


def transition(logit, direction, x, parameters, context):
    if context:
        x = np.broadcast_to(x.mean(axis=-2, keepdims=True), x.shape)
    retain = expit(logit[..., None] + x @ parameters)
    derivative = (retain * (1. - retain))[..., None] * x
    basis = np.eye(x.shape[-2]) - direction[..., :, None]
    kernel = direction[..., :, None] + basis * retain[..., None, :]
    return kernel, basis[..., None] * derivative[..., None, :, :]


def advance(kernel, derivative, value, gradient):
    updated = kernel @ value
    sensitivity = (np.einsum('byxk,bxr->byrk', derivative, value, optimize=True)
                   + np.einsum('byx,bxrk->byrk', kernel, gradient, optimize=True))
    return updated, sensitivity


def query_loss(parameters, training, floor, context):
    objective = 0.
    gradient = np.zeros(WIDTH)
    observations = 0
    for odds, writes, covariates, truth, reports, counts in training:
        n, size = writes.shape[1:]
        vocab = size - 2
        p = np.zeros((n, size, 1))
        p[:, 0, 0] = 1.
        dp = np.zeros((*p.shape, WIDTH))
        history = np.zeros((n, size, vocab))
        d_history = np.zeros((*history.shape, WIDTH))
        remembered = np.full(n, -1)
        anchor, d_anchor = np.zeros((n, vocab)), np.zeros((n, vocab, WIDTH))
        channel = RATE / vocab + (1. - RATE) * np.eye(vocab)
        for a, w, x, y, response, total in zip(odds, writes, covariates, truth, reports, counts, strict=True):
            fresh = np.flatnonzero(response >= 0)
            if len(fresh):
                unconditioned = p[fresh, :, 0].copy(), dp[fresh, :, 0].copy()
                present, d_present = slot.terminal.normalize_visible(*unconditioned, 0.)
                p[fresh, :2], dp[fresh, :2] = 0., 0.
                p[fresh, 2:, 0], dp[fresh, 2:, 0] = present, d_present
                anchor[fresh], d_anchor[fresh] = slot.terminal.normalize_visible(*unconditioned, floor)
                history[fresh], d_history[fresh] = 0., 0.
                q = np.arange(vocab)
                history[fresh[:, None], 2 + q, q] = anchor[fresh]
                d_history[fresh[:, None], 2 + q, q] = d_anchor[fresh]
                remembered[fresh] = response[fresh]
            kernel, derivative = transition(a, w, x, parameters, context)
            p, dp = advance(kernel, derivative, p, dp)
            history, d_history = advance(kernel, derivative, history, d_history)
            eligible = total >= 2
            active = np.flatnonzero(eligible & (remembered >= 0))
            absent = np.flatnonzero(eligible & (remembered < 0))
            unobserved, d_unobserved = p[absent, y[absent], 0], dp[absent, y[absent], 0]
            at_truth, d_at_truth = history[active, y[active]], d_history[active, y[active]]
            share = 1. / total[active]
            marginal = anchor[active] @ channel
            d_marginal = np.einsum('bzk,zy->byk', d_anchor[active], channel, optimize=True)
            prob = (at_truth @ channel) / marginal
            derivative_read = (np.einsum('bzk,zy->byk', d_at_truth, channel, optimize=True)
                               - prob[..., None] * d_marginal) / marginal[..., None]
            parts = ((unobserved, d_unobserved, np.ones(len(absent))),
                     (at_truth.sum(axis=1), d_at_truth.sum(axis=1), 1. - share),
                     (prob, derivative_read, channel[remembered[active]] * share[:, None]))
            for pred, jac, weight in parts:
                value, grad = slot.terminal.scored_loss(pred, jac, weight)
                objective += value
                gradient += grad
            observations += int(eligible.sum())
    if not observations:
        raise ValueError('No eligible SGD training slot labels')
    return objective / observations, gradient / observations


def fit(training, floor, context):
    def objective(v):
        mean, grad = query_loss(v, training, floor, context)
        return mean + .01 * float(v @ v), grad + .02 * v

    initial = np.zeros(WIDTH)
    result = minimize(objective, initial, jac=True, method='L-BFGS-B', bounds=[(-3., 3.)] * WIDTH)
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f'Retention calibration failed: {result.message}')
    return result.x, {'initial_nll': query_loss(initial, training, floor, context)[0],
                      'fitted_nll': query_loss(result.x, training, floor, context)[0], 'params': result.x.tolist()}


def snapshots(d, edits, floor, parameters, context):
    priors = [np.eye(1, len(domain))[0] for domain in d.domains]
    anchors = {}
    for t, (turn, update) in enumerate(zip(d.turns, edits, strict=True)):
        posterior = []
        for i, (name, domain, (keep, writes)) in enumerate(zip(d.slots, d.domains, update, strict=True)):
            odds, logs = slot.local.action_logits(np.asarray([np.r_[keep, writes]]))
            fallback = np.exp(logs[0] - logs[0].max())
            kernel, _ = transition(odds[0], fallback / fallback.sum(), features(turn, domain), parameters, context)
            if name in turn.earlier_call:
                fresh = priors[i]
                priors[i] = noisy.valid_prior(fresh, 0.)
                anchors[i] = t, noisy.valid_prior(fresh, floor), np.eye(len(domain))
            priors[i] = kernel @ priors[i]
            if i in anchors:
                time, prior, transfer = anchors[i]
                anchors[i] = time, prior, kernel @ transfer
                posterior.append(anchors[i][2] @ prior)
            else:
                posterior.append(priors[i])
        if len(anchors) >= 2:
            yield t, tuple(sorted(anchors.items())), posterior


def predict(anchors, posterior, rate):
    ranks, decoders = [], []
    confidence = np.prod([p.max() for p in posterior])
    norms = np.asarray([p @ p for p in posterior])
    for j, (_, prior, kernel) in anchors:
        size = len(prior) - 2
        channel = rate / size + (1. - rate) * np.eye(size)
        joint = (channel * prior[None, 2:]) @ kernel[:, 2:].T
        mass = joint.sum(axis=1)
        selected = joint.argmax(axis=1) if rate else kernel[:, 2:].argmax(axis=0)
        ranks.append((float(joint.max(axis=1).sum() * confidence / posterior[j].max()),
                      -noisy.ec2_remaining(joint, mass, float(norms.prod() / norms[j])), slot.information(joint, mass)))
        decoders.append(selected)
    picks = dict(zip(('analytic', 'ec2', 'mi'), np.round(ranks, 14).argmax(axis=0).tolist(), strict=True))
    return picks, decoders


def evaluate(d, edits, parameters, floor, previous_rows, calibration_rows):
    traces = [snapshots(d, edits, floor, parameters[m], m == 'context') for m in MODES]
    for states in zip(*traces, strict=True):
        t, first, _ = states[0]
        key = (d.cluster, d.service, t)
        saved = calibration_rows.pop(key)
        older = previous_rows.pop(key)
        history = [(i, a[0]) for i, a in first]
        if list(map(list, history)) != saved['history'] or list(map(list, history)) != older['history']:
            raise ValueError('Historical addresses changed')
        for t2, anchor, _ in states:
            if t2 != t or [(i, a[0]) for i, a in anchor] != history:
                raise ValueError('Different eligible frame or address')
        public = [predict(a, p, RATE) for _, a, p in states]
        ref = d.turns[t].reference
        fields = [d.domains[i].index(d.turns[s].earlier_call[d.slots[i]]) - 2 for i, s in history]
        if min(fields) < 0:
            raise ValueError('Reported value outside the read alphabet')
        records = {}
        fixed = older['controls']['refit_pair_hurdle']
        for (mode, (_, _, posterior), (picks, decoders)) in zip(MODES, states, public, strict=True):
            before = np.array([p.argmax() for p in posterior])
            values = []
            for (j, _), outcomes, field in zip(history, decoders, fields, strict=True):
                correct = (outcomes == ref[j]) & np.all(np.delete(before == ref, j))
                values.append(float((1. - RATE) * correct[field] + RATE * correct.mean()))
            if mode == 'frozen':
                np.testing.assert_array_equal(values, saved['modes']['slot_history'][str(RATE)]['values'])
            records[mode] = {'values': values, 'choices': {'fixed': fixed, **picks}}
        yield {'key': key, 'history': history, 'modes': records}


def run(args):
    keys = ('calibration', 'previous', 'reader', 'prior')
    sources = {k: sha(getattr(args, k)) for k in keys}
    calibration, last, original, prior = (json.loads(getattr(args, k).read_bytes()) for k in keys)
    if (calibration['implementation'] != sha(slot.__file__) or calibration['sources']['prior'] != sources['prior']
            or calibration['sources']['calibrated'] != sources['reader'] or last['source'] != sha(previous.__file__)
            or last['inputs']['archive'] != sources['calibration']):
        raise ValueError('Use the pinned development calibration and decoder archives')
    training, development = [read_split(args.data / part) for part in ('train', 'dev')]
    if ([training[2], development[2]] != prior['datasets'][:2]
            or {noisy.fingerprint(d) for d in training[0]} & {noisy.fingerprint(d) for d in development[0]}):
        raise ValueError('Use the original disjoint training and development snapshots')
    hasher, reader, receipt = fit_reader(training[0])
    if receipt != original['training']['reader']:
        raise ValueError('The fixed reader differs from its original fit')
    train = batches(plans(training[0], hasher, reader), calibration)
    floor = calibration['floor']
    fits, fit_receipts = {'frozen': np.zeros(WIDTH)}, {}
    for mode in MODES[1:]:
        fits[mode], fit_receipts[mode] = fit(train, floor, mode == 'context')
        print(mode, fit_receipts[mode], flush=True)
    fixed = {tuple(r['key']): r for r in last['records']['slot_history']}
    old = {tuple(r['key']): r for r in calibration['records']}
    result = [r for d, edits in plans(development[0], hasher, reader) for r in
              evaluate(d, decoder(d, edits, calibration), fits, floor, fixed, old)]
    if fixed or old:
        raise ValueError('A frozen development frame was not reproduced')
    print('Matched', len(result), 'development frames', flush=True)
    atomic_json(args.output, {'implementation': sha(__file__), 'inputs': sources, 'fit': fit_receipts, 'records': result})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data', 'calibration', 'previous', 'reader', 'prior', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error('Use a fresh output path')
    run(a)
