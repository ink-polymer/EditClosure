"""Calibrate closed SGD state rankings across service groups and schema revisions."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_state_ranking as rank


TEMPERATURE = .03
MODES = ('pooled', 'schema', 'balanced', 'balanced_schema', 'robust', 'robust_schema')
AGREEMENT = ('schema', 'balanced_schema', 'robust_schema')


def pair_schema(dialogue, left, right):
    """Index two exact public slot names and domains independent of schema order."""
    slots = [(dialogue.slots[i], tuple(sorted(dialogue.domains[i]))) for i in (left, right)]
    reverse = slots[0] > slots[1]
    if reverse:
        slots.reverse()
    return (dialogue.service.rsplit('_', 1)[0], *slots), reverse


def schema_counts(frames):
    counts = {}
    for d, p in frames:
        truth = d.turns[p.turn].reference
        for a, b in combinations(range(len(d.slots)), 2):
            key, reverse = pair_schema(d, a, b)
            names = [d.domains[i][truth[i]] for i in (a, b)]
            if reverse:
                names.reverse()
            domain_a, domain_b = key[1][1], key[2][1]
            if key not in counts:
                counts[key] = np.zeros((len(domain_a), len(domain_b)))
            counts[key][domain_a.index(names[0]), domain_b.index(names[1])] += 1.
    return counts


def schema_backoff(dialogue, local, pooled):
    factors = dict(local)
    additions = []
    for a, b in combinations(range(len(dialogue.slots)), 2):
        key = dialogue.service, a, b
        if key in local:
            continue
        signature, reverse = pair_schema(dialogue, a, b)
        if signature not in pooled:
            continue
        counts = pooled[signature]
        da, db = (entry[1] for entry in signature[1:])
        arrays = (db, da) if reverse else (da, db)
        indices = tuple([domain.index(v) for v in dialogue.domains[i]] for i, domain in zip((a, b), arrays, strict=True))
        joint = (counts + 1.) / (counts.sum() + counts.size)
        lift = np.clip(np.log(joint / np.outer(joint.sum(axis=1), joint.sum(axis=0))), -2., 2.)
        matrix = lift.T if reverse else lift
        factors[key] = matrix[np.ix_(*indices)] * counts.sum() / (counts.sum() + 64.)
        additions.append((a, b))
    return factors, additions


def by_service(frames, relations):
    partitions = defaultdict(list)
    for d, p in frames:
        partitions[d.service].append((d, p))
    # Order events by service. Within each service, the previous noise weights are unchanged.
    feat, base, start, segment, truth, weights, groups = [], [], [], [], [], [], []
    x_offset, y_offset = 0, 0
    receipts = {}
    for i, (name, part) in enumerate(sorted(partitions.items())):
        (x, p, at, seg, y, w), offered = rank.training_rows(part, relations)
        feat.append(x[:, rank.FIT_COLUMNS[-1]])
        base.append(p)
        start.append(at + x_offset)
        segment.append(seg + y_offset)
        truth.append(y + x_offset)
        weights.append(w / w.sum())
        groups.append(np.full(len(at), i))
        x_offset += len(x)
        y_offset += len(at)
        receipts[name] = {'frames': len(part), 'menus': len(at), 'possible': offered}
    return tuple(np.concatenate(v) for v in (feat, base, start, segment, truth, weights, groups)), receipts


def conditional(theta, x, base, start, segment, truth):
    logits = base + x @ theta
    peak = np.maximum.reduceat(logits, start)
    exp = np.exp(logits - peak[segment])
    mass = np.add.reduceat(exp, start)
    return peak + np.log(mass) - logits[truth], exp / mass[segment]


def fit(examples, temperature=None):
    x, base, start, segment, truth, weights, groups = examples
    initial = np.zeros(x.shape[1])
    zero = conditional(initial, x, base, start, segment, truth)[0]
    group_base = np.bincount(groups, zero * weights)

    def objective(theta):
        losses, conditional_p = conditional(theta, x, base, start, segment, truth)
        excess = np.bincount(groups, (losses - zero) * weights)
        if temperature is None:
            influence = np.full(len(excess), 1. / len(excess))
            loss = excess.mean()
        else:
            influence = softmax(excess / temperature)
            loss = temperature * (logsumexp(excess / temperature) - np.log(len(excess)))
        w = weights * influence[groups]
        delta = conditional_p * w[segment]
        delta[truth] -= w
        return loss + .5 * rank.RIDGE * (theta @ theta), x.T @ delta + rank.RIDGE * theta

    opt = minimize(objective, initial, jac=True, method='L-BFGS-B', options={'maxiter': 150})
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError(f'Service calibration failed: {opt.message}')
    state_weight = np.zeros(rank.WIDTH)
    state_weight[list(rank.FIT_COLUMNS[-1])] = opt.x
    losses = conditional(opt.x, x, base, start, segment, truth)[0]
    excess = np.bincount(groups, losses * weights) - group_base
    return state_weight, {'objective': float(opt.fun), 'group_excess_nll': excess.tolist(),
                          'group_mean_nll': (group_base+excess).tolist(), 'weights': state_weight.tolist()}


def agree(forecasts, anchor):
    joint = np.asarray([forecasts[n] for n in AGREEMENT])
    lower = (joint - joint[:, [anchor]]).min(axis=0)
    best = int(np.round(lower, 14).argmax())
    return best if lower[best] > 1e-12 else anchor


def predict(dialogue, prefix, coefficients, local, shared, anchor):
    forecasts = {m: np.zeros(len(prefix.anchors)) for m in MODES}
    outputs = []
    for event in rank.events(dialogue, prefix):
        logp, features = rank.state_features(dialogue, event, local)
        transferred = rank.state_features(dialogue, event, shared)[1] if shared is not local else features
        plans = []
        for mode in MODES:
            x = transferred if 'schema' in mode else features
            scores = logp + x @ coefficients[mode]
            j = int(scores.argmax())
            forecasts[mode][event.field] += event.mass * np.exp(logsumexp(logp) + scores[j] - logsumexp(scores))
            plans.append(event.states[j])
        outputs.append((event.field, event.observed, np.asarray(plans)))
    chosen = {m: int(np.round(v, 14).argmax()) for m, v in forecasts.items()}
    chosen['agreement'] = agree(forecasts, anchor)
    return outputs, forecasts, chosen


def evaluate(d, p, earlier, old, coefficients, local, pooled):
    addresses = [[i, t] for i, (t, *_) in p.anchors]
    if addresses != earlier['history'] or addresses != old['history'] or any(t > p.turn for _, t in addresses):
        raise ValueError('Changed the one-read roster')
    fixed = earlier['choices']['fixed']
    shared, new = schema_backoff(d, local, pooled)
    outcomes, forecasts, chosen = predict(d, p, coefficients, local, shared if new else local, fixed)
    truth, fields = rank.factual(d, p)
    point = np.zeros((len(fields), len(MODES)))
    clean = np.full_like(point, -1, dtype=int)
    for q, y, plans in outcomes:
        hits = (plans == truth).all(axis=1)
        factual = y == fields[q]
        noisy_weight = rank.RATE / (len(p.anchors[q][1][1]) - 2)
        point[q] += (noisy_weight + (1. - rank.RATE) * factual) * hits
        if factual:
            clean[q] = hits
    if (clean == -1).any():
        raise ValueError('A factual read did not have a modeled response')
    np.testing.assert_allclose(point[:, 0], np.asarray(earlier['returns'])[:, -1], atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(clean[:, 0], np.asarray(earlier['clean'])[:, -1])
    np.testing.assert_allclose(forecasts['pooled'], earlier['forecast']['without_mentions_terminal'], atol=1e-12, rtol=0.)
    if chosen['pooled'] != earlier['choices']['without_mentions_terminal']:
        raise ValueError('Rebuilding the pooled ranker changed its selected field')
    return {'key': earlier['key'], 'history': addresses, 'fixed': fixed, 'shared_choices': {m: earlier['choices'][m] for m in rank.SHARED},
            'archive_scores': {m: old['values'][q] for m, q in old['controls'].items()}, 'backoff_pairs': new,
            'selected': chosen, 'forecasts': {m: v.tolist() for m, v in forecasts.items()}, 'scores': point.tolist(), 'clean': clean.tolist()}


def run(paths):
    lock, calibration, original, archived = map(rank.load, (paths.reader_freeze, paths.calibration, paths.development, paths.ranking))
    expected_inputs = {name: sha(getattr(paths, name)) for name in ('reader', 'reader_freeze', 'calibration', 'development')}
    if archived['inputs'] != expected_inputs or archived['source'] != sha(rank.__file__) or lock['model'] != expected_inputs['reader']:
        raise ValueError('Expected the frozen state-ranking inputs')
    if original['source'] != sha(rank.previous.__file__) or calibration['implementation'] != sha(rank.slot.__file__):
        raise ValueError('The archived decoder or acquisition controls changed')
    reader = joblib.load(paths.reader)
    train, dev = [rank.read_split(paths.data / s) for s in ('train', 'dev')]
    left, right = ({rank.noisy.fingerprint(d) for d in part[0]} for part in (train, dev))
    if left & right or left | right != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('The pinned train/dev inputs overlap or have changed')

    def frames(part):
        for d, edits in rank.plans(part[0], reader['hasher'], reader['reader']):
            adjusted = rank.retention.decoder(d, edits, calibration)
            for p in rank.slot.snapshots(d, adjusted, calibration['floor'], history=True):
                yield d, p

    fitting = list(frames(train))
    if len(fitting) != lock['frames'][0]:
        raise ValueError('The original supervision frame set changed')
    local = rank.train_relations(fitting)
    pooled = schema_counts(fitting)
    samples, training = by_service(fitting, local)
    if sum(v['menus'] for v in training.values()) != archived['training']['positive_menus']:
        raise ValueError('The service weighting changed supervised response menus')
    shared = np.asarray(archived['training']['fit'][-1]['coefficients'])
    balanced, balanced_fit = fit(samples)
    guarded, robust_fit = fit(samples, TEMPERATURE)
    weights = dict(zip(MODES, (shared, shared, balanced, balanced, guarded, guarded), strict=True))
    print(len(fitting), 'training frames in', len(training), 'service groups,', len(pooled), 'public schema pairs', flush=True)
    print('Training objectives', balanced_fit['objective'], robust_fit['objective'], flush=True)
    before = {tuple(r['key']): r for r in archived['records']}
    prior = {tuple(r['key']): r for r in original['records']['slot_history']}
    rows = []
    for d, p in frames(dev):
        key = p.cluster, p.service, p.turn
        rows.append(evaluate(d, p, before.pop(key), prior.pop(key), weights, local, pooled))
    if before or prior or len(rows) != lock['frames'][1]:
        raise ValueError('The pinned development roster changed')
    for i, name in enumerate(MODES):
        values = (np.mean([r['scores'][r['fixed']][i] for r in rows]), np.mean([r['scores'][r['selected'][name]][i] for r in rows]))
        print(name, 'fixed and reselected %', [100. * float(v) for v in values], flush=True)
    print('agreement %', 100. * np.mean([r['scores'][r['selected']['agreement']][-1] for r in rows]), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'ranking': sha(paths.ranking), 'inputs': expected_inputs,
                               'rate': rank.RATE, 'temperature': TEMPERATURE, 'training': training, 'modes': MODES,
                               'reader_training_services': sorted({d.service for d in train[0]}),
                               'fit': {'balanced': balanced_fit, 'robust': robust_fit}, 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'reader', 'reader_freeze', 'calibration', 'development', 'ranking', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
