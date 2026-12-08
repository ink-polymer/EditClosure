"""Learn a terminal state ranker over closed SGD one-read response menus."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_refit_selection as previous
from . import benchmark_edit_closure_sgd_value_retention as retention
from .edit_closure_dialogue import TOKEN, mentions, plans, read_split


slot, noisy = previous.slot, previous.slot.noisy
RATE = previous.RATE
MODES = ('frozen', 'additive', 'joint', 'joint_without_mentions')
SHARED = ('fixed', 'analytic', 'ec2', 'mi')
TERMINAL = {'joint_terminal': 'joint', 'without_mentions_terminal': 'joint_without_mentions'}
POLICIES = (*SHARED, *TERMINAL)
ADDITIVE_WIDTH = 13
WIDTH = 18
RIDGE = .01
MENTION_COLUMNS = frozenset((*range(6), 10, 17))
FIT_COLUMNS = (tuple(range(ADDITIVE_WIDTH)), tuple(range(WIDTH)), tuple(i for i in range(WIDTH) if i not in MENTION_COLUMNS))


@dataclass(frozen=True)
class Event:
    field: int
    paid_slot: int
    observed: int
    mass: float
    reliability: float
    beliefs: list
    states: np.ndarray
    text: list


def menu(posteriors):
    """Enumerate the MAP state and up to two edits, using only positive closed support."""
    initial = tuple(int(p.argmax()) for p in posteriors)
    alternatives = [tuple(int(i) for i in np.argsort(-p, kind='stable') if i != initial[j] and p[i] > 0.)[:2]
                    for j, p in enumerate(posteriors)]
    states = [initial]
    for width in (1, 2):
        for indices in combinations(range(len(initial)), width):
            for values in product(*(alternatives[i] for i in indices)):
                state = list(initial)
                for i, value in zip(indices, values, strict=True):
                    state[i] = value
                states.append(state)
    return np.asarray(states, dtype=np.int16)


def text_features(dialogue, turn):
    """Use only public mentions at or before the decision."""
    recent = [(tuple(TOKEN.findall(r.user.casefold())), tuple(TOKEN.findall(r.system.casefold())))
              for r in dialogue.turns[:turn + 1]]
    features = []
    for domain in dialogue.domains:
        seen = np.asarray([[tuple(bool(mentions(text, value)) for text in texts) for value in domain] for texts in recent])
        recency = 1. / np.arange(len(recent), 0, -1)
        age = (seen * recency[:, None, None]).max(axis=0)
        distinct = seen[-1].sum(axis=0)
        features.append(np.column_stack((seen[-1], age, seen[-1] & (distinct == 1),
                                         np.arange(len(domain)) <= 1, np.arange(len(domain)) == 1)))
    return features


def events(dialogue, prefix):
    """Create response menus without using any factual labels or logged field values."""
    text = text_features(dialogue, prefix.turn)
    for field, (paid, (_, prior, keep, writes)) in enumerate(prefix.anchors):
        distribution, mass, _, _ = noisy.joint_readout(prior, keep, writes, RATE)
        for observed in range(2, len(prior)):
            posteriors = list(prefix.posterior)
            posteriors[paid] = distribution[observed] / mass[observed]
            states = menu(posteriors)
            yield Event(field, paid, observed, mass[observed], (1. - RATE) * prior[observed] / mass[observed],
                        posteriors, states, text)


def state_features(dialogue, event, relations):
    states, paid = event.states, event.paid_slot
    logp = np.column_stack([np.log(p[states[:, i]]) for i, p in enumerate(event.beliefs)])
    chosen = [values[states[:, i]] for i, values in enumerate(event.text)]
    desc = np.sum(chosen, axis=0)
    anchors = (states[:, paid] == event.observed).astype(float)
    x = np.column_stack((desc, logp.sum(axis=1), logp[:, paid], chosen[paid][:, 2], anchors, anchors * event.reliability))
    if x.shape[1] != ADDITIVE_WIDTH:
        raise ValueError('State feature layout mismatch')
    # Differences around the frozen answer let both rankers preserve the same default.
    edit = states != states[0]
    pair = np.zeros(len(states))
    for a, b in combinations(range(len(dialogue.slots)), 2):
        factor = relations.get((dialogue.service, a, b))
        if factor is not None:
            pair += factor[states[:, a], states[:, b]]
    coupling = np.column_stack((pair, logp.min(axis=1), (states <= 1).all(axis=1), edit.sum(axis=1) == 2,
                                event.reliability * (desc[:, 2] - chosen[paid][:, 2]) * anchors))
    features = np.column_stack((x, coupling))
    return logp.sum(axis=1), features - features[0]


def train_relations(frames):
    pairs = {}
    for dialogue, prefix in frames:
        target = dialogue.turns[prefix.turn].reference
        for a, b in combinations(range(len(target)), 2):
            key = dialogue.service, a, b
            if key not in pairs:
                pairs[key] = np.zeros((len(dialogue.domains[a]), len(dialogue.domains[b])))
            pairs[key][target[a], target[b]] += 1.
    results = {}
    for key, counts in pairs.items():
        total = counts.sum()
        joint = (counts + 1.) / (total + counts.size)
        results[key] = np.clip(np.log(joint / np.outer(joint.sum(axis=1), joint.sum(axis=0))), -2., 2.) * total / (total + 64.)
    return results


def factual(dialogue, prefix):
    return (dialogue.turns[prefix.turn].reference,
            tuple(dialogue.domains[i].index(dialogue.turns[t].earlier_call[dialogue.slots[i]])
                  for i, (t, *_) in prefix.anchors))


def training_rows(frames, relations):
    features, priors, correct, weights = [], [], [], []
    offered = 0
    for dialogue, prefix in frames:
        truth, fields = factual(dialogue, prefix)
        for event in events(dialogue, prefix):
            q, observed, states = event.field, event.observed, event.states
            offered += 1
            matches, = np.nonzero(np.all(states == truth, axis=1))
            if not len(matches) or len(states) == 1:
                continue
            prob = RATE / (len(prefix.anchors[q][1][1]) - 2) + (1. - RATE) * (observed == fields[q])
            logp, x = state_features(dialogue, event, relations)
            features.append(x)
            priors.append(logp)
            correct.append(int(matches[0]))
            weights.append(prob / len(fields))
    sizes = np.asarray([len(p) for p in priors])
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    return (np.concatenate(features), np.concatenate(priors), starts, np.repeat(np.arange(len(sizes)), sizes),
            starts + correct, np.asarray(weights)), offered


def fit(training, columns):
    features, base, start, segment, truth, weights = training
    x = np.ascontiguousarray(features[:, columns])
    weights = weights / weights.sum()

    def objective(theta):
        scores = base + x @ theta
        peak = np.maximum.reduceat(scores, start)
        exp = np.exp(scores - peak[segment])
        denom = np.add.reduceat(exp, start)
        loss = weights @ (peak + np.log(denom) - scores[truth])
        gradient = exp * (weights / denom)[segment]
        gradient[truth] -= weights
        return loss + .5 * RIDGE * (theta @ theta), x.T @ gradient + RIDGE * theta

    initial = np.zeros(len(columns))
    solution = minimize(objective, initial, method='L-BFGS-B', jac=True, options={'maxiter': 150})
    if not solution.success or not np.isfinite(solution.fun):
        raise ValueError(f'State ranker fit failed: {solution.message}')
    theta = np.zeros(WIDTH)
    theta[list(columns)] = solution.x
    return theta, {'nll_at_zero': float(objective(initial)[0]), 'objective': float(solution.fun),
                   'coefficients': theta.tolist(), 'columns': columns}


def predict(dialogue, prefix, models, relations):
    forecasts = {policy: np.zeros(len(prefix.anchors)) for policy in TERMINAL}
    answers = []
    for event in events(dialogue, prefix):
        logp, x = state_features(dialogue, event, relations)
        logits = [logp + x @ w for w in models]
        chosen = [0, *(int(np.argmax(s)) for s in logits)]
        for policy, name in TERMINAL.items():
            index = MODES.index(name)
            posterior = logits[index - 1]
            conditional = np.exp(logsumexp(logp) + posterior[chosen[index]] - logsumexp(posterior))
            forecasts[policy][event.field] += event.mass * conditional
        answers.append((event.field, event.paid_slot, event.observed, event.states[chosen], event.states))
    return answers, forecasts


def score(dialogue, prefix, original, models, relations):
    addresses = tuple((i, t) for i, (t, *_) in prefix.anchors)
    picks = original['controls']
    selected = {'fixed': picks['refit_pair_hurdle'], **{m: picks[m] for m in SHARED[1:]}}
    if [list(h) for h in addresses] != original['history'] or any(t > prefix.turn for _, t in addresses):
        raise ValueError('The candidate changed the original eligible address window')
    answers, forecasts = predict(dialogue, prefix, models, relations)
    selected.update({m: int(np.round(v, 14).argmax()) for m, v in forecasts.items()})
    truths, log = factual(dialogue, prefix)
    n = len(log)
    reward, clean, oracle = np.zeros((n, len(MODES))), np.zeros((n, len(MODES)), dtype=int), np.zeros(n)
    changed, unread = np.zeros((n, len(MODES))), np.zeros((n, len(MODES)))
    predictions = [None] * n
    for q, paid, observed, choices, states in answers:
        result = (choices == truths).all(axis=1)
        edits = choices != choices[0]
        weight = RATE / (len(prefix.anchors[q][1][1]) - 2) + (1. - RATE) * (observed == log[q])
        reward[q] += weight * np.asarray(result)
        oracle[q] += weight * np.any(np.all(states == truths, axis=1))
        changed[q] += weight * edits.any(axis=1)
        unread[q] += weight * edits[:, np.arange(edits.shape[1]) != paid].any(axis=1)
        if observed == log[q]:
            clean[q] = result
            predictions[q] = choices.tolist()
    if any(p is None for p in predictions):
        raise ValueError('A reported reading falls outside its response alphabet')
    np.testing.assert_allclose(reward[:, 0], original['values'], rtol=0., atol=1e-12)
    return {'key': original['key'], 'history': addresses, 'choices': selected, 'returns': reward.tolist(),
            'clean': clean.tolist(), 'clean_predictions': predictions, 'menu_oracle': oracle.tolist(),
            'changed': changed.tolist(), 'unread_changed': unread.tolist(), 'forecast': {m: v.tolist() for m, v in forecasts.items()}}


def load(path):
    return json.loads(path.read_bytes())


def run(paths):
    lock, calibration, original = map(load, (paths.reader_freeze, paths.calibration, paths.development))
    if (lock['model'] != sha(paths.reader) or calibration['implementation'] != sha(slot.__file__)
            or original['inputs']['archive'] != sha(paths.calibration) or original['source'] != sha(previous.__file__)):
        raise ValueError('Expected the same frozen input, calibration and development comparison')
    reader = joblib.load(paths.reader)
    train, dev = [read_split(paths.data / s) for s in ('train', 'dev')]
    a, b = ({noisy.fingerprint(d) for d in part[0]} for part in (train, dev))
    if a & b or a | b != set(reader['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('The SGD training and development snapshots have changed or overlap')
    def frames(part):
        for d, edits in plans(part[0], reader['hasher'], reader['reader']):
            program = retention.decoder(d, edits, calibration)
            for p in slot.snapshots(d, program, calibration['floor'], history=True):
                yield d, p

    fitting = list(frames(train))
    if len(fitting) != lock['frames'][0]:
        raise ValueError('Training used a different supervised frame set')
    relations = train_relations(fitting)
    samples, offered = training_rows(fitting, relations)
    print(len(fitting), 'training frames,', offered, 'possible read events,', len(samples[4]), 'positive menus', flush=True)
    fits = [fit(samples, columns) for columns in FIT_COLUMNS]
    print('Training objectives:', [meta['objective'] for _, meta in fits], flush=True)
    expected = {tuple(r['key']): r for r in original['records']['slot_history']}
    scored = [score(d, p, expected.pop((p.cluster, p.service, p.turn)), [m for m, _ in fits], relations) for d, p in frames(dev)]
    if expected or len(scored) != lock['frames'][1]:
        raise ValueError('The development roster changed')
    print('Score replay matched', len(scored), 'development frames', flush=True)
    for policy in POLICIES:
        values = np.array([r['returns'][r['choices'][policy]] for r in scored])
        print(policy, 'percent', (100. * values.mean(axis=0)).tolist(), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'rate': RATE, 'modes': MODES,
                               'inputs': {k: sha(getattr(paths, k)) for k in ('reader', 'reader_freeze', 'calibration', 'development')},
                               'training': {'frames': len(fitting), 'relations': len(relations), 'offered': offered,
                                            'positive_menus': len(samples[4]), 'fit': [meta for _, meta in fits]},
                               'records': scored})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'reader', 'reader_freeze', 'calibration', 'development', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
