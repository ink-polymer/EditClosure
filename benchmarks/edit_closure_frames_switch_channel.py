"""Value distributions for confirming a historical Frame with one noisy field."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from sklearn.feature_extraction import DictVectorizer

from . import edit_closure_frames_public_memory as memory


@dataclass
class Field:
    values: tuple  # Last class (None) contains every unlisted report.
    rows: list
    position: dict
    noise: np.ndarray
    tags: dict

    def column(self, value):
        return self.position.get(value, len(self.values) - 1)


def fields(raw, rebuilt, prep, order, local, link, text, vocab):
    ids = prep[1][2]
    source = dict(zip(ids, order, strict=True))
    initial = prep[2][True][0]
    current_text, previous_text = text
    available = defaultdict(set)
    for f, s in raw.menu:
        available[s].add(f)
    result = {}
    for s, frames in available.items():
        mentioned = current_text.get(s, {})
        last = previous_text.get(s, {})
        cues = raw.links[link].cues.get(s, ())
        bound = initial.get(s)
        clue_sets = {'explicit': set(cues), 'mentions': set(raw.mentions.get(s, ())),
                     'visible': set(mentioned), 'previous': set(last), 'recent': set(raw.recent.get(s, ())),
                     'write': set(raw.current.get(s, ()))}
        pool = {(), *(b.get(s, ()) for b in raw.bank.values()), *(b.get(s, ()) for b in rebuilt.bank.values()),
                *(w.value for w in local[0].get(s, ()))}
        pool.update(v for v in (cues, raw.mentions.get(s, ()), raw.recent.get(s, ()), raw.current.get(s, ())) if v)
        pool.update((token,) for xs in clue_sets.values() for token in xs)
        if bound:
            pool.add(bound.value)
        values = (*sorted(pool), None)
        rows = []
        exposure = {k: bool(t) for k, t in clue_sets.items()}
        for v in values:
            hits = {k: bool(v and not t.isdisjoint(v)) for k, t in clue_sets.items()}
            row = {'other': v is None, 'empty': v == (), 'state_choice': bound is not None and v == bound.value,
                   'probability_same_value': sum(source.get(f, 0) for f in frames if rebuilt.bank[f].get(s, ()) == v),
                   'fraction_same_value': sum(rebuilt.bank[f].get(s, ()) == v for f in frames) / len(frames),
                   **hits}
            for speaker in ('wizard', 'user'):
                past = [w for w in local[0].get(s, ()) if w.speaker == speaker and w.value == v]
                row[speaker + '_recency'] = 1 / (raw.key[1] - past[-1].turn) if past else 0.
            rows.append({**row, **{s + '/' + k: a for k, a in row.items()}})
        alphabet = set(vocab.get(s, ((),)))
        uniform = np.array([float(v in alphabet) for v in values])
        uniform[-1] = len(alphabet - pool)
        result[s] = Field(values, rows, {v: k for k, v in enumerate(values)}, uniform / len(alphabet), exposure)
    return result


def history_priors(pub, local, descriptions, head):
    blocks, rows = [], []
    for q in pub.menu:
        values, x = memory.candidate(pub, q, *local)
        blocks.append((q, values))
        rows.extend(x)
    logits = head.vectorizer.transform(rows) @ head.weights
    result, offset = {}, 0
    for q, values in blocks:
        field = descriptions[q[1]]
        dist = np.zeros(len(field.values))
        probs = softmax(logits[offset:offset + len(values)])
        offset += len(values)
        for v, a in zip(values[:-1], probs[:-1], strict=True):
            dist[field.column(v)] += a
        # Share the unknown mass across newly named values and the catch-all.
        missing = dist == 0
        missing[-1] = True
        dist[missing] = probs[-1] / missing.sum()
        result[q] = dist
    assert offset == len(rows)
    return result


def target_distributions(descriptions, head):
    rows = [row for field in descriptions.values() for row in field.rows]
    logits = head.vectorizer.transform(rows) @ head.weights
    offset = 0
    distributions = {}
    for s, field in descriptions.items():
        distributions[s] = softmax(logits[offset:offset + len(field.rows)])
        offset += len(field.rows)
    return distributions


def mixing_features(field, s, historical, target, own):
    # Each class of source hypotheses can trust a terminal-field forecast
    # differently. The purchased value is absent from these mixing weights.
    base = {'intercept': 1., 'field': s, 'peak_target': target.max(),
            'peak_memory': historical.max(), 'overlap': np.minimum(target, historical).sum(),
            'unlisted_terminal': target[-1], **field.tags}
    if own:
        base.update({'source/' + k: v for k, v in list(base.items())})
    return base


@dataclass
class MixingModel:
    vec: object
    w: np.ndarray


def fit_mixing(rows):
    vec = DictVectorizer()
    x = vec.fit_transform([r[0] for r in rows])
    h = np.asarray([r[1] for r in rows])
    t = np.asarray([r[2] for r in rows])
    def loss(w):
        rho = expit(x @ w)
        likelihood = np.maximum(h + rho * (t - h), 1e-14)
        return (-np.log(likelihood).sum() + w @ w,
                x.T @ (rho * (1 - rho) * (h - t) / likelihood) + 2 * w)
    opt = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                   options={'maxiter': 500, 'ftol': 1e-12})
    if not opt.success:
        raise ValueError(opt.message)
    return MixingModel(vec, opt.x)


@dataclass
class Probe:
    field: Field
    ids: list
    posterior: np.ndarray
    predicted: np.ndarray
    delta: np.ndarray
    mass: np.ndarray
    value: float
    design: dict


def decision(field, ids, prior, f, start, other, own):
    # Marginalize the original 25% replacement channel over the exact bins.
    other = .75 * other + .25 * field.noise
    own = .75 * own + .25 * field.noise
    joint = other[:, None] * np.asarray(prior)[None, :]
    joint[:, ids.index(f)] = own * prior[ids.index(f)]
    mass = joint.sum(axis=1)
    posterior = np.divide(joint, mass[:, None], out=np.tile(prior, (len(mass), 1)), where=mass[:, None] > 0)
    inc = ids.index(start)
    # Correctly predicting the null class earns no point on the official endpoint.
    winner = 1 + posterior[:, 1:].argmax(axis=1)
    diff = posterior[np.arange(len(mass)), winner] - posterior[:, inc]
    ok = (diff > .25) & (prior[winner] - prior[inc] <= .25) & (winner != inc)
    chosen = np.where(ok, winner, inc)
    delta = np.where(ok, diff, 0.)
    gain = np.where(ok, posterior[np.arange(len(mass)), winner] - (posterior[:, inc] if start else 0.), 0.)
    return posterior, np.asarray(ids)[chosen], delta, mass, float(mass @ gain)


def probes(case, target_head, mixing):
    pub, ids, i, prior, start, descriptions, historical = case
    target = target_distributions(descriptions, target_head)
    xs = [mixing_features(descriptions[s], s, historical[f, s], target[s], own)
          for f, s in pub.menu for own in (False, True)]
    rho = expit(mixing.vec.transform(xs) @ mixing.w).reshape(-1, 2)
    result = {}
    for (q, (r0, r1)) in zip(pub.menu, rho, strict=True):
        f, s = q
        h, t, field = historical[q], target[s], descriptions[s]
        args = decision(field, ids, prior, f, start, h + r0 * (t - h), h + r1 * (t - h))
        x = {'value': args[-1], 'overlap': np.minimum(h, t).sum(), 'can_change': bool(np.any(args[2])),
             'field': s, 'checks_start': f == start, 'tested_prior': prior[ids.index(f)],
             'max_posterior_gain': args[2].max(), 'rate_gap': r1 - r0, **field.tags}
        result[q] = Probe(field, ids, *args, x)
    return result
