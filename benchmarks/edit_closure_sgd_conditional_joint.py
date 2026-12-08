"""Rank closed states conditional on one possible read and score legal addresses."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .edit_closure_noisy_dialogue import SCENARIOS
from .edit_closure_sgd_closed_rank import mentions, words


CHANNELS = tuple(name for name, _, _ in SCENARIOS)
IID25 = CHANNELS.index('iid25')
EPS = 1e-12
MODES = ('read_only', 'repair_fixed', 'joint', 'joint_conservative')


@dataclass(frozen=True)
class Options:
    states: np.ndarray
    features: np.ndarray


def contextual_probabilities(anchor):
    _, prior, keep, writes = anchor
    p = np.asarray(prior[2:], dtype=float)
    p = p / p.sum()
    report = .75*np.diag(p) + .25*p[None, :]/len(p)
    latent = np.outer(report.sum(axis=1), writes)
    latent[:, 2:] += keep*report
    total = latent.sum(axis=1, keepdims=True)
    if not np.all(total > 0.) or not np.isfinite(latent).all() or (latent < 0.).any():
        raise ValueError('The public return model is not a probability law')
    return p, latent / total


def compile_address(visible, public, q, grid, codes, before, protected, heard):
    """Include all top-two single unread repairs plus no change and an outside class."""
    paid, entry = public.anchors[q]
    stamp = entry[0]
    decode, aligned = grid[codes], grid[before].copy()
    aligned[:, paid] = decode[:, paid]
    changed = decode != aligned
    if (changed.sum(axis=1) > 2).any():
        raise ValueError('The predecessor violated the original closed-edit budget')
    prior, conditioned = contextual_probabilities(entry)
    if len(prior) != len(decode):
        raise ValueError('The response alphabet and closure table disagree')
    domains, turn = visible.domains, public.turn
    ranking = [np.argsort(-p, kind='stable')[:2] for p in public.posterior]
    dims = tuple(map(len, domains))
    lookup = [
        {speaker: np.asarray([heard.get((role, words(v)), -1) if v not in ('', 'dontcare') else -1 for v in domain])
         for role, speaker in enumerate(('user', 'system'))} for domain in domains
    ]
    numeric = [bool(domain[2:]) and all(v.isdecimal() for v in domain[2:]) for domain in domains]
    result = []
    for y, old in enumerate(decode):
        states = [old]
        slots = [-1]
        for i, top in enumerate(ranking):
            if i == paid:
                continue
            rest = int(changed[y].sum()) - int(changed[y, i])
            for value in top:
                if (value == old[i] or (i in protected and value != protected[i])
                        or rest + (value != aligned[y, i]) > 2):
                    continue
                candidate = old.copy()
                candidate[i] = value
                states.append(candidate)
                slots.append(i)
        table = np.asarray(states)
        pos = np.arange(len(table))
        local = np.column_stack([p[table[:, i]] for i, p in enumerate(public.posterior)])
        local[:, paid] = conditioned[y, table[:, paid]]
        logp = np.log(np.maximum(local, 1e-8))
        ranks = np.column_stack([table[:, i] == top[0] for i, top in enumerate(ranking)])
        user = np.column_stack([lookup[i]['user'][table[:, i]] for i in range(len(domains))])
        system = np.column_stack([lookup[i]['system'][table[:, i]] for i in range(len(domains))])
        edits = np.asarray(slots)
        take = np.maximum(0, edits)
        alter = edits >= 0
        categorical = np.asarray(numeric)[take]
        # Features are relative to the same response, so they cannot indicate the factual branch.
        x = np.column_stack((
            np.ones(len(table)), ~alter, alter, np.zeros(len(table)), logp.mean(axis=1),
            logp.min(axis=1), local[:, paid], ranks.mean(axis=1), (table == 0).mean(axis=1),
            (table == 1).mean(axis=1), (user >= 0).mean(axis=1), (system >= 0).mean(axis=1),
            (user == turn).mean(axis=1), (system == turn).mean(axis=1), (table != aligned[y]).sum(axis=1),
            np.full(len(table), turn-stamp), np.full(len(table), len(prior)), np.full(len(table), prior[y]),
            table[:, paid] == y+2, alter & categorical, alter & (table[pos, take] == 0),
            alter & (table[pos, take] == 1), alter & (user[pos, take] == turn),
            alter & (system[pos, take] == turn), alter & ((user[pos, take] >= stamp) | (system[pos, take] >= stamp)),
            alter*(logp[pos, take]-logp[0, take]),
        )).astype(np.float32)
        outside = x[0].copy()
        outside[:4] = (1., 0., 0., 1.)
        result.append(Options(np.r_[np.ravel_multi_index(table.T, dims), -1], np.vstack((x, outside))))
    return result, prior


def distribution(x, offset, weights):
    sizes = np.diff(np.r_[offset, len(x)])
    group = np.repeat(np.arange(len(offset)), sizes)
    logits = x @ weights
    normalizer = np.maximum.reduceat(logits, offset)
    exp = np.exp(logits-normalizer[group])
    denominator = np.add.reduceat(exp, offset)
    return exp/denominator[group], group, normalizer+np.log(denominator)


def fit(x, lengths, truth, weights):
    """Fit one normalized distribution over mutually exclusive terminal states."""
    x = np.array(x, dtype=np.float64, copy=True)
    sizes = np.asarray(lengths)
    offset = np.r_[0, np.cumsum(sizes[:-1])]
    target = offset + np.asarray(truth)
    group_weights = np.asarray(weights, dtype=float)
    group_weights /= group_weights.sum()
    std = x.std(axis=0)
    scale = np.where(std > 1e-6, std, 1.)
    x /= scale
    count = len(x)
    labels = np.zeros(count)
    labels[target] = group_weights
    group = np.repeat(np.arange(len(sizes)), sizes)

    def loss(theta):
        z = x @ theta
        peak = np.maximum.reduceat(z, offset)
        e = np.exp(z-peak[group])
        cum = np.add.reduceat(e, offset)
        p = e/cum[group]
        cross_entropy = float(group_weights @ (peak+np.log(cum)-z[target]))
        return cross_entropy + .002*float(theta @ theta), x.T @ (p*group_weights[group]-labels) + .004*theta

    trained = minimize(loss, np.zeros(x.shape[1]), method='L-BFGS-B', jac=True, options={'maxiter': 160})
    if not trained.success or not np.isfinite(trained.x).all():
        raise ValueError(f'The setwise probability fit did not converge: {trained.message}')
    return trained.x/scale


def decoded(prob, options, conservative=False):
    """Apply at most one edit after seeing the response, retaining an abstention path."""
    best = int(np.argmax(prob[:-1]))
    floor, margin = (.8, .05) if conservative else (.5, .015)
    if best and (prob[best] < floor or prob[best]-prob[0] <= margin):
        best = 0
    if len(prob) != len(options) or options[-1] != -1 or options[best] < 0:
        raise ValueError('The outside class cannot be returned as a state')
    return best


def utilities(values, return_prior):
    """Average conditional terminal correctness under the frozen read noise laws."""
    p = np.asarray(return_prior)
    p = p/p.sum()
    return [(1.-rate)*float(p @ values) + rate*float((np.roll(p, 1) if kind == 'shift' else np.full(len(p), 1/len(p))) @ values)
            for _, rate, kind in SCENARIOS]


def choose(utilities, incumbent, margin):
    gap = np.asarray(utilities)-np.asarray(utilities)[incumbent]
    safe = (gap >= -EPS).all(axis=1)
    best = int(np.argmax(np.where(safe, gap[:, IID25], -np.inf)))
    return best if gap[best, IID25] > margin+EPS else incumbent
