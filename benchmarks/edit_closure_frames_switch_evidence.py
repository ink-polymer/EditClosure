"""Learn field-value evidence directly from the identity of the referred offer."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer

from . import edit_closure_frames_switch_channel as chan


@dataclass
class Block:
    s: str
    field: object
    features: list
    distributions: np.ndarray


def design(case):
    pub, ids, _, p, _, desc, histories = case
    base = np.array([[np.log(max(float(a), 1e-12)), float(f == 0), pub.similarity.get(f, 0.),
                      1 / (1 + pub.key[1] - pub.created.get(f, -1000))]
                     for f, a in zip(ids, p, strict=True)])
    blocks = []
    for s, field in desc.items():
        features = []
        for v, row in zip(field.values, field.rows, strict=True):
            vals = {k: float(row[k]) for k in ('other', 'empty', 'state_choice', 'explicit', 'mentions',
                    'visible', 'previous', 'recent', 'write', 'user_recency', 'wizard_recency')}
            # Only discriminate between offers when something in the visible
            # prefix identifies this value or this slot as relevant.
            vals['unique_direct'] = max(vals['explicit'], vals['visible']) * (1 - row['fraction_same_value'])
            vals['recent_without_direct'] = vals['recent'] * (not field.tags['explicit'] and not field.tags['visible'])
            vals['empty_with_mention'] = vals['empty'] * (field.tags['mentions'] or field.tags['explicit'])
            features.append({**vals, **{s + '/' + k: x for k, x in vals.items()}})
        empty = np.zeros(len(field.values))
        empty[field.column(())] = 1.
        h = np.stack([histories.get((f, s), empty) for f in ids])
        blocks.append(Block(s, field, features, h))
    return base, blocks


def denoise(h, noise, col):
    """Posterior over factual bins for one 25%-replacement report."""
    posterior = .25 * noise[col] * h
    posterior[col] += .75 * h[col]
    return posterior / posterior.sum() if posterior.sum() > 0 else h.copy()


class FitData:
    def __init__(self, groups, vectorizer):
        features, base, targets, offsets, counts, f_index, local_offsets, wts = [], [], [], [], [], [], [], []
        h_values, h_rows, h_cols = [], [], []
        n_f = n_v = n_pair = 0
        for b, blocks, chosen, observed, target, weight in groups:
            k = len(b)
            base.extend(b)
            offsets.append(n_f)
            counts.append(k)
            targets.append(n_f + target)
            wts.append(weight)
            for block in blocks:
                dist = block.distributions
                if chosen is not None and block.s == chosen[1]:
                    dist = dist.copy()
                    j = chosen[0]
                    dist[j] = denoise(dist[j], block.field.noise, block.field.column(observed))
                ri, ci = np.nonzero(dist)
                h_rows.extend(n_pair + ri)
                h_cols.extend(n_v + ci)
                h_values.extend(dist[ri, ci])
                local_offsets.append(n_v)
                features.extend(block.features)
                f_index.extend(range(n_f, n_f + k))
                n_v += dist.shape[1]
                n_pair += k
            n_f += k
        self.x = vectorizer.transform(features)
        self.h = sparse.csr_matrix((h_values, (h_rows, h_cols)), shape=(n_pair, n_v))
        self.base = np.asarray(base)
        self.targets = np.asarray(targets)
        self.wts = np.asarray(wts)
        self.offsets = np.asarray(offsets)
        self.counts = np.asarray(counts)
        self.pairs = np.asarray(f_index)
        self.local = np.asarray(local_offsets)
        self.local_size = np.diff(np.r_[self.local, n_v])

    def loss(self, w):
        base_dim = self.base.shape[1]
        logits = self.x @ w[base_dim:]
        logits -= np.repeat(np.maximum.reduceat(logits, self.local), self.local_size)
        tilted = np.exp(logits)
        mass = self.h @ tilted
        scores = self.base @ w[:base_dim] + np.bincount(self.pairs, weights=np.log(mass), minlength=len(self.base))
        centered = scores - np.repeat(np.maximum.reduceat(scores, self.offsets), self.counts)
        exp = np.exp(centered)
        totals = np.add.reduceat(exp, self.offsets)
        nll = self.wts @ (np.log(totals) - centered[self.targets])
        delta = exp / np.repeat(totals, self.counts)
        delta[self.targets] -= 1
        delta *= np.repeat(self.wts, self.counts)
        gradient = np.r_[self.base.T @ delta, self.x.T @ (tilted * (self.h.T @ (delta[self.pairs] / mass)))]
        # Shrink toward the frozen original source scores and neutral field effects.
        reg = w.copy()
        reg[0] -= 1.
        return nll + 2 * (reg @ reg), gradient + 4 * reg


@dataclass
class EvidenceModel:
    vectorizer: object
    w: np.ndarray


def fit(groups):
    vec = DictVectorizer()
    vec.fit(features for _, blocks, *_ in groups for block in blocks for features in block.features)
    data = FitData(groups, vec)
    w = np.zeros(data.base.shape[1] + data.x.shape[1])
    w[0] = 1.
    result = minimize(data.loss, w, jac=True, method='L-BFGS-B',
                      options={'maxiter': 450, 'ftol': 1e-10})
    if not result.success:
        raise ValueError(result.message)
    return EvidenceModel(vec, result.x)


def probes(case, design_pair, model):
    pub, ids, _, _, start, _, _ = case
    b, blocks = design_pair
    scores = b @ model.w[:b.shape[1]]
    rows = [x for block in blocks for x in block.features]
    effects = model.vectorizer.transform(rows) @ model.w[b.shape[1]:]
    offset = 0
    distributions = {}
    for block in blocks:
        field, h = block.field, block.distributions
        u = effects[offset:offset + len(field.values)]
        factor = np.exp(u - u.max())
        offset += len(u)
        tilted = h * factor
        scale = tilted.sum(axis=1)
        scores += np.log(scale)
        distributions[block.s] = field, h, tilted / scale[:, None]
    p = softmax(scores)
    out = {}
    for q in pub.menu:
        f, s = q
        j = ids.index(f)
        field, h, tilted = distributions[s]
        args = chan.decision(field, ids, p, f, start, h[j], tilted[j])
        design_row = {'value': args[-1], 'can_change': bool(np.any(args[2])), 'field': s,
                      'checks_start': f == start, 'tested_prior': p[j], 'max_posterior_gain': args[2].max(),
                      'distribution_distance': 1 - np.minimum(h[j], tilted[j]).sum(), **field.tags}
        out[q] = chan.Probe(field, ids, *args, design_row)
    return p, out
