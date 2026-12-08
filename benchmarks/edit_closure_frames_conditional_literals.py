"""Resolve the concrete value of one paid field within its frozen coarse response."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import prepare_frames_read_dependents as prev


@dataclass
class Literals:
    coarse: object
    named: dict
    backoff: dict

    def column(self, value):
        if value in self.named:
            return self.named[value]
        return self.backoff[self.coarse.column(value)]


@dataclass
class Split:
    field: Literals
    bins: np.ndarray
    noise: np.ndarray
    offset: np.ndarray
    features: np.ndarray

    def conditional(self, w):
        logits = self.offset + self.features @ w
        prob = np.empty_like(logits)
        for b in np.unique(self.bins):
            cols = self.bins == b
            prob[:, cols] = softmax(logits[:, cols], axis=1)
        return prob


def split(menu, q, d, table, alphabet):
    pub, slot = menu.pub, q[1]
    t = d.test
    snapshots = [menu.ledger.at(g, slot, pub.key[1] - 1) if g else None for g in t.ids]
    residents = [pub.bank.get(g, {}).get(slot, ()) for g in t.ids]
    names = set(table.values[:-1]) | {()} | set(residents) | {x.value for x in snapshots if x}
    if d.field.other_value:
        names.add(d.field.other_value)
    values = sorted(names)
    named = {v: j for j, v in enumerate(values)}
    # Coarse class 2 is equality to a single named value, so it has no unknown bucket.
    backoff = {b: len(values) + b for b in (0, 1)}
    field = Literals(d.field, named, backoff)
    bins = np.array([d.field.column(v) for v in values] + [0, 1])
    nu = np.bincount([field.column(v) for v in alphabet], minlength=len(bins)) / len(alphabet)
    np.testing.assert_allclose(np.bincount(bins, weights=nu, minlength=3), d.noise, atol=1e-13)
    bg = np.zeros(len(bins))
    for v, mass in zip(table.values[:-1], table.background[:-1], strict=True):
        bg[named[v]] = mass
    missing = np.array([v not in table.index for v in values] + [True, True])
    unknown = (nu + 1 / len(bins)) * missing
    bg += table.background[-1] * unknown / unknown.sum()
    bg = .995 * bg + .005 / len(bg)
    cue = pub.links[t.i].cues.get(slot, ())
    where = np.arange(len(bins))
    actual = [*values, None, None]
    empty = where == named[()]
    unknown_bin = where >= len(values)
    cue_match = np.array([bool(v and set(v).intersection(cue)) for v in actual])
    owner_id = t.ids.index(q[0])
    owner_match = where == named[residents[owner_id]]
    owners = np.array([sum(bool(g) and residents[s] == v for s, g in enumerate(t.ids)) for v in actual])
    rows = []
    for s, g in enumerate(t.ids):
        resident = (where == named[residents[s]]) & bool(g)
        capture = ((where == named[snapshots[s].value]) if snapshots[s] else np.zeros(len(bins), bool))
        owner = g == q[0]
        incumbent = s == t.inc
        shared = bool(t.features[s]["shared_origin"])
        sim = pub.similarity.get(g, 0.)
        rows.append(np.column_stack([
            empty, unknown_bin, cue_match, owner_match, resident, capture, resident / np.maximum(owners, 1),
            resident & ~empty, capture & ~empty, resident & cue_match, capture & cue_match,
            owner * empty, owner * owner_match, incumbent * empty, incumbent * resident,
            shared * capture, sim * resident, (g == 0) * unknown_bin,
            (pub.links[t.i].action == "request_compare") * resident,
            (pub.links[t.i].action == "switch_frame") * capture]))
    return Split(field, bins, nu, np.log(bg), np.asarray(rows))


def fit(examples):
    # Conditional likelihood of the actual field given its coarse class and the
    # official reference. A frame's weight is divided among its reference tests.
    xs, offsets, labels, weights = zip(*examples, strict=True)
    sizes = np.array([len(x) for x in xs])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    group = np.repeat(np.arange(len(xs)), sizes)
    x, offset = np.vstack(xs), np.concatenate(offsets)
    y, weights = starts + labels, np.asarray(weights)

    def loss(w):
        z = x @ w + offset
        peak = np.maximum.reduceat(z, starts)
        unnorm = np.exp(z - peak[group])
        total = np.add.reduceat(unnorm, starts)
        grad = unnorm / total[group]
        grad[y] -= 1.
        return ((peak + np.log(total) - z[y]) @ weights + 2. * (w @ w),
                x.T @ (grad * weights[group]) + 4. * w)

    zero = np.zeros(x.shape[1])
    opt = minimize(loss, zero, jac=True, method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 250})
    if not opt.success:
        raise ArithmeticError(opt.message)
    return opt.x, dict(tests=len(xs), multiple_outcomes=int(sum(sizes > 1)),
                       initial=float(loss(zero)[0]), final=float(opt.fun))


def refine(d, coarse_clean, prior, original, fine, w):
    split_prob = fine.conditional(w)
    clean = coarse_clean[fine.bins] * split_prob.T[:, None, :]
    noise = fine.noise[:, None, None] * coarse_clean.sum(axis=0)
    joint = .75 * clean + .25 * noise
    return clean, prev.prev.channel.posterior(
        SimpleNamespace(test=d.test, field=fine.field, noise=fine.noise), prior, original, clean, joint)


def can_correct(clean_by_source, prior, y, inc, fine_mass, fine_noise):
    """Sharp one-row bound allowing every association within a frozen coarse row."""
    mass = .75 * fine_mass + .25 * fine_noise
    if mass <= 0:
        return False
    lo = .25 * fine_noise * prior / mass
    hi = lo + .75 * clean_by_source / mass
    # Maximize the winning class, then fill the remaining bins up to their caps.
    top = min(hi[y], 1. - (lo.sum() - lo[y]))
    cap = np.full(len(prior), top)
    cap[inc] -= .25
    strict = (np.arange(len(prior)) < y) | (np.arange(len(prior)) == inc)
    cap[strict] -= 1e-10
    other = np.arange(len(prior)) != y
    return bool(np.all(lo[other] <= cap[other] + 1e-14) and
                np.minimum(hi, cap)[other].sum() >= 1. - top - 1e-14)
