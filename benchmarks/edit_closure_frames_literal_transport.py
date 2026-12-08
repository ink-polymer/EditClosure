"""Learn source odds across literal return classes while preserving both public margins."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import edit_closure_frames_clean_marginal as balancing


def features(fine, d):
    n = len(d.test.ids)
    exact = fine.features
    own = np.array([r["source_owner"] for r in d.rows])
    common = np.array([r["shared_origin"] for r in d.rows])
    incumbent = np.arange(n) == d.test.inc
    null = np.array(d.test.ids) == 0
    extra = [f[:, None] * (fine.bins == b)[None, :] for f in (own, common, incumbent, null)
             for b in (1, 2)]
    return np.concatenate([exact, np.stack(extra, axis=-1)], axis=2)


def adjust(clean, x, w):
    m, _, n = clean.shape
    latent = clean.reshape(m, 2 * n).sum(axis=0)
    margin = clean.sum(axis=(1, 2))
    base = clean.reshape(m, 2 * n).T
    log_factor = x @ w
    factor = np.tile(np.exp(log_factor - log_factor.max(axis=1, keepdims=True)), (2, 1))
    # Row-normalizing factors do not change the projected table.
    joint = balancing.project(np.maximum(base, 1e-100) * factor, latent, margin)
    return joint.T.reshape(clean.shape)


class Batch:
    """Batched implicit differentiation of the per-frame margin constraints."""
    def __init__(self, cases):
        m = cases[0][0].shape[0]
        width = max(c.shape[2] for c, *rest in cases) * 2
        n = len(cases)
        self.prior = np.zeros((n, width))
        self.gold = np.zeros_like(self.prior)
        self.base = np.zeros((n, width, m))
        self.x = np.zeros((n, width, m, cases[0][1].shape[-1]))
        self.nu = np.empty((n, m))
        self.target = np.empty((n, m))
        self.obs = np.empty((n, m))
        self.weights = np.empty(n)
        for i, (clean, x, nu, observed, source, weight) in enumerate(cases):
            nsrc = clean.shape[2]
            size = 2 * nsrc
            base = clean.reshape(m, size).T
            self.prior[i, :size] = base.sum(axis=1)
            self.gold[i, [source, nsrc + source]] = 1
            self.target[i] = base.sum(axis=0)
            self.base[i, :size] = np.log(np.maximum(base, 1e-100))
            self.x[i, :size] = np.tile(x, (2, 1, 1))
            self.nu[i] = nu
            self.obs[i] = observed
            self.weights[i] = weight
        self.label_mass = self.prior * self.gold

    def loss(self, w):
        prob = softmax(self.base + self.x @ w, axis=-1)
        for _ in range(2000):
            margin = np.einsum("nr,nrc->nc", self.prior, prob)
            if np.max(np.abs(self.target - margin)) < 1e-12:
                break
            prob *= (self.target / margin)[:, None, :]
            prob /= prob.sum(axis=-1, keepdims=True)
        else:
            raise ArithmeticError("Failed to match the literal and latent margins")
        p_gold = self.label_mass.sum(axis=1, keepdims=True)
        joint = .75 * np.einsum("nr,nrc->nc", self.label_mass, prob) + .25 * self.nu * p_gold
        total = .75 * self.target + .25 * self.nu
        observed = self.obs * self.weights[:, None]
        value = -(observed * np.log(joint / total)).sum()
        derivative = -.75 * (observed / joint)[:, None, :] * self.gold[:, :, None]
        def gradient(d):
            return self.prior[:, :, None] * prob * (d - (prob * d).sum(axis=2, keepdims=True))
        grad = gradient(derivative)
        if prob.shape[2] > 1:
            free = prob[:, :, 1:]
            jac = -np.einsum("nr,nrc,nrd->ncd", self.prior, free, free)
            j = np.arange(free.shape[2])
            jac[:, j, j] += margin[:, 1:]
            # The constant column potential is redundant; set its first value to zero.
            shift = np.linalg.solve(jac, grad[:, :, 1:].sum(axis=1)[:, :, None])[:, :, 0]
            grad -= gradient(np.c_[np.zeros(len(shift)), shift][:, None, :])
        return value, np.einsum("nrc,nrcd->d", grad, self.x)


def fit(cases):
    groups = {}
    constant = 0.
    for clean, x, nu, col, source, weight in cases:
        sel = clean.sum(axis=(1, 2)) > 0
        obs = .25 * nu.copy()
        obs[col] += .75
        # A report with zero clean mass can only be replacement and leaves the prior unchanged.
        if np.any(obs[~sel] > 0):
            if np.any((obs > 0) & ~sel & (nu <= 0)):
                raise ValueError("Observed an impossible field value")
            constant -= weight * obs[~sel].sum() * np.log(clean[:, :, source].sum())
        groups.setdefault(int(sel.sum()), []).append((clean[sel], x[:, sel], nu[sel], obs[sel], source, weight))
    batches = [Batch(rows) for rows in groups.values()]
    start = np.zeros(cases[0][1].shape[-1])
    def objective(w):
        val, grad = constant + 2 * w @ w, 4 * w
        for batch in batches:
            v, g = batch.loss(w)
            val += v
            grad += g
        return val, grad
    initial = objective(start)[0]
    opt = minimize(objective, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-11, "maxiter": 220})
    if not opt.success:
        raise ArithmeticError(opt.message)
    return opt.x, dict(tests=len(cases), initial=float(initial), final=float(opt.fun), iterations=int(opt.nit))
