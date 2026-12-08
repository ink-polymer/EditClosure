"""Estimate one public source distribution per reference before valuing a read."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import edit_closure_frames_clean_marginal as margins
from . import edit_closure_frames_offer_constraints as offers


ACTIONS = ("request_compare", "switch_frame", "request", "inform", "affirm")
CONTEXT_FIELD = SimpleNamespace(values=(None,))


@dataclass
class PublicReference:
    ids: list
    start: int
    prior: np.ndarray
    context: np.ndarray
    roles: np.ndarray
    action: str


def reference(ctx, i):
    info = ctx.menu.priors[ctx.pub.key, i]
    ids = info["ids"]
    start = ids.index(info["start"])
    public, _ = offers.features(ctx, (-1, ""), CONTEXT_FIELD, i, ids, start)
    births = ctx.pub.created
    now = ctx.pub.key[1]
    latest = max(births.values())
    parents = ctx.menu.local[1]
    roles = []
    for g in ids:
        group = sorted(s for s in ids if s and births[s] == births[g]) if g else []
        pos = group.index(g) if g else -1
        roles.append([
            g == 0, g == ids[start], g != 0 and births[g] == latest,
            g != 0 and births[g] == now-1, 1/(1+now-births[g]) if g else 0,
            bool(g and parents.get(g) == ids[start]), bool(g and parents.get(ids[start]) == g),
            bool(g and parents.get(g) and parents.get(g) == parents.get(ids[start]) and g != ids[start]),
            len(group)>1 and pos==0, len(group)>1 and pos==len(group)-1,
            len(group)>1 and pos==i and len(ctx.specs)>1,
            ctx.pub.similarity.get(g, 0.), public[0,len(roles),3],
            public[0,len(roles),offers.COMMON+4],
        ])
    return PublicReference(ids, start, ctx.priors[i], public[0], np.asarray(roles), ctx.specs[i].act)


@dataclass
class Basis:
    center: np.ndarray
    components: np.ndarray

    @classmethod
    def fit(cls, frames):
        x = np.asarray(frames, dtype=float)
        center = x.mean(axis=0)
        _, singular, vectors = np.linalg.svd(x-center, full_matrices=False)
        # Unit empirical component variance and bounded utterance leverage.
        scales = np.maximum(singular[:16] / np.sqrt(len(x)-1), 1e-6)
        return cls(center, vectors[:16].T / scales)

    def encode(self, embedding):
        return np.clip((embedding-self.center) @ self.components, -4., 4.)


def features(ref, semantic):
    intent = np.array([ref.action == name for name in ACTIONS], dtype=float)
    interactions = ref.roles[:,:,None] * np.r_[intent, semantic][None,None,:]
    return np.column_stack((ref.context, ref.roles, interactions.reshape(len(ref.ids),-1)))


@dataclass
class PublicHead:
    basis: Basis
    semantic: np.ndarray
    role_only: np.ndarray

    @classmethod
    def fit(cls, frames):
        basis = Basis.fit([e for e, _ in frames])
        weights = []
        for use_embedding in (True, False):
            design, offsets, labels, importance = [], [], [], []
            for embedding, refs in frames:
                z = basis.encode(embedding) if use_embedding else []
                for ref, true in refs:
                    design.append(features(ref,z))
                    offsets.append(np.log(ref.prior))
                    labels.append(ref.ids.index(true))
                    importance.append(1./len(refs))
            sizes = np.asarray([len(a) for a in offsets])
            starts = np.r_[0, np.cumsum(sizes)[:-1]]
            rows = np.repeat(np.arange(len(sizes)), sizes)
            x = np.vstack(design)
            offset = np.concatenate(offsets)
            target = starts + labels
            wgt = np.array(importance)

            def loss(w):
                logits = offset + x@w
                peak = np.maximum.reduceat(logits, starts)
                un = np.exp(logits - peak[rows])
                sums = np.add.reduceat(un, starts)
                grad = un/sums[rows]
                grad[target] -= 1.
                return (wgt@(peak+np.log(sums)-logits[target]) + 2*w@w,
                        x.T@(grad*wgt[rows]) + 4*w)

            opt = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                           options={"ftol": 1e-12, "maxiter": 400})
            if not opt.success:
                raise RuntimeError(opt.message)
            weights.append(opt.x)
        return cls(basis, *weights)

    def predict(self, ref, embedding, mode):
        if mode == "inherited":
            return ref.prior
        if mode not in ("semantic","role_only"):
            raise ValueError(mode)
        z = self.basis.encode(embedding) if mode == "semantic" else []
        w = self.semantic if mode == "semantic" else self.role_only
        return softmax(np.log(ref.prior) + features(ref,z)@w)


def observation_law(world, h, nu, prior):
    """Keep relative source/field associations while imposing the same prior at all addresses."""
    clean = margins.project(world.T, prior, h).T
    noisy = .75*clean + .25*nu[:,None]*prior
    mass = .75*h + .25*nu
    cond = np.divide(clean,h[:,None],out=np.tile(prior,(len(h),1)),where=h[:,None]>0)
    post = np.divide(noisy,mass[:,None],out=np.tile(prior,(len(h),1)),where=mass[:,None]>0)
    if not np.allclose(mass@post,prior,rtol=0,atol=2e-11):
        raise ArithmeticError("Address changed the public source distribution")
    return cond, post


def select(ctx, q, margin, weight, priors):
    if q[1] not in ctx.fields:
        return {}
    field, h = ctx.field(q,margin)
    choices = []
    for i, spec in enumerate(ctx.specs):
        if q[1] not in spec.fields:
            continue
        info = ctx.menu.priors[ctx.pub.key,i]
        ids = info["ids"]
        inc = ids.index(info["start"])
        x, touched = offers.features(ctx,q,field,i,ids,inc)
        world, old_before, _ = offers.table(ctx.priors[i],x,h,field.noise,weight)
        prior = priors[i]
        clean, post = observation_law(world,h,field.noise,prior)
        winner = post.argmax(axis=1)
        row = np.arange(len(h))
        gap = post[row,winner]-post[:,inc]
        allow = (winner!=0)&(winner!=inc)&(gap>.25)&(touched[winner]|touched[inc])
        allow &= (.75*h+.25*field.noise)>0
        for old in (np.asarray(info["p"]),ctx.priors[i],old_before,prior):
            allow &= old[winner]-old[inc]<=.25
        allow &= clean[row,winner]*prior[inc] > clean[:,inc]*prior[winner]+1e-14
        if allow.any():
            choices.append((i, ids, post, np.where(allow,np.asarray(ids)[winner],ids[inc]),
                            np.where(allow,gap,0.)))
    if not choices:
        return {}
    top = np.argmax([item[-1] for item in choices],axis=0)
    probe = offers.previous.run.prev.identity.binary.Probe
    return {i:probe(field,ids,post,pred,np.where(top==j,gap,0.))
            for j,(i,ids,post,pred,gap) in enumerate(choices) if np.any((top==j)&(gap>.25))}
