"""A one-read source/field model with fixed public marginals."""
import numpy as np
from . import edit_closure_frames_switch_channel as channel
from . import edit_closure_frames_public_memory as memory


def center(features, prior, field):
    """Double center a feature table under the independent source and field laws."""
    by_source = np.einsum('svk,v->sk', features, field)
    by_value = np.einsum('s,svk->vk', prior, features)
    return features - by_source[:, None] - by_value[None] + (prior @ by_source)


def design(case, q, rebuilt, local):
    pub, ids, pos, prior, start, fields, history = case
    f, s = q
    field = fields[s]
    n, m = len(ids), len(field.values)
    lookup = field.position
    retrieved = history[q]
    relations = np.array([[int(v == f), int(v == start), int(v in memory.ancestors(f, local[1]) - {f}),
                           int(v != 0 and f in memory.ancestors(v, local[1]) - {v}), float(v == 0),
                           float(p)] for v,p in zip(ids, prior, strict=True)])
    writes = {w.destination:w.value for w in local[0].get(s, ()) if w.destination}
    scores = np.zeros((n, m, 4))
    for j, v in enumerate(ids):
        if not v:
            continue
        for k, value in enumerate((pub.bank[v].get(s, ()), rebuilt.bank[v].get(s, ()), writes.get(v))):
            if value is not None:
                scores[j, lookup[value], k] = 1.
        if (v,s) in history:
            scores[j, :, 3] = history[v,s]
    tags = ('explicit', 'mentions', 'visible', 'previous', 'recent', 'state_choice', 'empty', 'other')
    evidence = np.array([[r[t] for t in tags] for r in field.rows], dtype=float)
    cues = evidence[:, :4].max(axis=1)
    own = relations[:, 0]
    cross = (relations[:,None,:,None] * evidence[None,:,None,:]).reshape(n,m,-1)
    features = np.concatenate([scores, scores * own[:,None,None], scores * cues[None,:,None], cross], axis=2)
    return center(features, prior, retrieved)


def fit_statistics(features, prior, history, source, response):
    rows = features.reshape(-1, features.shape[-1])
    weights = np.outer(prior, history).ravel()
    return rows.T @ (rows * weights[:, None]), features[source,response]


def fit(stats):
    gram = sum(s[0] for s in stats)
    moment = sum(s[1] for s in stats)
    return np.linalg.solve(gram + 3. * np.eye(len(moment)), moment)


def joint_law(features, prior, hist, coef):
    # Shorten only the association if its linear estimate would assign negative mass.
    score = features @ coef
    ratio = 1. + score / max(1., -float(score.min()))
    return np.outer(prior, hist) * ratio


def gap_upper(prior, hist, noise, target, incumbent):
    """Sharp row-wise posterior margin over all joint laws with these two marginals."""
    if target == incumbent:
        return np.zeros(len(hist))
    pt, pi = prior[[target, incumbent]]
    best = np.minimum(pt, hist) - np.maximum(0., hist + pi - 1.)
    mass = .75 * hist + .25 * noise
    return np.divide(.75 * best + .25 * noise * (pt - pi), mass,
                     out=np.zeros_like(mass), where=mass > 0)


def probe(case, q, features, coef):
    _, ids, _, prior, start, fields, hist = case
    f, s = q
    field = fields[s]
    prior = np.asarray(prior)
    joint = .75 * joint_law(features, prior, hist[q], coef) + .25 * np.outer(prior,field.noise)
    mass = joint.sum(axis=0)
    post = np.divide(joint.T,mass[:,None],out=np.tile(prior,(len(mass),1)),where=mass[:,None]>0)
    inc = ids.index(start)
    winner = 1 + post[:,1:].argmax(axis=1)
    margin = post[np.arange(len(mass)),winner] - post[:,inc]
    ok = (margin>.25) & (prior[winner]-prior[inc]<=.25) & (winner!=inc)
    margin = np.where(ok,margin,0.)
    pred = np.asarray(ids)[np.where(ok,winner,inc)]
    gain = float(mass @ (margin + (ok * post[:,inc] if not start else 0.)))
    features = {'value':gain, 'can_change':bool(ok.any()), 'field':s, 'checks_start':f==start,
                'tested_prior':prior[ids.index(f)], 'max_posterior_gain':float(margin.max()), **field.tags}
    return channel.Probe(field, ids, post, pred, margin, mass, gain, features)
