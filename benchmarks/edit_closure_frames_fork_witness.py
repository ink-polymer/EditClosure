"""Ask whether one visible descriptor of two competing offers survives a field read."""
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from . import edit_closure_frames_fork_roles as roles


@dataclass(frozen=True)
class Query:
    address: tuple
    terms: frozenset
    cue: str
    priority: float

    def column(self, report):
        return int(bool(self.terms.intersection(report)))


def questions(frame, local):
    pub = frame.original[0][0]
    ids = list(frame.original[2][1][2])
    starts = frame.original[2][2][True][1]
    referenced = [i for i, link in enumerate(pub.links) if link.action in ('switch_frame', 'request_compare')]
    if not referenced:
        return {}
    now, previous = roles.words(pub.text), roles.words(pub.previous_text)
    values = defaultdict(set)
    direct = defaultdict(set)
    for i in referenced:
        for s, v in pub.links[i].cues.items():
            direct[s].update(v)
    for s, log in local[0].items():
        for event in log:
            assert event.turn < pub.key[1]
            values[s].update(event.value)
    for bank in [*pub.bank.values(), pub.mentions, pub.current]:
        for s, v in bank.items():
            values[s].update(v)
    slots = {s for _, s in pub.menu}
    cues = {}
    for s in slots:
        lexical = {v for v in values[s] if roles.mentioned(s, [v], now)}
        before = {v for v in values[s] if roles.mentioned(s, [v], previous)}
        for kind, tokens in [('typed', direct[s]), ('utterance', lexical), ('reply', before)]:
            if tokens:
                cues[s] = kind, frozenset(tokens)
                break
    banks = {f: pub.bank.get(f, {}) for f in ids}
    result = {}
    for q in pub.menu:
        f, s = q
        if s not in cues:
            continue
        kind, terms = cues[s]
        bit = np.array([bool(terms.intersection(banks[c].get(s, ()))) for c in ids])
        idx = ids.index(f)
        weight = 0.
        for i in referenced:
            p = np.asarray(frame.ordering[1][i])
            inc = ids.index(starts[i])
            # Prefer a field differentiating two plausible sources. Explicit
            # references can also warrant checking a missing resident value.
            opposite = float(p[bit != bit[idx]].sum())
            w = p[idx] * (1-p[idx]) * (.1 + opposite)
            if idx == inc or idx == p.argmax():
                w *= 1.25
            weight += w
        level = {'typed': 3., 'utterance': 2., 'reply': 1.}[kind]
        result[q] = Query(q, terms, kind, weight * level)
    return result


def designs(frame, local, query, i):
    pub = frame.original[0][0]
    ids = frame.original[2][1][2]
    owner, slot = query.address
    inc = frame.original[2][2][True][1][i]
    link = pub.links[i]
    banks = pub.bank
    log = local[0].get(slot, ())
    tagged = {}
    for event in log:
        if event.destination:
            tagged[event.destination] = query.column(event.value)
    bits = {f:query.column(banks.get(f, {}).get(slot, ())) for f in ids}
    source_id = local[1]
    agreement = sum(bits.values()) / max(1, len(ids)-1)
    owner_flags = [bits[owner], tagged.get(owner, .5), owner in tagged, agreement,
                   slot in pub.current, slot in pub.mentions, query.cue=='typed', query.cue=='utterance',
                   query.cue=='reply', len(query.terms)==1,
                   *[roles.FAMILY.get(slot)==k for k in roles.FAMILIES]]
    base = [1., *owner_flags]
    source_features = []
    for f in ids:
        parent = source_id.get(f)
        kin = [f==owner, f==inc, bool(f and f==source_id.get(owner)), bool(f and parent==owner),
               bool(f and parent and parent==source_id.get(owner)), f==0, bits[f],
               tagged.get(f,.5), f in tagged, bool(set(link.cues.get(slot, ())) & query.terms),
               link.action=='switch_frame']
        # Only the source-dependent terms change a source posterior. The first
        # block also fits the marginal response rate at each type of public query.
        source_features.append([*base, *kin, *np.outer(kin, owner_flags).ravel()])
    return np.array(source_features), np.array(base)


def fit(rows):
    x, m, y, w = zip(*rows, strict=True)
    def head(features):
        if len(set(y)) < 2:
            raise ValueError('Insufficient response support')
        return LogisticRegression(C=.2, max_iter=600, random_state=737).fit(features, y, sample_weight=w)
    return head(x), head(m)


def conditional(prior, x, baseline, heads, noise):
    logits = heads[0].decision_function(x)
    expected = heads[1].predict_proba(baseline[None,:])[0, 1]
    # A single response has the same marginal whichever reference we decode.
    lo, hi = -60.-float(logits.max()), 60.-float(logits.min())
    for _ in range(48):
        m = (lo+hi)/2
        if prior @ expit(logits+m) < expected:
            lo = m
        else:
            hi = m
    clean = expit(logits+(lo+hi)/2)
    noisy = .75*clean + .25*noise
    mass = .75*expected + .25*noise
    post = np.stack((prior*(1-noisy)/(1-mass), prior*noisy/mass))
    np.testing.assert_allclose(post.sum(axis=1), 1., atol=1e-9)
    return post, mass
