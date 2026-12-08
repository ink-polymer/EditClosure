"""Resolve short replies against a latent clause of the preceding public agent turn."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer

from . import edit_closure_frames_native as native
from . import edit_closure_frames_public_memory as memory
from . import edit_closure_frames_repair as repair
from . import edit_closure_frames_switch_channel as channel

META = {'id', 'read', 'write', 'ref', 'ref_anaphora', 'impl_anaphora', 'frame', 'frame_id', 'active_frame'}


def clauses(previous, slots, alias, forms):
    packets = [('unresolved', {})]
    if previous is None or previous['author'] != 'wizard':
        return packets
    for act in previous['labels']['acts']:
        args = [a for a in act['args'] if a['key'] in slots and a['key'] not in META
                and type(a.get('val')) in (str, float, int, bool)]
        if not args:
            continue
        raw = native.arguments([{'name': act['name'], 'args': args}], writes_only=False)
        statement = {s: v for s, v in forms.fields(repair.normalize(raw, alias)).items() if s in slots and v}
        item = act['name'], statement
        if statement and item not in packets:
            packets.append(item)
    return packets


def signature(tokens, patterns):
    return sum(1 << j for j, pattern in enumerate(patterns) if not pattern.isdisjoint(tokens))


@dataclass
class Field:
    patterns: list
    lookup: dict
    noise: np.ndarray

    def column(self, value):
        return self.lookup.get(signature(value,self.patterns), self.lookup[0])


def fields(pub, packets, local, imputer, vocabulary):
    supported = defaultdict(list)
    for q in pub.menu:
        supported[q[1]].append(q)
    out = {}
    for s, qs in supported.items():
        patterns = [frozenset(p.get(s, ())) for _, p in packets]
        if not any(patterns):
            continue
        candidates = [memory.candidate(pub,q,*local) for q in qs]
        alphabet = set(vocabulary.get(s, ((),)))
        masks = {signature(v,patterns) for v in alphabet}
        masks.update(signature(v,patterns) for vs,_ in candidates for v in vs[:-1])
        masks.update(signature((t,),patterns) for pat in patterns for t in pat)
        masks.update(signature(pat,patterns) for pat in patterns)
        order = sorted(masks | {0})
        lookup = {m:i for i,m in enumerate(order)}
        field = Field(patterns, lookup, np.zeros(len(order)))
        for v in alphabet:
            field.noise[field.column(v)] += 1/len(alphabet)
        probs = {}
        xs = [r for _, rows in candidates for r in rows]
        logits = imputer.vectorizer.transform(xs) @ imputer.weights
        pos = 0
        for q,(vs, rows) in zip(qs,candidates,strict=True):
            pr = softmax(logits[pos:pos+len(rows)])
            pos += len(rows)
            mass = np.zeros(len(order))
            for v,a in zip(vs[:-1],pr[:-1],strict=True):
                mass[field.column(v)] += a
            missing = mass == 0
            missing[lookup[0]] = True
            mass[missing] += pr[-1]/missing.sum()
            probs[q[0]] = mass
        # Each column gives the single event that the returned value agrees
        # with a clause. Shared terms use the same random historical value.
        bits = np.array([[bool(m & (1 << j)) for j in range(len(packets))] for m in order])
        out[s] = field,probs,bits
    return out


@dataclass
class Design:
    ids: list
    packets: list
    base: list
    constants: np.ndarray
    factors: list
    rows: list
    hit: np.ndarray
    which: list
    fields: dict
    start: int
    action: str


def design(pub, i, ids, prior, start, packets, summaries):
    link = pub.links[i]
    base, constants, factors, rows, rates, which = [], [], [], [], [], []
    for f,p in zip(ids, prior, strict=True):
        for j,(kind,claims) in enumerate(packets):
            row=len(base)
            schema = {s for s in claims if f in summaries[s][1]}
            covers = sum(not set(link.cues.get(s,())).isdisjoint(vs) for s,vs in claims.items())
            x = {'unresolved':j==0,'null':f==0,'link':link.action,'clause':kind,'reply':link.action+'/'+kind,
                 'fraction_available':len(schema)/max(1,len(claims)), 'size':np.log1p(len(claims)),
                 'current_support':covers, 'first':j==1, 'last':j>0 and j==len(packets)-1,
                 'source_age':1/(1+pub.key[1]-pub.created.get(f,-1000)), 'is_latest':f==ids[-1]}
            base.append({**x,**{link.action+'/'+k:v for k,v in x.items()}})
            constants.append(np.log(max(float(p),1e-12)))
            for s in sorted(schema):
                _,history,bits=summaries[s]
                features={'match':1.,'field':s,'act':kind,'link':link.action,
                          'pair':link.action+'/'+kind,'field_pair':s+'/'+link.action,
                          'cued':bool(link.cues.get(s)),'alternative_clauses':len(packets)>2}
                factors.append(features)
                rows.append(row)
                rates.append(float(np.clip(history[f] @ bits[:,j],0,1)))
                which.append((f,s,j))
    return Design(ids,packets,base,np.asarray(constants),factors,rows,np.asarray(rates),which,summaries,start,link.action)


def after_read(d, q, value):
    rates = d.hit.copy()
    if q[1] not in d.fields:
        return rates
    field, hist, bits = d.fields[q[1]]
    col = field.column(value)
    raw=hist[q[0]]
    posterior = .25*field.noise[col]*raw
    posterior[col] += .75*raw[col]
    if posterior.sum():
        cond = posterior @ bits / posterior.sum()
        for i,(f,s,j) in enumerate(d.which):
            if (f,s)==q:
                rates[i] = np.clip(cond[j],0,1)
    return rates


class Objective:
    def __init__(self, examples, bx, fx):
        base, xs, offsets, target_rows, targets, groups, h, rows, fixed, weights = [],[],[],[],[],[],[],[],[],[]
        for d,q,report,target,w in examples:
            offset=len(base)
            offsets.append(offset)
            targets.append(len(target_rows))
            width=len(d.packets)
            a=offset+d.ids.index(target)*width
            target_rows.extend(range(a,a+width))
            groups.append(len(d.base))
            base.extend(d.base)
            fixed.extend(d.constants)
            xs.extend(d.factors)
            rows.extend(offset+v for v in d.rows)
            h.extend(d.hit if q is None else after_read(d,q,report))
            weights.append(w)
        self.b = bx.transform(base)
        self.x = fx.transform(xs)
        self.fixed = np.asarray(fixed)
        self.h,self.rows = np.array(h),np.array(rows,dtype=int)
        self.offsets,self.sizes=np.array(offsets),np.array(groups)
        self.trows,self.targets=np.asarray(target_rows),np.asarray(targets)
        self.widths=np.diff(np.r_[self.targets,len(target_rows)])
        self.weights=np.asarray(weights)

    @staticmethod
    def norm(scores, offsets, sizes):
        mx=np.maximum.reduceat(scores,offsets)
        shift=np.exp(scores-np.repeat(mx,sizes))
        sums=np.add.reduceat(shift,offsets)
        return mx+np.log(sums),shift/np.repeat(sums,sizes)

    def loss(self,w):
        n=self.b.shape[1]
        ef=np.exp(self.x @ w[n:])
        z=1-self.h+self.h*ef
        log_score=self.fixed + self.b @ w[:n] + np.bincount(self.rows,weights=np.log(z),minlength=len(self.fixed))
        total,p=self.norm(log_score,self.offsets,self.sizes)
        label,pt=self.norm(log_score[self.trows],self.targets,self.widths)
        p[self.trows]-=pt
        p*=np.repeat(self.weights,self.sizes)
        grad=np.r_[self.b.T @ p,self.x.T @ (p[self.rows]*self.h*ef/z)]
        return (total-label) @ self.weights + w @ w, grad+2*w


@dataclass
class Model:
    base: object
    factor: object
    coef: np.ndarray


def fit(examples):
    b=DictVectorizer().fit(row for d,*_ in examples for row in d.base)
    f=DictVectorizer().fit(row for d,*_ in examples for row in d.factors)
    obj=Objective(examples,b,f)
    w=np.zeros(obj.b.shape[1]+obj.x.shape[1])
    opt=minimize(obj.loss,w,jac=True,method='L-BFGS-B', bounds=[(-8,8)]*len(w),
                 options={'maxiter':500,'ftol':1e-11})
    if not opt.success:
        raise ValueError(opt.message)
    return Model(b,f,opt.x)


def probes(d, model):
    n=len(model.base.vocabulary_)
    base=d.constants+model.base.transform(d.base) @ model.coef[:n]
    ef=np.exp(model.factor.transform(d.factors) @ model.coef[n:]) if d.factors else np.array([])
    z=1-d.hit+d.hit*ef
    scores=(base+np.bincount(np.asarray(d.rows,dtype=int),weights=np.log(z),minlength=len(base))).reshape(len(d.ids),-1)
    joint=softmax(scores.ravel()).reshape(scores.shape)
    prior=joint.sum(axis=1)
    cond=softmax(scores,axis=1)
    by_address=defaultdict(list)
    for (f,s,j),u,norm in zip(d.which,ef,z,strict=True):
        by_address[f,s].append((j,u,norm))
    result={}
    for s,(field,h,bits) in d.fields.items():
        for f,dist in h.items():
            mix = np.ones(len(dist))
            for j,u,norm in by_address[f,s]:
                mix += cond[d.ids.index(f),j]*((1+(u-1)*bits[:,j])/norm-1)
            own = dist*mix
            args=channel.decision(field,d.ids,prior,f,d.start,dist,own)
            result[f,s]=channel.Probe(field,d.ids,*args,{'value':args[-1], 'field':s,
                 'can_change':bool(args[2].any()),'checks_start':f==d.start,
                 'distance':float(np.abs(own-dist).sum()/2),'act':d.action,
                 'tested_prior':float(prior[d.ids.index(f)])})
    return prior,result
