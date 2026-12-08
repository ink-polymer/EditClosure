"""Source-conditional likelihoods for individual reports within each coarse observation bin."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import edit_closure_frames_incumbent_conflict as typed

ROLES = ('target','incumbent','other')


def menus(rec, priors):
    pub, past, truth = rec[0].original[0]
    assert past is truth is None
    pool = typed.build(rec,priors)
    legal = set(pub.menu)
    for i, link in enumerate(pub.links):
        info = priors[pub.key,i]; incumbent = info['start']
        if not incumbent: continue
        for slot,(predicate,kind) in sorted(typed.descriptions(pub,link).items()):
            field=typed.Check(slot,predicate)
            for target in pub.frames:
                q=(target,slot)
                if target==incumbent or q not in legal:continue
                props=dict(slot=slot,act=link.action,reason=kind,read_target=True,
                    origin='candidate_confirmation',both_menus=False,
                    inc_public=field.column(pub.bank.get(incumbent,{}).get(slot,())),
                    target_public=field.column(pub.bank.get(target,{}).get(slot,())),
                    explicit=kind=='explicit',target_age=1/(pub.key[1]-pub.created[target]),
                    inc_age=1/(pub.key[1]-pub.created[incumbent]),similarity=float(pub.similarity.get(target,0.)))
                pool.setdefault(q,[]).append(typed.channels.Question(i,target,incumbent,q,field,props))
    return pool


@dataclass
class Catalog:
    values: tuple
    coarse: object

    @cached_property
    def index(self):
        return {v:i for i,v in enumerate(self.values)}

    def column(self, reported):
        j=self.index.get(reported)
        return j if j is not None else len(self.values)+self.coarse.column(reported)

    @cached_property
    def bins(self):
        return np.array([self.coarse.column(v) for v in self.values]+[0,1,2])


@dataclass
class Features:
    field: Catalog
    x: np.ndarray
    noise: np.ndarray
    log_base: np.ndarray


def features(pub, writes, t, alphabet, freq):
    q=t.q; owner,slot=q
    present={f:tuple(pub.bank.get(f,{}).get(slot,())) for f in pub.frames}
    last={}
    for e in writes.get(slot,()):
        assert e.turn<pub.key[1]
        if e.destination in present and e.value:
            last[e.destination]=tuple(e.value)
    known=set(present.values())|set(last.values())|{(),tuple(pub.recent.get(slot,()))}
    known.update((v,) for v in t.witness.predicate.tokens)
    vals=tuple(sorted(set(alphabet)|known))
    field=Catalog(vals,t.witness)
    masses=Counter(present.values())
    noise=np.r_[[int(v in alphabet)/len(alphabet) for v in vals],np.zeros(3)]
    report_counts=freq.get(slot,{})
    offset=np.log([report_counts.get(v,0.)+.5 for v in vals]+[.5]*3)
    wanted=[typed.normalized(slot,v) for v in t.witness.predicate.tokens]
    numbers=[v for v in wanted if isinstance(v,float)] or [n for _,k,n in t.witness.predicate.tests if k=='number']
    xs=[]
    for v in vals:
        named=bool(v)
        num=[typed.normalized(slot,token) for token in v] if numbers else []
        numeric=bool(num and all(isinstance(z,float) for z in num))
        other_count=masses[v]-int(v==present.get(t.incumbent))-int(v==present.get(t.target))
        xs.append([1.,False,not named,named and v==present.get(owner),named and v==last.get(owner),
                   named and v==present.get(t.target),named and v==present.get(t.incumbent),
                   named and v==last.get(t.target),named and v==last.get(t.incumbent),
                   named and masses[v]==1,named and other_count>0,
                   named and v==pub.recent.get(slot),numeric and max(num)<min(numbers),numeric and min(num)>max(numbers),
                   t.features.get('reason')=='explicit' and named and v==last.get(owner)])
    x=np.array(xs+[[1.,True]+[False]*13]*3,dtype=float)
    # The role weight expresses the residual association conditioned on the
    # coarse result, so a feature constant within a bin has no effect.
    return Features(field,x,noise,offset)


def design(base, t, role):
    return np.column_stack((base,base*(role=='target'),base*(role=='incumbent'),
                            base*(t.q[0]==t.target),base*(t.q[0]==t.target and role=='target')))


def fit(samples):
    rows=[];offsets=[];targets=[];weights=[];start=0
    for f,t,truth,value,weight in samples:
        j=f.field.column(value);mask=np.flatnonzero(f.field.bins==f.field.bins[j])
        rows.append(design(f.x[mask],t,typed.channels.role(t,truth)))
        offsets.append(f.log_base[mask]);targets.append(start+int(np.searchsorted(mask,j)));start+=len(mask)
        weights.append(weight)
    x=np.vstack(rows);off=np.concatenate(offsets);sizes=list(map(len,rows))
    starts=np.r_[0,np.cumsum(sizes)[:-1]];groups=np.repeat(np.arange(len(rows)),sizes)
    y=np.asarray(targets);wt=np.asarray(weights);row_weights=wt[groups]
    def loss(w):
        logits=off+x@w; peaks=np.maximum.reduceat(logits,starts)
        e=np.exp(logits-peaks[groups]);sums=np.add.reduceat(e,starts)
        err=e/sums[groups];err[y]-=1
        return float(wt@(peaks+np.log(sums)-logits[y])+2*(w@w)), x.T@(row_weights*err)+4*w
    opt=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'maxiter':350})
    if not opt.success:raise ArithmeticError(opt.message)
    return opt.x,dict(start=loss(np.zeros(x.shape[1]))[0],final=float(opt.fun),grad=float(max(abs(opt.jac))))


def conditional(f,t,ids,coarse,w):
    bins=f.field.bins
    rows=[]
    for role in ROLES:
        raw=f.log_base+design(f.x,t,role)@w
        per=np.zeros_like(raw)
        for k in range(3):
            ix=bins==k;per[ix]=softmax(raw[ix])
        rows.append(per)
    roles=[ROLES.index(typed.channels.role(t,g)) for g in ids]
    return coarse[:,bins]*np.asarray(rows)[roles]


def decision(t,ids,priors,raw,field,law,noise,coarse_bins,concrete_count):
    p=priors[-1];g=ids.index(t.target);c=ids.index(t.incumbent)
    clean=p[:,None]*law
    noisy=.75*clean+.25*p[:,None]*noise
    mass=noisy.sum(axis=0);post=(noisy/mass).T
    gap=post[:,g]-post[:,c]
    before=max(float(v[g]-v[c]) for v in [raw,*priors])
    allowed=((coarse_bins==(1 if t.q[0]==t.target else 2)) &
             (post.argmax(axis=1)==g) & (gap>.25) & (law[g]>law[c]) &
             (np.arange(len(gap))<concrete_count) & (before<=.25))
    delta=np.where(allowed,gap,0.)
    probe=typed.channels.owner.run.prev.identity.binary.Probe(field,ids,post,np.where(allowed,t.target,t.incumbent),delta)
    return probe,dict(peak=float(max(delta)),links=int(allowed.any()),
        clean_gain=float((clean[g]-clean[c])[allowed].sum()),noise_gain=float(noise[allowed].sum()*(p[g]-p[c])),
        clean_licenses=float(clean[:,allowed].sum()),noise_licenses=float(noise[allowed].sum()))
