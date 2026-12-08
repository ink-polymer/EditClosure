"""Posterior over reference, terminal-field predicate and three outcomes of one read."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import expit, softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import benchmark_frames_terminal_source as parent

run,job=parent.run,parent.job
base=parent.model


@dataclass(frozen=True)
class Contrast:
    primary: object
    other_value: tuple

    def column(self, value):
        if self.primary.column(value):
            return 1
        return 2 if self.other_value and self.other_value==value else 0


@lru_cache(maxsize=6000)
def alphabet_mass(field, alphabet):
    return tuple(np.bincount([field.column(v) for v in alphabet],minlength=3)/len(alphabet))


@dataclass
class Design:
    test: object
    field: Contrast
    background: np.ndarray
    noise: np.ndarray
    public: np.ndarray
    rows: list


def design_all(rec, tests, assets, priors):
    public, local, ledger=job.public(rec)
    k=run.prev.base.run.partition(public.key[0])
    result={}
    for q, group in tests.items():
        f,slot=q
        alpha=frozenset(assets[5].get(slot,{()}))
        table=run.prev.identity.field_values(public,q,local,assets[4][k][0],alpha)
        named={v for v in table.values if v is not None}
        w=ledger.at(f,slot,public.key[1]-1)
        owner=public.bank.get(f,{}).get(slot,())
        for t in group:
            prior=priors[public.key,t.i]
            # Prefer a distinct earlier write to this cell, followed by the resident
            # value, incumbent value, and alternative offers in frozen prior order.
            candidates=[w.value if w else (),owner,public.bank.get(prior['start'],{}).get(slot,())]
            for idx in np.argsort(-np.asarray(prior['p']),kind='stable'):
                candidates.append(public.bank.get(t.ids[idx],{}).get(slot,()))
            other=next((v for v in candidates if v and not t.predicate.column(v)),())
            field=Contrast(t.predicate,other)
            nu=np.array(alphabet_mass(field,alpha))
            support=np.array([True,True,bool(other)])
            # For the imputer's unnamed outcome, use the remaining reporting
            # alphabet. If it is empty, place unnamed mass in the residual bin.
            known_noise=np.bincount([field.column(v) for v in named if v in alpha],minlength=3)
            unknown=np.maximum(0.,len(alpha)*nu-known_noise)
            unknown=unknown/unknown.sum() if unknown.sum()>1e-9 else np.array([1.,0.,0.])
            bg=unknown*table.background[-1]
            for v,pr in zip(table.values[:-1],table.background[:-1],strict=True):
                bg[field.column(v)]+=pr
            bg=.995*bg+.005*support/support.sum()
            knowledge=[bank.get(slot,()) for bank in public.bank.values() if bank.get(slot,())]
            freq=Counter(field.column(v) for v in knowledge)
            age=public.key[1]-(w.turn if w else public.created[f])
            public_x=[]
            for b in range(3):
                public_x.append([b==0,b==1,b==2,b==field.column(owner) and bool(owner),
                    bool(w and b==field.column(w.value)),bool(w and b==field.column(w.value))/(1+age),
                    freq[b]/max(1,len(knowledge)),bool(public.recent.get(slot)) and b==field.column(public.recent[slot]),
                    b==1 and t.features[0]['explicit'],b==1 and t.features[0]['state_confidence'],
                    bool(w and w.writer!=f and b==field.column(w.value))])
            rows=[]
            for idx,g in enumerate(t.ids):
                cell=public.bank.get(g,{}).get(slot,())
                origin=ledger.at(g,slot,public.key[1]-1) if g else None
                x=dict(t.features[idx])
                x.update(source_other=bool(other and other==cell),owner_other=bool(other and other==owner),
                         captured_other=bool(origin and other==origin.value),owner_capture_other=bool(w and other==w.value),
                         source_primary_capture=bool(origin and t.predicate.column(origin.value)),
                         owner_primary_capture=bool(w and t.predicate.column(w.value)),
                         owner_age=1./(age+1),other_public_fraction=freq[2]/max(1,len(knowledge)),
                         log_odds_other=float(np.log((bg[2]+1e-8)/(bg[0]+1e-8))))
                rows.append(x)
            result[q,t.i]=Design(t,field,bg,nu,np.asarray(public_x,float),rows)
    return result


def conditional_features(row, active):
    x=dict(row)
    x['terminal_match']=int(active)
    for k in ('source_other','source_owner','captured_other','source_inc','owner_other','act','explicit'):
        x['terminal_'+k]=row[k] if active else 0
    return x


def fitting(public_examples, source_examples):
    # The label of a purchased cell is identical for every reference, but each
    # reference has its own predicate; weights sum to one per contributing frame.
    from scipy.optimize import minimize
    xs,offsets,ys,ws=zip(*public_examples,strict=True)
    x=np.stack(xs); offset=np.stack(offsets); y=np.asarray(ys); weights=np.asarray(ws)
    def objective(w):
        prob=softmax(offset+x@w,axis=1)
        chosen=prob[np.arange(len(y)),y]
        loss=-weights@np.log(chosen)+2*w@w
        prob[np.arange(len(y)),y]-=1.
        return loss,np.einsum('ib,ibk,i->k',prob,x,weights)+4*w
    fit=minimize(objective,np.zeros(x.shape[2]),jac=True,method='L-BFGS-B',options={'ftol':1e-13})
    if not fit.success:raise ArithmeticError(fit.message)
    rows,labels,mass=zip(*source_examples,strict=True)
    vec=DictVectorizer()
    reg=LogisticRegression(C=1.,solver='lbfgs',max_iter=600,tol=1e-9)
    reg.fit(vec.fit_transform(rows),labels,sample_weight=mass)
    return fit.x,vec,reg


def log_background(d):
    ans=np.full(3,-np.inf)
    pos=d.background>0
    ans[pos]=np.log(d.background[pos])
    return ans


def additional_estimates(designs,head):
    if not designs:return {}
    w,vec,reg=head
    keys=list(designs); rows=[f for key in keys for f in designs[key].rows]
    pred=np.stack([expit(reg.decision_function(vec.transform([conditional_features(f,a) for f in rows])))
                   for a in (0,1)])
    result={};offset=0
    for key in keys:
        d=designs[key];n=len(d.rows)
        extra=pred[:,offset:offset+n] if d.field.other_value else np.zeros((2,n))
        result[key]=(softmax(log_background(d)+d.public@w),extra)
        offset+=n
    return result


def law(d, prior, original_emission, additional, project=True):
    active,primary,_=original_emission
    marginal,alternative=additional
    k=np.stack(((1.-primary)*(1.-alternative),primary,(1.-primary)*alternative))
    a_prior=np.stack((1.-active,active))*prior
    if project:
        n=len(prior)
        clean=job.model.project(k.reshape(3,2*n).T,a_prior.reshape(-1),marginal).T.reshape(3,2,n)
    else:
        clean=k*a_prior
    joint=.75*clean+.25*d.noise[:,None,None]*a_prior
    return clean,joint


def posterior(d,prior,original,clean,joint,coarse=False):
    t=d.test;field=d.field;noise=d.noise
    if coarse:
        clean=np.stack((clean[0]+clean[2],clean[1]));joint=np.stack((joint[0]+joint[2],joint[1]))
        noise=np.array([noise[0]+noise[2],noise[1]])
        field=t.predicate
    rows=joint.sum(axis=1);mass=rows.sum(axis=1)
    post=np.divide(rows,mass[:,None],out=np.tile(prior,(len(mass),1)),where=mass[:,None]>0)
    winner=post.argmax(axis=1);idx=np.arange(len(winner));inc=t.inc
    gap=post[idx,winner]-post[:,inc]
    allow=(mass>0)&(gap>.25)&t.mask[winner]&(prior[winner]-prior[inc]<=.25)&(original[winner]-original[inc]<=.25)
    pred=np.where(allow,np.asarray(t.ids)[winner],t.ids[inc]);delta=np.where(allow,gap,0.)
    clean_src=clean.sum(axis=1)
    gain=float((clean_src[idx,winner]-clean_src[:,inc])[allow].sum())
    noise_gain=float((noise*(prior[winner]-prior[inc]))[allow].sum())
    assert abs(mass@delta-.75*gain-.25*noise_gain)<1e-10
    return run.prev.identity.binary.Probe(field,t.ids,post,pred,delta),joint,dict(
        slot=t.address[1],links=1,peak=float(delta.max()),clean_gain=gain,noise_gain=noise_gain,
        clean_licenses=float(clean_src[allow].sum()),noise_licenses=float(noise[allow].sum()))
