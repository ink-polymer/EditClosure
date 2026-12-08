"""A closed comparison tuple and one report likelihood shared by all its positions."""
from dataclasses import dataclass
from itertools import permutations
import json
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax

from . import benchmark_edit_closure_frames_report_identity as identity

base=identity.base


@dataclass
class Group:
    positions: tuple
    ids: tuple
    seed: np.ndarray
    tuples: np.ndarray
    prior_features: np.ndarray
    log_base: np.ndarray
    remainder: np.ndarray
    gold: np.ndarray
    earlier: tuple
    q: tuple
    record: tuple

    def marginals(self, weights):
        many=np.atleast_2d(weights)
        out=many[:,-1,None,None]*self.remainder[None,:,:]
        for j in range(len(self.seed)):
            for k,w in enumerate(many):
                out[k,j]+=np.bincount(self.tuples[:,j],weights=w[:-1],minlength=len(self.ids))
        return out[0] if np.asarray(weights).ndim==1 else out


def first_mention(pub,f,text):
    hits=[]
    for values in pub.bank.get(f,{}).values():
        for atom in values:
            neg,v=json.loads(atom)
            if neg or not isinstance(v,str) or len(v)<3:
                continue
            where=re.search(r'(?<!\w)'+re.escape(v.casefold())+r'(?!\w)',text)
            if where:
                hits.append(where.start())
    return min(hits) if hits else -1


def order_sign(ranks,valid):
    n,d=ranks.shape
    value=np.zeros(n)
    count=np.zeros(n)
    for j in range(d):
        for k in range(j+1,d):
            use=valid[:,j]&valid[:,k]&(ranks[:,j]!=ranks[:,k])
            value+=np.sign(ranks[:,k]-ranks[:,j])*use
            count+=use
    return value/np.maximum(1,count)


def make_group(record,positions,previous):
    frame,q,_,_=record
    pub,_,turn=frame.original[0]
    ids=tuple(frame.original[2][1][2])
    start=tuple(frame.original[2][2][True][1][i] for i in positions)
    p=np.array([frame.ordering[1][i] for i in positions],float)
    p=np.maximum(p,1e-14)
    p/=p.sum(axis=1,keepdims=True)
    own_map=tuple(ids[i] for i in p.argmax(axis=1))
    nominated=[start,own_map]
    if previous:
        nominated.extend(v for v in previous if all(f in ids for f in v))
    arrangements={perm for proposed in nominated for perm in permutations(proposed)}
    proposals=[start,*sorted(arrangements-{start})]
    plans=np.array([[ids.index(f) for f in c] for c in proposals],dtype=int)
    n,d=plans.shape
    seed=plans[0].copy()
    row=np.arange(d)
    elem=p[row,plans]
    masses=elem.prod(axis=1)
    rest=max(0.,1.-masses.sum())
    residual=p.copy()
    for j in row:
        residual[j]-=np.bincount(plans[:,j],weights=masses,minlength=len(ids))
    residual=np.maximum(0.,residual)
    if rest>1e-12:
        residual/=residual.sum(axis=1,keepdims=True)
    else:
        # Float cancellation can obscure tail marginals when essentially the
        # entire independent product is in the finite menu.
        residual=np.divide(residual,residual.sum(axis=1,keepdims=True),out=p.copy(),
                           where=residual.sum(axis=1,keepdims=True)>1e-16)
    actual=np.asarray(ids)[plans]
    created=np.array([pub.created.get(f,-1) for f in ids])[plans]
    signs=order_sign(created,actual!=0)
    current=np.array([first_mention(pub,f,pub.text) for f in ids])[plans]
    prior_text=np.array([first_mention(pub,f,pub.previous_text) for f in ids])[plans]
    map_cols=p.argmax(axis=1)
    relative=np.arange(d)/max(d-1,1)-.5
    sim=np.array([pub.similarity.get(f,0.) for f in ids])[plans]
    features=[np.ones(n),np.ones(n)*np.log1p(d),np.mean(plans==seed,axis=1),
              np.all(plans==seed,axis=1),np.mean(plans==map_cols,axis=1),np.all(plans==map_cols,axis=1),
              signs,abs(signs),signs==1,signs==-1,signs*(d>2),np.mean(elem,axis=1),
              np.sum(np.log(elem),axis=1)/d, (sim*relative).sum(axis=1),
              order_sign(current,current>=0),order_sign(prior_text,prior_text>=0)]
    for nom in (previous or ((),())):
        if len(nom)==d:
            match=actual==np.asarray(nom)
            features.extend((match.mean(axis=1),match.all(axis=1)))
        else:
            features.extend((np.zeros(n),np.zeros(n)))
    x=np.stack(features,axis=1)
    xs=np.vstack((x,np.zeros((1,x.shape[1]))))
    # Zero-mass complement is never relevant to this model's output.
    log_base=np.log(np.maximum(np.r_[masses,rest],1e-300))
    labels=base.run.base.prev.native.target(turn,pub)[1]
    gold=np.asarray([ids.index(labels[i]) for i in positions])
    return Group(positions,ids,seed,plans,xs,log_base,residual,gold,previous,q,record)


def public_groups(records):
    """Only a previous public nomination can enter the next comparison menu."""
    by_dialogue={}
    cases=[]
    for record in sorted(records,key=lambda r:r[0].original[0][0].key):
        frame=record[0]
        pub=frame.original[0][0]
        groups={}
        for i,link in enumerate(pub.links):
            if link.action=='request_compare':
                sig=tuple(sorted((s,tuple(v)) for s,v in link.cues.items()))
                groups.setdefault(sig,[]).append(i)
        current={}
        for sig,indices in groups.items():
            if len(indices)<2:
                continue
            positions=tuple(indices)
            prev=by_dialogue.get((pub.key[0],sig,len(indices)))
            earlier=prev[1] if prev and prev[0]+2==pub.key[1] else ()
            g=make_group(record,positions,earlier)
            start=tuple(g.ids[i] for i in g.seed)
            individual=tuple(g.ids[frame.ordering[1][i].argmax()] for i in positions)
            current[sig,len(indices)]=(pub.key[1],(start,individual))
            cases.append(g)
        for (sig,n),v in current.items():
            by_dialogue[pub.key[0],sig,n]=v
    return cases


def class_index(g):
    found=np.flatnonzero((g.tuples==g.gold).all(axis=1))
    return int(found[0]) if len(found) else len(g.tuples)


def prior(g,coef):
    return softmax(g.log_base+g.prior_features@coef)


def fit_prior(groups):
    rows=[]
    for g in groups:
        if not all(g.gold):
            continue
        m=(g.tuples==g.gold).astype(float)
        observed=np.vstack((m,g.remainder[np.arange(len(g.gold)),g.gold]))
        rows.append((g,observed,class_index(g)))
    def objective(w):
        value=w@w; grad=2*w
        for g,observed,idx in rows:
            scores=g.log_base+g.prior_features@w
            pi=softmax(scores)
            mu=np.maximum(pi@observed,1e-300)
            value+=logsumexp(scores)-scores[idx]-np.mean(np.log(mu))
            delta=2*pi-pi*(observed/mu).mean(axis=1)
            delta[idx]-=1
            grad+=delta@g.prior_features
        return value,grad
    result=minimize(objective,np.zeros(groups[0].prior_features.shape[1]),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=400,ftol=1e-11))
    if not result.success:
        raise ValueError(result.message)
    return result.x


def read_features(g,q,imputer,vocab):
    frame,_,_,local=g.record
    pub=frame.original[0][0]
    field=identity.field_values(pub,q,local,imputer,vocab.get(q[1],{()}))
    owner,slot=q
    d=len(g.seed); n=len(g.tuples); v=len(field.values)
    columns=np.arange(v)
    guess=columns==field.guess
    codes=np.asarray(g.ids)[g.tuples]
    membership=codes==owner
    current=tuple(pub.links[g.positions[0]].cues.get(slot,()))
    cue=np.array([bool(val and set(val).intersection(current)) for val in field.values])
    selfval=columns==field.column(pub.bank[owner].get(slot,()))
    by_id=np.zeros((len(g.ids),v))
    for j,f in enumerate(g.ids):
        if f:
            by_id[j,field.column(pub.bank[f].get(slot,()))]=1.
    stored=by_id[g.tuples]
    named=np.array([bool(value) for value in field.values])
    common=np.stack([guess,selfval,named,cue,columns==field.index[None],
                     np.log1p(20*field.background)/3],axis=1)
    common_rows=np.broadcast_to(common,(n+1,*common.shape))
    # Ordered features change under permutations of the same sources. Each
    # plan supplies a SINGLE likelihood for the whole reported field.
    rel=np.linspace(1.,-1.,d)
    in_list=membership.any(axis=1)
    columns_by_plan=[np.broadcast_to(in_list[:,None],(n,v))*x for x in (guess,selfval,cue,named)]
    for weights in (rel,np.eye(d)[0],np.eye(d)[-1]):
        hit=membership@weights
        matches=np.einsum('ndv,d->nv',stored,weights)/max(1.,np.abs(weights).sum())
        columns_by_plan.extend([hit[:,None]*x for x in (guess,selfval,cue,named)])
        columns_by_plan.extend((matches,matches*cue,matches*named))
    descriptors=np.stack(columns_by_plan,axis=-1)
    table=np.concatenate([common_rows,np.concatenate([descriptors,np.zeros((1,v,descriptors.shape[2]))])],axis=2)
    return field,table


def fit_channel(groups,imputer,coef,vocab):
    samples=[]
    for g in groups:
        if not all(g.gold):
            continue
        field,x=read_features(g,g.q,imputer,vocab)
        actual=base.run.base.prev.native.read_log(g.record[0].original[0][1],g.q)
        samples.append((x,field.background,prior(g,coef),field.noise,class_index(g),field.column(actual),1.))
    return identity.pair.train(samples)


def pool_order(g,pi,clean):
    by_set={}
    for i,r in enumerate(g.tuples):
        by_set.setdefault(tuple(sorted(r)),[]).append(i)
    laws=clean.copy()
    for ix in by_set.values():
        laws[ix]=np.average(clean[ix],axis=0,weights=pi[ix])
    return laws


def decisions(g,pre,post):
    d=len(g.seed)
    marginal=g.seed.copy()
    for j,p in enumerate(post):
        marginal[j]=base.exp.field.move(pre[j],p,g.seed[j])[0]
    legal=((g.tuples==g.seed)|(g.tuples==marginal)).all(axis=1)
    score=(post[np.arange(d),g.tuples]*(g.tuples!=0)).sum(axis=1)
    closed=g.tuples[np.where(legal,score,-np.inf).argmax()]
    return closed,marginal


def probe(g,q,imputer,prior_head,channel_head,vocab):
    field,x=read_features(g,q,imputer,vocab)
    pi=prior(g,prior_head)
    pre=g.marginals(pi)
    law=identity.pair.predict(x,field.background,channel_head)
    out={}
    for name,clean in [('closed',law),('pooled',pool_order(g,pi,law))]:
        joint=(.75*clean+.25*field.noise).T*pi
        mass=joint.sum(axis=1)
        post=g.marginals(joint/mass[:,None])
        np.testing.assert_allclose(mass@post.reshape(len(mass),-1),pre.ravel(),atol=1e-10)
        act=[decisions(g,pre,p) for p in post]
        closed,ind=map(np.asarray,zip(*act))
        r=np.arange(len(mass))[:,None];j=np.arange(len(g.seed))
        gain=(post[r,j,closed]*(closed!=0)-post[r,j,g.seed]*(g.seed!=0)).sum(axis=1)
        out[name]=dict(post=post,mass=mass,action=closed,individual=ind,value=float(mass@gain))
    return field,pre,out
