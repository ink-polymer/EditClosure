"""Predict the distribution of a paid field under each possible source binding."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import softmax

from . import edit_closure_frames_switch_channel as original


def matching_rows(field, tokens):
    return np.array([bool(v and not tokens.isdisjoint(v)) for v in field.values], dtype=float)


@dataclass
class FieldDesign:
    field: object
    historical: np.ndarray
    resident: np.ndarray
    named: np.ndarray
    match: np.ndarray


def field_design(pub, rebuilt, ids, slot, field, histories, cues):
    unknown = np.zeros(len(field.values))
    unknown[field.column(())] = 1.
    historical = np.stack([histories.get((f,slot),unknown) for f in ids])
    resident = np.zeros_like(historical)
    for i,f in enumerate(ids):
        value = rebuilt.bank.get(f,{}).get(slot,())
        if value:
            resident[i,field.column(value)] = 1.
    named = np.array([[v is None,v==(),row['visible'],row['previous'],row['mentions'],row['recent'],
                       row['state_choice'],row['fraction_same_value']] for v,row in zip(field.values,field.rows)])
    match = matching_rows(field,set(cues))
    return FieldDesign(field,historical,resident,named,match)


def features(d, ids, tested, start, parents, action):
    n, v = d.historical.shape
    col = ids.index(tested)
    same = np.arange(n)==col
    relatives = np.array([[f>0 and (parents.get(f)==tested or parents.get(tested)==f),
                           f>0 and f!=tested and bool(parents.get(f)) and parents.get(f)==parents.get(tested),
                           f>0 and f<tested,f==start,f==0] for f in ids],dtype=float)
    value = np.column_stack((d.named,d.match,d.resident[col],d.historical[col]))
    # The first block also calibrates the observed field when the referent is
    # elsewhere. Other blocks let different uninspected frames disagree.
    common = np.broadcast_to(value,(n,v,value.shape[1]))
    own = same[:,None,None]*common
    link = relatives[:,None,:,None]*value[None,:,None,:]
    profile = np.stack((d.resident,d.historical,
                        d.historical*d.historical[col],d.resident*d.match,
                        d.historical*d.match,d.resident*same[:,None],
                        d.historical*same[:,None]),axis=-1)
    local = np.concatenate((own,profile),axis=-1)
    return np.concatenate((common,local,link.reshape(n,v,-1),
                           *[local*(action==a) for a in ('affirm','negate','inform','request')]),axis=-1)


class CorpusLoss:
    """Vectorized proper source loss under the registered replacement channel."""
    def __init__(self, samples):
        matrices,logh,noise,priors,targets,facts,weights,row_id,ybin,weight_v=[],[],[],[],[],[],[],[],[],[]
        starts,offset,voff=[],0,0
        for x,h,p,nu,y,c,w in samples:
            n,v=x.shape[:2]
            matrices.append(x.reshape(n*v,-1))
            logh.extend(np.tile(np.log(np.maximum(h,1e-15)),n))
            noise.extend(np.tile(nu,n))
            priors.extend(np.repeat(p,v))
            targets.extend(np.repeat(np.arange(n)==y,v))
            facts.append(offset+y*v+c)
            weights.append(w)
            starts.extend(offset+np.arange(n)*v)
            row_id.extend(np.repeat(np.arange(len(starts)-n,len(starts)),v))
            ybin.extend(np.tile(np.arange(voff,voff+v),n))
            wv=w*.25*nu
            wv[c]+=w*.75
            weight_v.extend(wv)
            voff+=v
            offset+=n*v
        self.x=csr_matrix(np.vstack(matrices))
        self.logh,self.noise,self.p,self.target=map(np.asarray,(logh,noise,priors,targets))
        self.weights,self.weight_v=np.array(weights),np.array(weight_v)
        self.starts,self.row,self.ybin,self.facts=map(np.asarray,(starts,row_id,ybin,facts))

    def loss(self,w):
        u=self.logh+self.x@w
        un=np.exp(u-np.maximum.reduceat(u,self.starts)[self.row])
        h=un/np.add.reduceat(un,self.starts)[self.row]
        cond=.75*h+.25*self.noise
        mass=np.bincount(self.ybin,weights=self.p*cond)
        true=cond[self.target]
        value=self.weight_v@(np.log(mass)-np.log(true))-.25*self.weights@np.log(h[self.facts])
        post=self.p*cond/mass[self.ybin]
        grad=self.weight_v[self.ybin]*(post-self.target)*(.75*h/cond)
        grad[self.facts]-=.25*self.weights
        grad-=h*np.add.reduceat(grad,self.starts)[self.row]
        return value+w@w,self.x.T@grad+2*w


def train(samples):
    obj=CorpusLoss(samples)
    opt=minimize(obj.loss,np.zeros(obj.x.shape[1]),jac=True,method='L-BFGS-B',
                 bounds=[(-8.,8.)]*obj.x.shape[1],options={'ftol':1e-11,'maxiter':500})
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x


def predict(x,h,coef):
    return softmax(np.log(np.maximum(h,1e-15))[None,:]+x@coef,axis=1)


def decision(field,ids,prior,tested,start,hypotheses,pool_others=False):
    prior=np.asarray(prior)
    pure=hypotheses
    col,inc=ids.index(tested),ids.index(start)
    if pool_others:
        mask=np.arange(len(ids))!=col
        weights=prior[mask]
        if weights.sum()>0:
            pure=hypotheses.copy()
            pure[mask]=np.average(hypotheses[mask],axis=0,weights=weights)
    likelihood=.75*pure+.25*field.noise
    joint=likelihood.T*prior
    mass=joint.sum(axis=1)
    posterior=np.divide(joint,mass[:,None],out=np.tile(prior,(len(mass),1)),where=mass[:,None]>0)
    winner=1+posterior[:,1:].argmax(axis=1)
    delta=posterior[np.arange(len(mass)),winner]-posterior[:,inc]
    allowed=(delta>.25)&(prior[winner]-prior[inc]<=.25)&(winner!=inc)
    chosen=np.where(allowed,winner,inc)
    gain=np.where(allowed,posterior[np.arange(len(mass)),winner]-(posterior[:,inc] if start else 0.),0.)
    value=float(mass@gain)
    return original.Probe(field,ids,posterior,np.asarray(ids)[chosen],np.where(allowed,delta,0.),mass,value,
                          {'can_change':bool(allowed.any()),'value':value,'tests_start':tested==start})
