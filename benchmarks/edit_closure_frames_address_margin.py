"""Source-supervised binary response laws with a calibrated, source-blind field marginal."""
from dataclasses import dataclass, replace
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import edit_closure_frames_contrastive_address as common


def all_fields(pub,local,infos,anchor):
    by_slot=defaultdict(list)
    for q in pub.menu:
        by_slot[q[1]].append(q)
    tests=[]
    for cells in by_slot.values():
        # Holding the property fixed eliminates the within-owner field pruning.
        # Retain all legal owners of this property and the original public shadows.
        probe=replace(pub,menu=tuple(cells))
        options,n=common.address_tests(probe,local,infos,anchor)
        assert n==len({t.q for t in options})
        tests.extend(options)
    return tests


def field_features(t):
    return t.features


def opportunity(p, priors, target, incumbent, clean_mass, noise):
    """Sharp feasibility of any noisy MAP crossing at a specified clean report marginal."""
    p=np.asarray(p,dtype=float)
    t,c=target,incumbent
    if t==c or min(p[t],p[c])<=0 or any(pr[t]-pr[c]>.25 for pr in priors):
        return False
    clean_t=min(p[t],clean_mass)
    joint_t=.75*clean_t+.25*noise*p[t]
    caps=np.minimum(p,(joint_t-.25*noise*p)/.75)
    others=np.ones(len(p),dtype=bool)
    others[[t,c]]=False
    if np.any(caps[np.arange(len(p))!=t]<-1e-14):
        return False
    clean_c=max(0.,clean_mass-clean_t-sum(caps[others]))
    mass=.75*clean_mass+.25*noise
    return bool(clean_c<=caps[c]+1e-14 and clean_t/p[t]>clean_c/p[c]
                and joint_t-.75*clean_c-.25*noise*p[c]>.25*mass)


def intercepts(scores, priors, starts, groups, m):
    # Unique per-example intercept. Bracket the root using monotone sigmoid.
    lo=logit(m)-np.maximum.reduceat(scores,starts)
    hi=logit(m)-np.minimum.reduceat(scores,starts)
    for _ in range(45):
        b=(lo+hi)/2
        pred=np.add.reduceat(priors*expit(scores+b[groups]),starts)
        small=pred<m
        lo,hi=np.where(small,b,lo),np.where(small,hi,b)
    return expit(scores+((lo+hi)/2)[groups])


class ConditionalObjective:
    def __init__(self, examples, vec, mass):
        rows=[];self.p=[];lengths=[];truth=[];nu=[];hit=[]
        for t,ids,p,y,clean,noise in examples:
            truth.append(len(rows)+ids.index(y))
            rows.extend(common.source_features(t,f) for f in ids)
            self.p.extend(p);lengths.append(len(p));nu.append(noise);hit.append(clean)
        self.x=vec.transform(rows)
        self.p=np.asarray(self.p);self.m=np.array(mass);self.nu=np.array(nu)
        self.y=np.array(truth);self.starts=np.r_[0,np.cumsum(lengths)[:-1]]
        self.groups=np.repeat(np.arange(len(lengths)),lengths)
        self.observed=.75*np.asarray(hit)+.25*self.nu

    def __call__(self,w):
        l=intercepts(self.x@w,self.p,self.starts,self.groups,self.m)
        g=.75*l[self.y]+.25*self.nu
        m=.75*self.m+.25*self.nu
        a=self.observed
        value=-a*np.log(g/m)-(1-a)*np.log((1-g)/(1-m))
        slope=l*(1-l)
        d=.75*((1-a)/(1-g)-a/g)*slope[self.y]
        influence=self.p*slope
        total=np.add.reduceat(influence,self.starts)
        deriv=-influence*(d/total)[self.groups]
        deriv[self.y]+=d
        return float(value.sum()+2*w@w),self.x.T@deriv+4*w


@dataclass
class Head:
    marginal_vector: object
    marginal: object
    vec: object
    weight: object

    def batch(self,tests,ids,ps):
        m=self.marginal.predict_proba(self.marginal_vector.transform([field_features(t) for t in tests]))[:,1]
        lengths=[len(z) for z in ids];starts=np.r_[0,np.cumsum(lengths)[:-1]]
        groups=np.repeat(np.arange(len(tests)),lengths)
        rows=[common.source_features(t,f) for t,domain in zip(tests,ids,strict=True) for f in domain]
        flat=self.vec.transform(rows)@self.weight
        p=np.concatenate(ps);law=intercepts(flat,p,starts,groups,m)
        np.testing.assert_allclose(np.add.reduceat(p*law,starts),m,atol=2e-12,rtol=0)
        return m,np.split(law,starts[1:])


def fit(examples):
    v=DictVectorizer();features=v.fit_transform([field_features(z[0]) for z in examples])
    marginal=LogisticRegression(C=1.,max_iter=800,tol=1e-8,random_state=737).fit(features,[z[4] for z in examples])
    mass=marginal.predict_proba(features)[:,1]
    vec=DictVectorizer()
    vec.fit(common.source_features(t,f) for t,ids,*_ in examples for f in ids)
    obj=ConditionalObjective(examples,vec,mass);empty=np.zeros(len(vec.feature_names_))
    opt=minimize(obj,empty,method='L-BFGS-B',jac=True,options={'maxiter':400,'ftol':1e-12,'gtol':1e-7})
    if not opt.success:raise RuntimeError(opt.message)
    return Head(v,marginal,vec,opt.x),dict(start=obj(empty)[0],end=float(opt.fun),max_grad=float(max(abs(opt.jac))))
