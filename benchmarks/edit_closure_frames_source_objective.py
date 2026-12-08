"""Fit within-bin report odds by the proper noisy posterior score of the annotated source."""
import numpy as np
from scipy.optimize import minimize

from . import edit_closure_frames_concrete_response as model


class SourceObjective:
    def __init__(self,examples,initial):
        designs=[]; offsets=[]; groups=[]; caps=[]; role_priors=[]; masks=[]; labels=[]; noise=[]
        self.initial=np.asarray(initial)
        for j,(f,t,value,truth,ids,prior,coarse,weight) in enumerate(examples):
            role=lambda i:model.ROLES.index(model.typed.channels.role(t,i))
            pi=np.bincount([role(i) for i in ids],weights=prior,minlength=3)
            law=np.stack([coarse[ids.index(t.target)],coarse[ids.index(t.incumbent)],
                          next((c for i,c in zip(ids,coarse,strict=True) if role(i)==2), coarse[0])],axis=1)
            n=len(f.field.bins);target=role(truth)
            designs.append(np.stack([model.design(f.x,t,r) for r in model.ROLES],axis=1))
            offsets.append(f.log_base);groups.append(3*j+f.field.bins);caps.append(law[f.field.bins])
            role_priors.append(np.tile(pi,(n,1)));masks.append(np.tile(np.eye(3)[target],(n,1)))
            w=.25*f.noise.copy();w[f.field.column(value)]+=.75
            labels.append(weight*w);noise.append(f.noise)
        self.x=np.ascontiguousarray(np.concatenate(designs));self.offset=np.concatenate(offsets)
        self.groups=np.concatenate(groups);self.cap=np.concatenate(caps)
        self.pi=np.concatenate(role_priors);self.mask=np.concatenate(masks)
        self.obs=np.concatenate(labels);self.nu=np.concatenate(noise)
        # Stable independent softmax per frame, coarse bin and candidate role.
        self.order=np.argsort(self.groups,kind='stable')
        self.inverse=np.argsort(self.order)
        sorted_g=self.groups[self.order];self.starts=np.r_[0,1+np.flatnonzero(np.diff(sorted_g))]
        self.xflat=self.x.reshape(-1,self.x.shape[-1])

    def objective(self,w):
        raw=(self.xflat@w).reshape(-1,3)+self.offset[:,None]
        ordered=raw[self.order]
        maxima=np.maximum.reduceat(ordered,self.starts,axis=0)
        e=np.exp(raw-maxima[self.groups]);sumexp=np.add.reduceat(e[self.order],self.starts,axis=0)
        local=e/sumexp[self.groups]
        clean=local*self.cap
        law=.75*clean+.25*self.nu[:,None]
        denom=(law*self.pi).sum(axis=1);true=(law*self.mask).sum(axis=1)
        # -log p_true is constant for the present optimization.
        loss=self.obs@(np.log(denom)-np.log(true))
        derivative=.75*self.obs[:,None]*(self.pi/denom[:,None]-self.mask/true[:,None])
        mean=np.add.reduceat((local*derivative)[self.order],self.starts,axis=0)
        grad=self.xflat.T@(clean*(derivative-mean[self.groups])).ravel()
        diff=w-self.initial
        return float(loss+2*diff@diff),grad+4*diff

    def fit(self):
        start,grad=self.objective(self.initial)
        direction=np.cos(np.arange(len(grad)));eps=1e-5
        numerical=(self.objective(self.initial+eps*direction)[0]-self.objective(self.initial-eps*direction)[0])/(2*eps)
        assert abs(numerical-grad@direction)<1e-6
        out=minimize(self.objective,self.initial,jac=True,method='L-BFGS-B',options={'ftol':1e-12,'maxiter':350})
        if not out.success:raise ArithmeticError(out.message)
        return out.x,dict(start=start,final=float(out.fun),gradient_residual=float(np.max(np.abs(out.jac))),
                          directional_gradient_error=float(abs(numerical-grad@direction)))
