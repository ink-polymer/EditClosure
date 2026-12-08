"""Source-supervised association fitting with fixed clean-field and latent-state margins."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import edit_closure_frames_contrast_returns as source


def design(d):
    """Per-source and active-state evidence, crossed with the observed return."""
    rows=[]
    for a in (0,1):
        block=[]
        for z in d.rows:
            own=z['source_owner'];inc=z['source_inc']
            shared=z['shared_origin'];match=z['source_hit'];other=z['source_other']
            row=[own,inc,shared,z['source_null'],match,other,z['captured_other'],z['source_primary_capture'],
                 own*z['owner_hit'], own*z['owner_other'],own*z['owner_capture_other'],own*z['owner_known'],
                 own*z['owner_age'],inc*z['owner_hit'],inc*z['owner_other'],inc*match,inc*other,
                 match*z['similarity'],other*z['similarity'],z['source_known'],own*z['explicit'],inc*z['explicit'],
                 own*(z['act']=='switch_frame'),inc*(z['act']=='switch_frame'),own*(z['act']=='request_compare'),
                 inc*(z['act']=='request_compare'),a*own,a*inc,a*match,a*other]
            block.append(row)
        rows.extend(block)
    x=np.asarray(rows,dtype=float)
    return x


@dataclass
class Case:
    x:np.ndarray
    row_mass:np.ndarray
    marginal:np.ndarray
    noise:np.ndarray
    kernel:np.ndarray

    def project(self,w):
        n=len(self.row_mass)//2
        base=np.log(np.maximum(self.kernel,1e-100))
        tilt=self.x @ w.reshape(self.x.shape[1],2)
        k=softmax(base+np.column_stack((np.zeros(len(base)),tilt)),axis=1)
        clean=source.job.model.project(k,self.row_mass,self.marginal).T.reshape(3,2,n)
        joint=.75*clean+.25*self.noise[:,None,None]*self.row_mass.reshape(2,n)
        return clean,joint


def instance(d,prior,original,additional):
    marginal,alt=additional;active,first,_=original
    k=np.stack(((1-first)*(1-alt),first,(1-first)*alt)).reshape(3,-1).T
    r=(np.stack((1-active,active))*prior).reshape(-1)
    return Case(design(d),r,marginal,d.noise,k)


class Batch:
    def __init__(self,entries,columns):
        self.columns=np.asarray(columns)
        n=len(entries);v=max(len(c.row_mass) for c,*_ in entries)
        dim=entries[0][0].x.shape[-1];m=len(columns)
        self.x=np.zeros((n,v,dim)); self.r=np.zeros((n,v));self.truth=np.zeros((n,v))
        self.base=np.zeros((n,v,m));self.target=np.zeros((n,m));self.nu=np.zeros((n,m))
        self.observation=np.zeros((n,m));self.weights=np.zeros(n)
        for i,(c,b,src,weight) in enumerate(entries):
            v=len(c.row_mass);self.x[i,:v]=c.x;self.r[i,:v]=c.row_mass
            self.base[i,:v]=np.log(np.maximum(c.kernel[:,self.columns],1e-100))
            self.truth[i,[src,src+v//2]]=1
            self.nu[i]=c.noise[self.columns];self.target[i]=c.marginal[self.columns]
            self.observation[i]=.25*self.nu[i]+.75*(self.columns==b)
            self.weights[i]=weight
        self.source_prior=(self.r*self.truth).sum(axis=1)
        assert np.all(self.source_prior>0) and np.all(self.target>0)
        self.label=self.truth*self.r

    def loss(self,w):
        w=w.reshape(self.x.shape[-1],2)
        tilt=self.x@w
        scores=self.base+np.concatenate((np.zeros_like(tilt[:,:,:1]),tilt),axis=2)[:,:,self.columns]
        prob=softmax(scores,axis=2)
        # Proportional fitting of the per-case report margin, normalizing each latent row.
        for _ in range(1500):
            marg=np.einsum('nv,nvb->nb',self.r,prob)
            if np.max(np.abs(marg-self.target))<5e-12:break
            prob*= (self.target/marg)[:,None,:]
            prob/=prob.sum(axis=2,keepdims=True)
        else:raise ArithmeticError('Associative return fit failed to recover the required margins')
        predicted=.75*np.einsum('nv,nvb->nb',self.label,prob)+.25*self.nu*self.source_prior[:,None]
        observed_marginal=.75*self.target+.25*self.nu
        value=-np.sum(self.weights[:,None]*self.observation*np.log(predicted/observed_marginal))
        d_joint=-.75*(self.weights[:,None]*self.observation/predicted)[:,None,:]*self.truth[:,:,None]
        def projected_gradient(g):
            return self.r[:,:,None]*prob*(g-(prob*g).sum(axis=-1,keepdims=True))
        gradient=projected_gradient(d_joint)
        # Implicit derivative through the report-marginal constraint. Fix the
        # first column potential to zero to remove the constant gauge.
        small=prob[:,:,1:]
        mat=-np.einsum('nv,nvb,nvc->nbc',self.r,small,small)
        diag=np.arange(len(self.columns)-1)
        mat[:,diag,diag]+=marg[:,1:]
        off=np.linalg.solve(mat,gradient[:,:,1:].sum(axis=1)[:,:,None])[:,:,0]
        correction=np.concatenate((np.zeros_like(off[:,:1]),off),axis=1)
        gradient-=projected_gradient(correction[:,None,:])
        grads=np.zeros_like(w)
        grads[:,self.columns[1:]-1]=np.einsum('nvd,nvb->db',self.x,gradient[:,:,1:])
        return value,grads.ravel()


def fit(examples):
    groups={}
    for case,b,j,w in examples:
        cols=tuple(np.flatnonzero(case.marginal>0))
        groups.setdefault(cols,[]).append((case,b,j,w))
    batches=[Batch(rows,cols) for cols,rows in groups.items()]
    def objective(w):
        loss=2*w@w;g=4*w
        for batch in batches:
            l,update=batch.loss(w);loss+=l;g+=update
        return loss,g
    start=np.zeros(examples[0][0].x.shape[1]*2)
    initial=objective(start)[0]
    opt=minimize(objective,start,jac=True,method='L-BFGS-B',options={'ftol':1e-11,'maxiter':250})
    if not opt.success:raise ArithmeticError(opt.message)
    return opt.x,dict(n=len(examples),initial=float(initial),final=float(opt.fun),iterations=int(opt.nit))
