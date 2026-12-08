"""Fit source associations using noisy posterior prediction with fixed read marginals."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from experiments.io import atomic_binary,atomic_json,sha
from . import benchmark_frames_reply_evidence as engine

BASE=engine.ROOT
ROOT=BASE/'posterior'
FAMILY=engine.FAMILY+128


def sample_loss(w,sample):
    x,p,m,nu,y,z,weight=sample
    # Zero-prior classes contribute neither to gradients nor to MAP decisions.
    positive=p>0
    if not positive[y]:
        raise ValueError('Factual source has zero prior')
    y=int(np.count_nonzero(positive[:y]))
    p,x=p[positive],x[positive]
    logits=x@w
    J=engine.run.model.balance(p,m,logits)
    h=.75*J[y]+.25*nu*p[y]
    marginal=.75*m+.25*nu
    law=.25*nu.copy();law[z]+=.75
    value=-(law@np.log(h/marginal))
    # Differentiating the fixed row/column sum constraints removes the
    # row and column components of the score. The last column fixes the gauge.
    g=np.zeros_like(J)
    g[y]=-law*.75*J[y]/h
    row=g.sum(axis=1)
    conditional=J/p[:,None]
    matrix=np.diag(m)-J.T@conditional
    rhs=g.sum(axis=0)-conditional.T@row
    col=np.r_[np.linalg.solve(matrix[:-1,:-1],rhs[:-1]),0.]
    a=row/p-conditional@col
    residual=g-J*(a[:,None]+col[None,:])
    centered=logits-logits.mean(axis=0)
    residual*=np.abs(centered)<12.
    residual-=residual.mean(axis=0)
    grad=np.einsum('ij,ijk->k',residual,x)
    return value*weight,grad*weight


def verify_gradient():
    rng=np.random.default_rng(3861)
    for scale in (1.,12.):
        x=rng.normal(size=(7,4,11));p=rng.dirichlet(np.ones(7));m=rng.dirichlet(np.ones(4));nu=np.array([0.,.1,.4,.5])
        w=rng.normal(size=11)*scale
        row=(x,p,m,nu,1,2,.7);value,grad=sample_loss(w,row)
        for v in rng.normal(size=(8,len(w))):
            eps=1e-5/max(1.,np.linalg.norm(v))
            left=sample_loss(w-eps*v,row)[0];right=sample_loss(w+eps*v,row)[0]
            np.testing.assert_allclose(grad@v,(right-left)/(2*eps),rtol=2e-5,atol=2e-6)


def fit(args):
    verify_gradient()
    run,prev,model=engine.run,engine.prev,engine.model
    roster=run.ranking.check_inputs(args)
    parent=prev.read(BASE/'protocol.json')
    shared={**parent,'family':FAMILY}
    atomic_json(ROOT/'protocol.json',shared)
    protocol=dict(runner=sha(__file__),execution=sha(engine.__file__),shared=sha(ROOT/'protocol.json'),
                  parent=sha(BASE/'scores.json'),address_receipts=sha(BASE/'channel-reads.json'),
                  hypothesis='Keep exactly the same single observed fields, public features, frozen prior, marginal response distribution, known replacement law and fold allocation. Replace clean conditional report classification by proper conditional source log loss integrated over the factual and all replacement reports. Every competing source is in the posterior denominator. Penalize displacement from the original conditional weights with 0.5 times squared Euclidean norm. Thresholds and all address/decoder controls are inherited. Compare against the previous policy and monitor held-out source log loss.')
    atomic_json(ROOT/'fit-protocol.json',protocol)
    h,_,_,_,_=prev.audit.training.inputs(args);vocab={s:set(v) for s,v in h[0][-1].items()}
    ref={(tuple(r['key']),r['i']):{s:r[s] for s in ('p','start')} for r in prev.read(run.ranking.ROOT/'public-priors.json')}
    trained=joblib.load(BASE/'heads.joblib');receipts=prev.read(BASE/'channel-reads.json')
    samples=defaultdict(list)
    for rec,r,expected in zip(prev.audit.records(args.inputs),receipts,roster,strict=True):
        frame=rec[0];pub,past,turn=frame.original[0];q=tuple(r['q']);k=r['rotation']
        assert r['key']==expected==list(pub.key) and q in pub.menu
        if not r['used']:continue
        spec=model.questions(frame,rec[3])[q];alpha=vocab.get(q[1],{()})
        nu=np.bincount([spec.column(v) for v in alpha],minlength=len(spec.support))/len(alpha)
        obs=spec.column(prev.base.run.base.prev.native.read_log(past,q))
        gold=prev.base.run.base.prev.native.target(turn,pub)[1];ids=frame.original[2][1][2]
        for i,l in enumerate(pub.links):
            if l.action not in model.ACTIONS:continue
            x,des=model.design(rec,spec,i)
            samples[k].append((des,np.array(ref[pub.key,i]['p']),x,nu,ids.index(gold[i]),obs,1/r['used']))
    heads={};losses={}
    for k,(common,old) in trained.items():
        def fixed(rows):
            return [(x,p,softmax(m@common),nu,y,z,wt) for x,p,m,nu,y,z,wt in rows]
        data=fixed(samples[k])
        def objective(w):
            diff=w-old;g=diff.copy();v=diff@diff/2
            for r in data:
                value,grad=sample_loss(w,r);v+=value;g+=grad
            return v,g
        opt=minimize(objective,old,jac=True,method='L-BFGS-B',options={'ftol':1e-11,'maxiter':350})
        if not opt.success:raise RuntimeError(opt.message)
        heads[k]=common,opt.x
        held=fixed(samples[(k+2)%3]) # deployment k is the head for evaluation rotation (k+2)%3
        denom=sum(r[-1] for r in held)
        losses[k]=dict(rows=len(data),iterations=opt.nit,fit_objective=float(opt.fun),held_frames=denom,
                       held_old_nll=sum(sample_loss(old,r)[0] for r in held)/denom,
                       held_new_nll=sum(sample_loss(opt.x,r)[0] for r in held)/denom)
    with atomic_binary(ROOT/'heads.joblib',replace=False) as f:joblib.dump(heads,f)
    atomic_json(ROOT/'channel-reads.json',receipts)
    assert sha(ROOT/'channel-reads.json')==protocol['address_receipts']
    atomic_json(ROOT/'fit-lock.json',dict(weights=sha(ROOT/'heads.joblib'),reads=protocol['address_receipts'],
                likelihood=losses,objective=sha(ROOT/'fit-protocol.json')))
    print('Fitted source posterior and checked its gradient',flush=True)


def main():
    engine.ROOT=ROOT;engine.FAMILY=FAMILY
    if sys.argv[-1]!='fit':
        protocol=engine.prev.read(ROOT/'fit-protocol.json')
        assert protocol['runner']==sha(__file__) and protocol['execution']==sha(engine.__file__)
        if sys.argv[-1]=='verify':
            from . import verify_frames_reply_evidence as check
            check.root=ROOT;sys.argv.pop()
            check.main()
        elif sys.argv[-1]=='capacity':
            from . import audit_frames_reply_capacity as check
            check.root=ROOT;sys.argv.pop()
            check.main()
        else:
            engine.main()
        return
    cli=ArgumentParser(description=__doc__)
    for key in ('inputs','archive','weights','cache'):
        cli.add_argument('--'+key,required=True,type=Path)
    cli.add_argument('stage',choices=['fit'])
    fit(cli.parse_args())


if __name__=='__main__':
    main()
