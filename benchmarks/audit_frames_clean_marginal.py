"""Measure the source-identity ceiling given the factual class mass and a frozen public prior."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linprog

from experiments.io import atomic_json,sha
from . import benchmark_frames_clean_marginal as job

TAU = .25
EPS = 1e-10


def can_rank(p, y, old, h, noise):
    """Fill the true source first, then cap every competitor at its largest legal posterior."""
    mass = .75*h+.25*noise
    if mass<=0 or p[y]-p[old]>.25:
        return False
    low = .25*noise*p/mass
    high = (.75*p+.25*noise*p)/mass
    top = (.75*min(p[y],h)+.25*noise*p[y])/mass
    caps = np.full(len(p),top)
    caps[old] -= TAU
    # argmax chooses the first matching index, and the source gate is strictly greater.
    strict = np.arange(len(p)) < y
    strict[old] = True
    caps[strict] -= EPS
    others = np.arange(len(p)) != y
    limits = np.minimum(high,caps)
    return bool(np.all(limits[others]>=low[others]-1e-14) and limits[others].sum()>=1.-top-1e-14)


def lp_check(p, y, old, h, noise):
    """Independent LP maximizes slack in strict posterior inequalities."""
    mass = .75*h+.25*noise
    if mass<=0 or p[y]-p[old]>.25:
        return False
    low = .25*noise*p/mass
    high = (.75*p+.25*noise*p)/mass
    n = len(p)
    A,b = [],[]
    for j in range(n):
        if j==y: continue
        row = np.zeros(n+1)
        row[j],row[y],row[-1] = 1.,-1.,float(j<y or j==old)
        A.append(row); b.append(-TAU if j==old else 0.)
    result = linprog([0.]*n+[-1.],A_ub=A,b_ub=b,A_eq=[[1.]*n+[0.]],b_eq=[1.],
                     bounds=[*zip(low,high,strict=True),(None,None)],method='highs')
    if result.status==2:
        return False
    if not result.success:
        raise RuntimeError(result.message)
    return bool(result.x[-1]>EPS)


def minimum_prior_change(p, y, old, h, noise):
    """TV distance to the closure of the set of priors allowing a licensed true MAP."""
    mass = .75*h+.25*noise
    n=len(p)
    # Variables: new prior, clean mass at the factual value, absolute prior change.
    eye=np.eye(n)
    pcols=np.hstack((eye,0*eye,0*eye))
    acols=np.hstack((0*eye,eye,0*eye))
    dcols=np.hstack((0*eye,0*eye,eye))
    posterior=(.75*acols+.25*noise*pcols)/mass
    rivals=np.delete(np.arange(n),y)
    bounds=np.vstack((acols-pcols, pcols-dcols, -pcols-dcols, posterior[rivals]-posterior[y],
                      pcols[y]-pcols[old]))
    rhs=np.r_[np.zeros(n),p,-p,-TAU*(rivals==old),TAU]
    result=linprog([0.]*(2*n)+[.5]*n,A_ub=bounds,b_ub=rhs,A_eq=[pcols.sum(axis=0),acols.sum(axis=0)],
                   b_eq=[1.,h],bounds=(0.,None),method='highs')
    if result.status==2:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    return max(0.,float(result.fun))


def ceilings(args):
    run=job.run
    priors,assets,parents,schedule,_,gates=job.locked_inputs(args)
    lock=run.prev.read(job.ROOT/'choices.json')
    assert sha(job.ROOT/'heads.joblib')==lock['heads']
    heads,_=joblib.load(job.ROOT/'heads.joblib')
    errors={tuple(r['key']):[z for z in r['details'] if not z['right_methods']]
            for r in run.prev.read(run.prev.ROOT/'source-opportunities/observations.json')}
    traces=[]
    for rec,r,s in zip(run.records_for_fit(args),parents,schedule,strict=True):
        key=tuple(r['key'])
        if not errors.get(key): continue
        opts,designs=job.designs(rec,r,s,assets,priors)
        fold=(r['rotation']+1)%3
        for z in errors[key]:
            i,gold=z['position'],z['source']
            entry=dict(key=key,i=i,gold=gold,addresses=[])
            for opt,design in zip(opts,designs,strict=True):
                t=opt['tests'].get(i)
                if t is None: continue
                q=opt['q']; locked=run.route.locked_record(rec,q)[0].original[0]
                native=run.prev.base.run.base.prev.native
                actual=native.read_log(locked[1],q)
                assert gold==native.target(locked[2],locked[0])[1][i]
                iy=t['c'].column(actual); y=t['ids'].index(gold); inc=t['start'];p=t['p'];nu=t['nu'][iy]
                if not t['allowed'][y,iy]: continue
                out={}
                for mode in job.MODES:
                    probes,_,laws=job.model.propose(opt,gates[fold],design,heads[fold],mode)
                    h=laws[i][iy]
                    feasible=can_rank(p,y,inc,h,nu)
                    assert feasible==lp_check(p,y,inc,h,nu)
                    probe=probes[i]
                    licensed=bool(probe.delta[iy]>.25 and probe.predicted[iy]==gold)
                    assert not licensed or feasible
                    distance=minimum_prior_change(p,y,inc,h,nu)
                    if feasible:
                        assert distance is not None and distance<1e-7
                    out[mode]=dict(h=float(h),feasible=feasible,licensed=licensed,prior_tv=distance)
                # If the class mass can vary, placing this entire clean observation on the true
                # source maximizes its score and minimizes all rivals' raw joint masses.
                free_h=can_rank(p,y,inc,p[y],nu)
                entry['addresses'].append(dict(q=q,p_gold=float(p[y]),p_old=float(p[inc]),nu=float(nu),
                                               free_h=free_h,models=out))
            traces.append(entry)
    summary={}
    for mode in job.MODES:
        supported=[z for z in traces if z['addresses']]
        ds=[]
        for z in supported:
            distances=[a['models'][mode]['prior_tv'] for a in z['addresses'] if a['models'][mode]['prior_tv'] is not None]
            ds.append(min(distances) if distances else float('inf'))
        feasible=sum(any(a['models'][mode]['feasible'] for a in z['addresses']) for z in supported)
        blocked=[d for d in ds if d>1e-7]
        summary[mode]=dict(common_errors=len(traces),supported=len(supported),can_rank=feasible,
                           actually_licensed=sum(any(a['models'][mode]['licensed'] for a in z['addresses']) for z in supported),
                           free_marginal=sum(any(a['free_h'] for a in z['addresses']) for z in supported),
                           prior_tv_blocked_median=float(np.median(blocked)),prior_tv_over_10pct=sum(d>.1 for d in ds),
                           prior_tv_over_25pct=sum(d>.25 for d in ds),no_feasible_prior=sum(not np.isfinite(d) for d in ds))
    atomic_json(job.ROOT/'prior-ceiling-cases.json',traces)
    return summary


def evidence(args):
    run=job.run
    summary=ceilings(args)
    results=run.prev.read(job.ROOT/'scores.json')
    for path,k in [('rows.json','rows'),('return-probabilities.json','proper'),('choices.json','choices')]:
        assert sha(job.ROOT/path)==results[k]
    proper=run.prev.read(job.ROOT/'return-probabilities.json')
    folds={}
    for k in ['all',0,1,2]:
        group=[r for r in proper if k=='all' or r['fold']==k]
        supported=[r for r in group if r['references']]
        folds[k]={}
        for key,rows in [('all',group),('with_test',supported)]:
            fields=['imputer','calibrated','base_top1','calibrated_top1']+(['writer'] if key=='with_test' else [])
            folds[k][key]=dict(frames=len(rows),**{f:float(np.mean([r[f] for r in rows])) for f in fields})
    rows=run.prev.read(job.ROOT/'rows.json')
    oracles=defaultdict(lambda: [Fraction(),Fraction()])
    sums=defaultdict(lambda: [Fraction(),Fraction()])
    for r in rows:
        for arm in run.ARMS[1:]:
            option_scores=[]
            for opt in r['options']:
                c=opt['scores']['calibrated']
                candidate=run.engine.point(c['candidate'],opt['n'])
                control=run.engine.point(c[arm],opt['n'])
                option_scores.append([a-b for a,b in zip(candidate,control,strict=True)])
            for i in (0,1):
                oracles[arm][i]+=max(s[i] for s in option_scores)
                sums[arm][i]+=option_scores[r['chosen']][i]
    denoms=[len(rows),sum(r['labels'] for r in rows)]
    def pct(v): return {arm:[float(x/denom*100) for x,denom in zip(xs,denoms,strict=True)] for arm,xs in v.items()}
    primary=pct(sums)
    for arm in run.ARMS[1:]:
        for i,m in enumerate(('state','copy_source')):
            assert abs(primary[arm][i]-results['panels']['primary'][m]['comparisons'][arm]['delta_pp'])<1e-9
    atomic_json(job.ROOT/'diagnosis.json',dict(code=sha(__file__),cases=sha(job.ROOT/'prior-ceiling-cases.json'),
        scores=sha(job.ROOT/'scores.json'),source_bound=summary,probability_scores=folds,
        observed_pp=primary,optimistic_contrast_specific_two_address_pp=pct(oracles)))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    evidence(parser.parse_args())
