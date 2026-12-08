"""Measure out-of-rotation source log-score and Brier gains before applying a hard gate."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_json, sha
from . import benchmark_frames_report_owner as job

route,prev,engine,study=job.route,job.prev,job.engine,job.study
ROOT=job.ROOT/'information'
FAMILY=job.FAMILY+256


def bootstrap(clusters, measures):
    matrix=np.asarray([np.concatenate([g[name] for name in measures]) for g in clusters.values()])
    n=len(matrix);base=matrix.sum(axis=0);draws=500000
    rng=np.random.default_rng(737);out=np.empty((draws,len(measures)))
    for start in range(0,draws,1000):
        step=min(draws-start,1000)
        counts=rng.multinomial(n,np.full(n,1/n),size=step)
        paired=(counts@matrix).reshape(step,len(measures),4)
        # All registered subgroups have many labeled dialogues.
        assert np.all(paired[:,:,1]>0) and np.all(paired[:,:,3]>0)
        out[start:start+step]=paired[:,:,0]/paired[:,:,1]-paired[:,:,2]/paired[:,:,3]
    result={}
    for i,name in enumerate(measures):
        x=base.reshape(-1,4)[i];ci=np.quantile(out[:,i],[.025/FAMILY,1-.025/FAMILY])
        result[name]=dict(first=x[0]/x[1],second=x[2]/x[3],delta=x[0]/x[1]-x[2]/x[3],
                          n_first=int(x[1]),n_second=int(x[3]),ci=ci.tolist())
    return result


def main(args):
    roster=engine.run.ranking.check_inputs(args)
    protocol=dict(code=sha(__file__),initial=sha(ROOT/'initial-protocol.json') if (ROOT/'initial-protocol.json').exists() else None,models=sha(job.ROOT/'models.joblib'),choices=sha(job.ROOT/'choices.json'),
        protocol=sha(job.ROOT/'protocol.json'), family=FAMILY,draws=500000,seed=737,
        question='On the publicly committed alternative, does the report improve source probability estimates relative to the same public prior before thresholding? Use frozen out-of-rotation heads. Score full legal source vectors and the conditional subproblem where the factual source is the nominated challenger or incumbent. Compare return frequencies for each legal owner role, conditional on which of these two sources the human annotated. Descriptive subgroup contrasts are not causal effects.',
        uncertainty='Resample original rank_fit dialogues as clusters. Score all three outcomes using exact replacement masses and apply simultaneous two-sided percentile correction. Rates and Brier gains are in natural units; log gains are nats per labeled link.')
    atomic_json(ROOT/'protocol.json',protocol)
    original=prev.read(prev.old.ROOT/'rows.json')
    public=prev.read(route.ROOT/'public.json')
    asst=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(study.PARENT/'heads.joblib'))
    gates,_=joblib.load(job.ROOT/'models.joblib')
    priors={(tuple(r['key']),r['i']):{s:r[s] for s in ('ids','start','fold','p')} for r in prev.read(engine.run.ranking.ROOT/'public-priors.json')}
    measures=['all_log_gain','all_brier_gain','pair_log_gain','pair_brier_gain','challenger_owner_match','incumbent_owner_match']
    clusters={k[0]:{m:np.zeros(4) for m in measures} for k in roster}
    counts=Counter(); checks=[]
    for rec,r,locked,key in zip(prev.audit.records(args.inputs),original,public,roster,strict=True):
        assert r['key']==key==locked['key']
        opts=route.address_tests(rec,tuple(r['q']),asst,priors)
        if len(opts)==1:continue
        a=opts[1];q=a['q'];assert list(q)==locked['options'][1]['q']
        pub,cell,turn=route.locked_record(rec,q)[0].original[0]
        factual=prev.base.run.base.prev.native.read_log(cell,q)
        gold=prev.base.run.base.prev.native.target(turn,pub)[1]
        k=r['rotation'];c=clusters[key[0]]
        for i,t in a['tests'].items():
            if not gold[i]:continue
            t=job.add_owner_features(t,q);ids=t['ids'];alt=t['best'];inc=t['start'];y=ids.index(gold[i])
            p=t['p'];b,_=route.posterior(t,gates[(k+1)%3]);post=b.posterior
            z=t['c'].column(factual);weight=.25*t['nu'].copy();weight[z]+=.75
            alpha=asst[5].get(q[1],{()});categories=np.array([t['c'].column(v) for v in alpha])
            # np.bincount independently validates the known replacement integration.
            np.testing.assert_allclose(weight,np.bincount(categories,minlength=3)*(.25/len(alpha))+.75*np.eye(3)[z])
            counts['tests']+=1
            def store(prefix,u,v,target):
                baseline_log=np.log(u[target]);posterior_log=float(weight@np.log(v[:,target]))
                one=np.eye(len(u))[target]
                baseline_brier=float(np.square(u-one).sum())
                after_brier=float(weight@np.square(v-one).sum(axis=1))
                c[prefix+'_log_gain']+=np.array([posterior_log,1,baseline_log,1])
                c[prefix+'_brier_gain']+=np.array([baseline_brier,1,after_brier,1])
            store('all',p,post,y)
            if y in (alt,inc):
                counts['pair']+=1
                take=[alt,inc];u=p[take];v=post[:,take]
                store('pair',u/u.sum(),v/v.sum(axis=1,keepdims=True),take.index(y))
                who=alt if ids[alt]==q[0] else inc
                m='challenger_owner_match' if who==alt else 'incumbent_owner_match'
                receiver=weight[take.index(who)]
                offset=0 if y==who else 2
                c[m][offset:offset+2]+=np.array([receiver,1])
            checks.append((pub.key,i))
    assert len(set(checks))==len(checks)
    scores=bootstrap(clusters,measures)
    atomic_json(ROOT/'scores.json',dict(protocol=sha(ROOT/'protocol.json'),counts=counts,
        original_dialogues=len(clusters),informative_dialogues=sum(int(v['all_log_gain'][1]>0) for v in clusters.values()),
        outcomes=scores,clusters=[dict(dialogue=d,nums={m:a.tolist() for m,a in v.items()})
                                   for d,v in clusters.items() if v['all_log_gain'][1]>0]))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for arg in ('inputs','archive','weights','cache'):parser.add_argument('--'+arg,type=Path,required=True)
    main(parser.parse_args())
