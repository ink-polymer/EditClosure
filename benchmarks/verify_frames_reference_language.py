"""Replay licensed source changes and inspect which references they disambiguate."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_json, sha
from . import benchmark_frames_reference_language as job
from . import verify_frames_distinguishing_read as replay
from . import certify_frames_source_ceiling as ceiling


def run(args):
    prev,engine,study,route=job.prev,job.engine,job.study,job.route
    root=job.ROOT
    roster=engine.run.ranking.check_inputs(args)
    scores=prev.read(root/'scores.json')
    assert sha(root/'rows.json')==scores['rows'] and sha(root/'choices.json')==scores['choices']
    lock=prev.read(root/'choices.json')
    assert sha(root/'heads.joblib')==lock['heads'] and sha(root/'training.json')==lock['training']
    heads,routers=joblib.load(root/'heads.joblib')
    gates,_=joblib.load(job.owner.ROOT/'models.joblib')
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),
            joblib.load(study.PARENT/'heads.joblib'))
    source={(tuple(r['key']),r['i']):{s:r[s] for s in ('fold','ids','p','start')}
            for r in prev.read(engine.run.ranking.ROOT/'public-priors.json')}
    rows=prev.read(root/'rows.json')
    originals=prev.read(route.ROOT/'rows.json')
    parents=prev.read(prev.old.ROOT/'rows.json')
    units,matrix,edits=[],[],[]
    checked=Counter()
    language=defaultdict(Counter)
    clusters=defaultdict(Counter)
    for n,(key,rec,r,old,parent,c) in enumerate(zip(roster,prev.audit.records(args.inputs),rows,originals,parents,
                                                    lock['choices'],strict=True)):
        assert key==c['key']==r['key']==old['key']==parent['key']
        k=parent['rotation']
        pub=study.design.public_record(rec)[0].original[0][0]
        truth=prev.base.run.base.prev.native.target(rec[0].original[0][2],pub)
        refs=job.language.describe(pub,[source[pub.key,i] for i in range(len(pub.links))])
        ps=[job.language.predict(heads[(k+1)%3],ref) for ref in refs]
        for pred,recorded in zip(ps,lock['priors'][str(n)],strict=True):
            np.testing.assert_allclose(pred,recorded,rtol=1e-13,atol=1e-13)
        for ref,p,y in zip(refs,ps,truth[1],strict=True):
            if y:
                good=ref.ids[p.argmax()]==y
                before=ref.ids[ref.prior.argmax()]==y
                expressed=any('affirmed' in v or 'excluded' in v for v in ref.roles)
                negative=any('excluded' in v for v in ref.roles)
                for group in ('all','action/'+ref.action,'public_name/'+str(expressed),'negative_name/'+str(negative)):
                    language[group].update(n=1,helped=int(good and not before),harmed=int(before and not good))
        options=route.address_tests(rec,tuple(parent['q']),assets,source)
        values=[]; estimates=[]
        for j,(a,reported,oldopt) in enumerate(zip(options,r['options'],old['options'],strict=True)):
            q=a['q'];alpha=assets[5].get(q[1],{()})
            assert list(q)==reported['q']==oldopt['q'] and len(alpha)==reported['n']
            a['tests']={i:job.owner.add_owner_features(t,q) for i,t in a['tests'].items()}
            probes,forecast=job.proposals(a,gates[(k+1)%3],ps,refs)
            estimates.append(forecast)
            for i,b in probes.items():
                t=a['tests'][i]
                p=ps[i]
                conditional=softmax(np.log(np.maximum(t['h'],1e-15))+t['x']@gates[(k+1)%3],axis=-1)
                joint=(.75*conditional+.25*t['nu'])*p[:,None]
                np.testing.assert_allclose(b.posterior,joint.T/joint.sum(axis=0)[:,None],atol=1e-12)
                for z in np.flatnonzero(b.delta>.25):
                    winner=np.argmax(b.posterior[z]);inc=t['start']
                    assert winner!=inc and b.predicted[z]==b.ids[winner] and b.predicted[z]!=0
                    assert b.posterior[z,winner]-b.posterior[z,inc]>.25>=p[winner]-p[inc]
            predicted={arm:np.array(oldopt['original'][arm]) for arm in job.ARMS}
            if any((b.delta>.25).any() for b in probes.values()):
                one=route.locked_record(rec,q)[0].original[0][1]
                factual=prev.base.run.base.prev.native.read_log(one,q)
                decode=replay.direct_decoder(rec,q,assets)
                checked['open_addresses']+=1
                for v in alpha|{factual}:
                    active={i for i,b in probes.items() if b.delta[b.field.column(v)]>.25}
                    if not active:
                        continue
                    oldplan=decode(v,{})
                    newplan=decode(v,probes)
                    checked['replayed_values']+=1
                    for arm in job.ARMS:
                        h0,_,b0=prev.audit.count(oldplan[arm],q,v,truth)
                        h1,_,b1=prev.audit.count(newplan[arm],q,v,truth)
                        for i,(left,right) in enumerate(zip(b0,b1,strict=True)):
                            if left!=right and i not in active and arm=='trippy_mpnet':
                                checked['unlicensed_trippy_changes']+=1
                        predicted[arm]+=np.outer([v==factual,v in alpha],np.subtract(h1,h0))
                    if v==factual:
                        for i in active:
                            y=truth[1][i]
                            before={arm:int(oldplan[arm][1][i]) for arm in job.ARMS}
                            after={arm:int(newplan[arm][1][i]) for arm in job.ARMS}
                            edits.append(dict(key=key,option=j,primary=c['chosen']==j,i=i,action=refs[i].action,
                                              target=y,before=before,after=after))
            for arm in job.ARMS:
                np.testing.assert_array_equal(predicted[arm],reported['counts'][arm])
            values.append({arm:replay.points(cc.tolist(),len(alpha)) for arm,cc in predicted.items()})
        if len(estimates)>1:
            vec,model=routers[k]
            left,right=estimates
            x=vec.transform([route.action_features(left,right)])
            estimate=right['gain']-left['gain']+(x@model.coef_)[0]+model.intercept_
            assert abs(estimate-c['estimate'])<1e-10 and c['chosen']==int(estimate>.30)
        else:
            assert c['estimate'] is None and c['chosen']==0
        units.append(dict(key=[(key[0],)],endpoints=r['labels']))
        clusters[key[0]]['labels']+=r['labels']
        upper=[]
        for control in job.ARMS[1:]:
            win=[max(v['candidate'][m]-v[control][m] for v in values) for m in (0,1)]
            upper.append([-float(x) for x in win])
            clusters[key[0]][control]+=win[1]
        matrix.append([[0.,0.],*upper])
    upper=job.compare(units,matrix,list(job.ARMS[1:]))
    # The comparisons in this proof concern this pair of available actions and these frozen outputs.
    tail=Fraction(1,40*job.FAMILY)
    proof={arm:ceiling.witness([v[arm] for v in clusters.values()],
                               sum(v['labels']>0 for v in clusters.values()),tail) for arm in job.ARMS[1:]}
    assert checked['unlicensed_trippy_changes']==0
    atomic_json(root/'verification.json',dict(code=sha(__file__),scores=sha(root/'scores.json'),checks=dict(checked),
        groups={k:dict(v) for k,v in language.items()},factual_licenses=edits,per_contrast_oracle=upper,
        nonpositive_probability=proof, family=job.FAMILY))
    print(root/'verification.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    run(parser.parse_args())
