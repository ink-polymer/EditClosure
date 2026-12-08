"""Evaluate joint multi-reference priors and a single shared report channel on rank_fit."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary,atomic_json,sha
from . import edit_closure_frames_joint_references as model

job=model.report
run=job.run
ROOT=job.ROOT/'joint-references'
FAMILY=job.FAMILY+128


def study(args):
    priors,assets,parents,schedule,logs,gates=job.locked_inputs(args)
    old=run.prev.read(job.ROOT/'choices.json')
    assert sha(job.ROOT/'heads.joblib')==old['heads']
    margin,_=joblib.load(job.ROOT/'heads.joblib')
    atomic_json(ROOT/'protocol.json',dict(code=sha(__file__),model=sha(model.__file__),prior=sha(job.ROOT/'diagnosis.json'),
        return_law=sha(job.ROOT/'heads.joblib'),address_schedule=sha(job.PARENT/'schedule.json'),inputs=sha(args.inputs),
        population='Original rank_fit; same three disjoint dialogue roles. Previous upstream training history as archived.',
        rule='Match links from left to right within a public frame, preferring same public act. Marginalize the '
        'joint distribution over both source identities. Fit shared per-source scores and pair relation scores using '
        'conditional log likelihood with the original public prior as offset. Compare against an additive-only '
        'model fitted to identical paired labels. Singletons retain the return-law policy.',
        read='Use one factual read per frame, same as parent logged schedule. A single latent emitter chooses '
        'uniformly among modeled links in a pair, and emits the report through its original writer association '
        'rebalanced to the frozen calibrated report marginal. Mix clean likelihoods once and then add .25 noise. '
        'A licensed replacement must be grounded, posterior MAP, cross the .25 source margin with both the '
        'old and the fitted pre-read margins at most .25. Source evidence shared with all matched decoders.',
        router='For each held-out rotation k, train prior and conditional associations on k+1; train branch-wise '
        'complete system net-correction residuals on k+2 using the known .5 logged address propensity. '
        'Use original read threshold .30, state guard .02, frozen MPNet and 500000 paired bootstrap draws.',
        family=FAMILY,comparison='Primary always coupled. Additive and previous clean models scored at the same read. '
                              'Forced alternate is diagnostic. No tuning on old or fresh holdout.'))
    records=list(run.records_for_fit(args))
    pairs_by_frame=[];training=defaultdict(list)
    for rec,r,s in zip(records,parents,schedule,strict=True):
        pub,local,_=job.public(rec)
        pairs=model.pairs(pub,local,priors)
        positions=[j for pair in pairs for j in pair.positions]
        assert len(positions)==len(set(positions))
        pairs_by_frame.append(pairs)
        q=tuple(s['options'][s['j']])
        check,one,turn=run.route.locked_record(rec,q)[0].original[0]
        assert check.key==pub.key and len(one)==1
        truth=run.prev.base.run.base.prev.native.target(turn,pub)[1]
        training[r['rotation']].extend((pair,truth) for pair in pairs)
    heads={(k,full):model.fit(examples,full) for k,examples in training.items() for full in (True,False)}
    def forecast(opt,pairs,design,k,full):
        return model.propose(opt,pairs,heads[k,full],gates[k],design,margin[k],full)
    reward_rows=[]; route_samples=defaultdict(list); forecasts=[]
    for rec,r,s,log,pairs in zip(records,parents,schedule,logs,pairs_by_frame,strict=True):
        opts,d=job.designs(rec,r,s,assets,priors)
        k,j=r['rotation'],s['j']
        forecasts.append([forecast(o,pairs,design,(k+1)%3,True)[1] for o,design in zip(opts,d,strict=True)])
        if len(opts)==1:continue
        predicted=[forecast(o,pairs,design,(k-1)%3,True) for o,design in zip(opts,d,strict=True)]
        out=run.route.run_action(rec,r,opts[j],predicted[j][0],assets)
        counts=out['counts']['candidate'];center=log['center']
        per_branch=(Fraction(counts[0][1])-center,Fraction(counts[1][1],out['n'])-center)
        stats=[v for _,v in predicted]
        assert (3*per_branch[0]+per_branch[1])/4==run.engine.point(counts,out['n'])[1]-center
        for branch,reward in zip(job.BRANCHES,per_branch,strict=True):
            key=k,branch
            u=(2 if j else -2)*(float(reward)-stats[j][branch+'_gain'])
            route_samples[key].append((job.features(stats,branch),u))
        reward_rows.append(dict(key=r['key'],j=j,q=opts[j]['q'],center=center,n=out['n'],counts=counts))
    routers={};choices=[]
    for k in range(3):
        for branch in job.BRANCHES:
            x,y=zip(*route_samples[(k+2)%3,branch],strict=True)
            vec=DictVectorizer()
            reg=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(x),y)
            routers[k,branch]=vec,reg
    for r,stats in zip(parents,forecasts,strict=True):
        pred=[]
        if len(stats)>1:
            for branch in job.BRANCHES:
                vec,reg=routers[r['rotation'],branch]
                pred.append(float(stats[1][branch+'_gain']-stats[0][branch+'_gain']+
                                  reg.predict(vec.transform([job.features(stats,branch)]))[0]))
        value=.75*pred[0]+.25*pred[1] if pred else None
        choices.append(dict(key=r['key'],chosen=int(value is not None and value>.30),branches=pred,gain=value))
    with atomic_binary(ROOT/'heads.joblib',replace=False) as f:
        joblib.dump((heads,routers),f,compress=3)
    atomic_json(ROOT/'training.json',reward_rows)
    atomic_json(ROOT/'choices.json',dict(choices=choices,heads=sha(ROOT/'heads.joblib'),
                training=sha(ROOT/'training.json'),protocol=sha(ROOT/'protocol.json')))
    print('Froze joint and factorized models and one-read address decisions.',flush=True)
    archived=run.prev.read(job.PARENT/'rows.json')
    parent_scores=run.prev.read(job.ROOT/'rows.json')
    assert sha(job.PARENT/'rows.json')==run.prev.read(job.PARENT/'scores.json')['rows']
    assert sha(job.ROOT/'rows.json')==run.prev.read(job.ROOT/'scores.json')['rows']
    traces=[];pairscores=[];licenses=[];checks=Counter();units=[]
    matrices=defaultdict(list)
    for rec,r,s,c,pairs,orig,parent in zip(records,parents,schedule,choices,pairs_by_frame,archived,parent_scores,strict=True):
        assert r['key']==s['key']==c['key']==orig['key']==parent['key']
        opts,d=job.designs(rec,r,s,assets,priors)
        pub=rec[0].original[0][0]
        native=run.prev.base.run.base.prev.native
        gold=native.target(rec[0].original[0][2],pub)
        k=(r['rotation']+1)%3
        for pair in pairs:
            left,right=pair.positions
            target=(pair.ids.index(gold[1][left]),pair.ids.index(gold[1][right]))
            models={'frozen':np.exp(pair.offset)}
            for full in (True,False):
                models['coupled' if full else 'additive']=model.probabilities(pair,heads[k,full],full)
            scores={}
            for name,law in models.items():
                margins=[law.sum(axis=1),law.sum(axis=0)]
                scores[name]=dict(nll=-float(np.log(law[target])),marginal_hits=sum(int(p.argmax()==y)
                                  for p,y in zip(margins,target,strict=True)),
                                  tuple_hit=int(np.unravel_index(law.argmax(),law.shape)==target))
            pairscores.append(dict(key=r['key'],fold=r['rotation'],positions=pair.positions,scores=scores))
        outputs=[]
        for j,(opt,design,base,previous) in enumerate(zip(opts,d,orig['options'],parent['options'],strict=True)):
            q=opt['q']
            assert list(q)==base['q']==previous['q']
            view=run.route.locked_record(rec,q)[0].original[0]
            assert len(view[1])==1 and set(view[1][0]['info'])=={q[1]} and view[1][0]['frame_id']==q[0]
            actual=native.read_log(view[1],q)
            counts={}
            for full,name in ((True,'coupled'),(False,'additive')):
                probes,_=forecast(opt,pairs,design,k,full)
                counts[name],_=job.decoder.score_at(rec,opt,probes,base,assets)
                if full:
                    checks['addresses']+=1
                    checks['changed_response_replays']+=job.check_branch_replay(rec,q,assets,probes,actual,gold,
                                                                              counts[name],base['original'])
                for i,b in probes.items():
                    pos=b.field.column(actual)
                    if b.delta[pos]>.25:
                        licenses.append(dict(key=r['key'],j=j,mode=name,chosen=j==c['chosen'],i=i,
                            gold=gold[1][i],inc=priors[pub.key,i]['start'],pred=int(b.predicted[pos])))
            if not pairs:
                assert counts['coupled']==counts['additive']==previous['scores']['calibrated']
            outputs.append(dict(q=q,n=base['n'],scores=counts))
        traces.append(dict(key=r['key'],labels=r['endpoints'],chosen=c['chosen'],options=outputs))
        units.append(dict(key=[(r['key'][0],)],endpoints=r['endpoints']))
        for panel,j in [('primary',c['chosen']),('forced_alternative',len(outputs)-1)]:
            o=outputs[j];n=o['n'];sim=parent['options'][j]
            matrices[panel].append([*[run.engine.point(o['scores']['coupled'][a],n) for a in run.ARMS],
                run.engine.point(o['scores']['additive']['candidate'],n),
                run.engine.point(sim['scores']['calibrated']['candidate'],n),
                run.engine.point(r['counts']['candidate'],r['alphabet'])])
    controls=[*run.ARMS[1:],'additive_same_address','previous_clean_same_address','retained_system']
    bands={panel:run.prev.audit.stats.comparisons(units,np.array(rows,dtype=float),
          dict(metrics=['state','copy_source'],controls=controls),FAMILY) for panel,rows in matrices.items()}
    atomic_json(ROOT/'rows.json',traces)
    atomic_json(ROOT/'pair-scores.json',pairscores)
    atomic_json(ROOT/'factual-licenses.json',licenses)
    atomic_json(ROOT/'scores.json',dict(panels=bands,checks=dict(checks),choices=sha(ROOT/'choices.json'),
        rows=sha(ROOT/'rows.json'),pairs=sha(ROOT/'pair-scores.json'),licenses=sha(ROOT/'factual-licenses.json')))
    print(ROOT/'scores.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    study(parser.parse_args())
