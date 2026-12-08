"""Ablate the identity of the source whose public value a single report confirms."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_distinguishing_read as route

prev,engine,study=route.prev,route.engine,route.study
ROOT=route.ROOT/'report-owner'
FAMILY=route.FAMILY+128


def add_owner_features(test, address):
    # Positive evidence for the incumbent and positive evidence for the
    # challenger now have separately identifiable source-dependent slopes.
    ids=test['ids'];owner=address[0]
    rows=[]
    for j,f in enumerate(ids):
        bins=[]
        for z,matched in enumerate((test['best'],test['start'])):
            peer=(test['start'],test['best'])[z]
            signs=[1.,z==0,f==ids[matched],f==ids[peer],f==owner,owner==ids[matched],f==0]
            side=np.array([1.,f==ids[matched],f==ids[peer],f==owner])
            cue,now,old=test['signals'][z::2]
            ctx=[owner==ids[matched],cue,now,old,
                 test['action']=='switch_frame',test['action']=='request_compare']
            bins.append(np.r_[signs,np.outer(side,ctx).ravel()])
        bins.append(np.zeros_like(bins[0]))
        rows.append(bins)
    return {**test,'x':np.concatenate([test['x'],np.asarray(rows)],axis=-1)}


def train_and_freeze(records, original, menus, logs, assets):
    samples=defaultdict(list)
    for rec, r, opts, log in zip(records,original,menus,logs,strict=True):
        j=log['j'];opt=opts[j];k=r['rotation']
        assert list(opt['q'])==log['q'] and r['key']==log['key']
        pub,cell,turn=route.locked_record(rec,opt['q'])[0].original[0]
        factual=prev.base.run.base.prev.native.read_log(cell,opt['q'])
        assert tuple(log['v'])==factual
        gold=prev.base.run.base.prev.native.target(turn,pub)[1]
        for i,t in opt['tests'].items():
            samples[k].append((t['x'],t['h'],t['p'],t['nu'],t['ids'].index(gold[i]),
                               t['c'].column(factual),1/len(opt['tests'])))
    gates={k:route.donor.channel.train(samples[k]) for k in range(3)}
    designs=defaultdict(list); labels=defaultdict(list); evidence=[]
    for rec,r,opts,log in zip(records,original,menus,logs,strict=True):
        if len(opts)==1:continue
        k=r['rotation'];coef=gates[(k-1)%3];j=log['j']
        proposed=[route.features(a,coef) for a in opts]
        observed=route.run_action(rec,r,opts[j],proposed[j][0],assets)
        n=observed['n']
        cc=observed['counts']
        reward=engine.point(cc['candidate'],n)[1]-engine.point(cc['fixed_plan'],n)[1]
        evidence.append(dict(key=r['key'],j=j,q=opts[j]['q'],n=n,counts=cc,reward=str(reward)))
        a,b=proposed[0][1],proposed[1][1]
        designs[k].append(route.action_features(a,b))
        labels[k].append((2 if j else -2)*(float(reward)-proposed[j][1]['gain']))
    atomic_json(ROOT/'training.json', evidence)
    routers={};choices=[]
    for k in range(3):
        vec=DictVectorizer()
        fit=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(designs[(k+2)%3]),labels[(k+2)%3])
        routers[k]=vec,fit
    for r,opts in zip(original,menus,strict=True):
        k=r['rotation'];prediction=None
        if len(opts)==2:
            _,a=route.features(opts[0],gates[(k+1)%3]);_,b=route.features(opts[1],gates[(k+1)%3])
            vec,model=routers[k]
            prediction=float(b['gain']-a['gain']+model.predict(vec.transform([route.action_features(a,b)]))[0])
        choices.append(dict(key=r['key'],chosen=int(prediction is not None and prediction>.30),estimate=prediction))
    with atomic_binary(ROOT/'models.joblib',replace=False) as f:joblib.dump((gates,routers),f)
    atomic_json(ROOT/'choices.json',dict(choices=choices,model=sha(ROOT/'models.joblib'),training=sha(ROOT/'training.json'),
                                         schedule=sha(route.ROOT/'logged.json'),protocol=sha(ROOT/'protocol.json')))
    return gates,choices


def measures(units, matrix, labels):
    return prev.audit.stats.comparisons(units,np.asarray(matrix,dtype=float),dict(metrics=['state','copy_source'],controls=labels),FAMILY)


def main(args):
    roster=engine.run.ranking.check_inputs(args)
    protocol=dict(code=sha(__file__),base=sha(route.__file__),addresses=sha(route.ROOT/'public.json'),
        logs=sha(route.ROOT/'logged.json'),parent_lock=sha(route.ROOT/'decisions.json'),
        population='Same original training frames. Keep the candidate address list, random assigned cell, dialogue rotations, thresholds, closed updates and reporting channel fixed. The competing values now have distinct source-relative likelihood features, even when neither has been singled out by the public wording. This tests whether the supported source identity carries extra signal.',
        budget=prev.read(route.ROOT/'protocol.json')['thresholds'],family=FAMILY,draws=500000)
    atomic_json(ROOT/'protocol.json',protocol)
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(study.PARENT/'heads.joblib'))
    priors={(tuple(r['key']),r['i']):{k:r[k] for k in ('ids','start','fold','p')} for r in prev.read(engine.run.ranking.ROOT/'public-priors.json')}
    original=prev.read(prev.old.ROOT/'rows.json')
    records=list(prev.audit.records(args.inputs)); public=prev.read(route.ROOT/'public.json')
    assert roster==[r['key'] for r in original]==[list(r[0].original[0][0].key) for r in records]
    menus=[]
    for rec,r,locked in zip(records,original,public,strict=True):
        opts=route.address_tests(rec,tuple(r['q']),assets,priors)
        assert r['key']==locked['key'] and [list(a['q']) for a in opts]==[a['q'] for a in locked['options']]
        for a,prior in zip(opts,locked['options'],strict=True):
            assert {str(i) for i in a['tests']}==set(prior['tests'])
            for i,t in a['tests'].items():
                old=prior['tests'][str(i)]
                assert old['start']==t['ids'][t['start']] and old['alt']==t['ids'][t['best']]
                assert old['a']==list(t['c'].alternative) and old['b']==list(t['c'].incumbent)
                a['tests'][i]=add_owner_features(t,a['q'])
        menus.append(opts)
    gates,choices=train_and_freeze(records,original,menus,prev.read(route.ROOT/'logged.json'),assets)
    print('Frozen owner-conditioned gates and routes',flush=True)
    # Both factual arms may be compared only after the router lock.
    ablation=prev.read(route.ROOT/'rows.json')
    assert sha(route.ROOT/'rows.json')==prev.read(route.ROOT/'scores.json')['rows']
    units=[];panels=defaultdict(list);rows=[]
    for rec,r,opts,decision,legacy in zip(records,original,menus,choices,ablation,strict=True):
        outs=[];k=r['rotation'];assert decision['key']==r['key']==legacy['key']
        for a,base in zip(opts,legacy['options'],strict=True):
            q=a['q'];assert list(q)==base['q']
            probes,_=route.features(a,gates[(k+1)%3])
            licensed={i:b for i,b in probes.items() if (b.delta>.25).any()}
            extra={}
            if licensed:
                h,reader,fitted,native,saved,vocab,_,state,_=assets
                view=route.locked_record(rec,q)
                sensors=prev.base.exp.field.channels(native,{q:view[0].menu.get(q,())},h[0][-1]).get(q,())
                counts,extra=engine.run.fit.add_branch(view,q,licensed,base['original'],h,fitted,reader,state,sensors,
                                                       saved[k],vocab.get(q[1],{()}))
            else:
                counts=base['original']
            outs.append(dict(q=q,n=base['n'],counts=counts,changes=extra))
        units.append(dict(key=[(r['key'][0],)],endpoints=r['endpoints']))
        for mode,j in zip(route.MODELS,(decision['chosen'],0,len(outs)-1),strict=True):
            o=outs[j];n=o['n'];old=legacy['options'][j]
            chosen=legacy['options'][legacy['chosen']]
            panels[mode].append([*[engine.point(o['counts'][a],n) for a in route.donor.ARMS],
                engine.point(r['counts']['candidate'],r['alphabet']),engine.point(outs[0]['counts']['candidate'],outs[0]['n']),
                engine.point(old['original']['candidate'],n),engine.point(old['counts']['candidate'],n),
                engine.point(chosen['counts']['candidate'],chosen['n'])])
        rows.append(dict(key=r['key'],labels=r['endpoints'],chosen=decision['chosen'],options=outs))
    names=[*route.donor.ARMS[1:],'retained_system','new_gate_at_original','native_same_address',
           'pooled_identity_same_address','pooled_identity_policy']
    atomic_json(ROOT/'rows.json',rows)
    scores={m:measures(units,p,names) for m,p in panels.items()}
    atomic_json(ROOT/'scores.json',dict(scores=scores,rows=sha(ROOT/'rows.json'),choices=sha(ROOT/'choices.json')))
    print('Scored both locked addresses for',len(rows),'frames',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for arg in ('inputs','archive','weights','cache'):parser.add_argument('--'+arg,type=Path,required=True)
    main(parser.parse_args())
