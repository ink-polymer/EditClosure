"""Randomly log the largest prospective source correction and refit the single-read router."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary,atomic_json,sha
from . import evaluate_frames_all_origins as search


run=search.run
ROOT=run.ROOT/'reachable-route'
FAMILY=search.FAMILY+128
SALT='frames-reachable-writer-20261207'


def choose_options(rec,r,infos,assets,gate):
    pub,local,info,ledger,tabs=search.setup(rec,infos)
    anchor=tuple(r['q'])
    def summarize(q):
        probes,forecast,_,_=search.predict(pub,local,info,q,tabs.get(q[1],({},{})),ledger,assets,gate)
        return dict(q=q,**forecast),probes
    original,base=summarize(anchor)
    best=None
    for q in sorted(pub.menu) if info else ():
        if q==anchor:continue
        forecast,probes=summarize(q)
        if forecast['gain']>0 and (best is None or forecast['gain']>best[0]['gain']):
            best=forecast,probes
    return [(original,base),best] if best else [(original,base)]


def features(a,b):
    return run.route.action_features({k:v for k,v in a.items() if k!='q'},
                                     {k:v for k,v in b.items() if k!='q'})


def run_study(args):
    roster,infos,assets,parents=run.inputs(args)
    locked=run.prev.read(run.ROOT/'choices.json')
    assert sha(run.ROOT/'heads.joblib')==locked['head']
    gates,_=joblib.load(run.ROOT/'heads.joblib')
    atomic_json(ROOT/'protocol.json',dict(code=sha(__file__),search=sha(search.__file__),source_heads=locked['head'],
        inputs=sha(args.inputs),scope='rank_fit only',family=FAMILY,
        design='For every source head, choose the non-anchor legal address with the highest anticipated positive '
               'net number of correct newly licensed sources using the full prior-predictive reporting law. '
               'An equal-gain tie takes the first lexicographically sorted address. Randomize one anchor vs '
               'nominated read per address-training frame. Center its actual one-read full-system source count on '
               'that frame’s common starting count. Fit the residual router using the known propensity. '
               'Source fit, address fit and evaluation use separate complete dialogue folds per policy. '
               'If the address-fit fold contains no eligible alternatives, keep the original address '
               'and flag the corresponding evaluation decisions as unsupported.',
        original='Original frozen MPNet, source 0.25, state 0.02, address gain 0.30, replacement 0.25. '
                 'The forced alternative is a diagnostic. The primary must pass the address threshold.'))
    records=list(run.records_for_fit(args))
    opts={};schedule=[]
    for n,(rec,r,key) in enumerate(zip(records,parents,roster,strict=True)):
        k=r['rotation'];assert list(rec[0].original[0][0].key)==key==r['key']
        # For a given fitted policy each dialogue belongs to exactly one of these roles.
        for role,head in [('address_fit',(k-1)%3),('evaluation',(k+1)%3)]:
            arms=choose_options(rec,r,infos,assets,gates[head])
            j=run.engine.random_index(tuple(key),SALT,len(arms)) if role=='address_fit' else None
            opts[n,role]=arms
            schedule.append(dict(key=key,role=role,head=head,arms=[a for a,_ in arms],j=j))
    atomic_json(ROOT/'schedule.json',schedule)
    groups=[{r['key'][0] for r in parents if r['rotation']==i} for i in range(3)]
    assert all(groups[i].isdisjoint(groups[j]) for i,j in ((0,1),(0,2),(1,2)))
    training=[[] for _ in groups]; logs=[]
    for n,(rec,r) in enumerate(zip(records,parents,strict=True)):
        k=r['rotation']; arms=opts[n,'address_fit']; delay=schedule[2*n]
        assert delay['role']=='address_fit' and delay['head']==(k-1)%3 and delay['key']==r['key']
        if len(arms)==1:continue
        j=delay['j'];a,probes=arms[j];q=a['q']
        outcome=run.route.run_action(rec,r,a,probes,assets)
        pub,one,turn=run.route.locked_record(rec,q)[0].original[0]
        assert len(one)==1 and set(one[0]['info'])=={q[1]}
        truth=run.prev.base.run.base.prev.native.target(turn,pub)[1]
        center=sum(bool(y) and y==infos[pub.key,i]['start'] for i,y in enumerate(truth))
        score=run.engine.point(outcome['counts']['candidate'],outcome['n'])[1]
        reward=score-center
        left,right=arms[0][0],arms[1][0]
        u=(2 if j else -2)*(float(reward)-a['gain'])
        training[k].append((features(left,right),u))
        logs.append(dict(key=r['key'],j=j,q=q,head=(k-1)%3,center=center,reward=str(reward),
                         counts=outcome['counts']['candidate'],n=outcome['n'],residual=u))
    atomic_json(ROOT/'training.json',logs)
    routers={}
    for k in range(3):
        samples=training[(k+2)%3]
        if not samples:
            routers[k]=None
            continue
        x,y=zip(*samples,strict=True)
        vec=DictVectorizer();ridge=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(x),y)
        routers[k]=(vec,ridge)
    with atomic_binary(ROOT/'routers.joblib',replace=False) as f:joblib.dump(routers,f,compress=3)
    choices=[]
    for n,r in enumerate(parents):
        arms=opts[n,'evaluation'];estimate=None
        unsupported=len(arms)==2 and routers[r['rotation']] is None
        if len(arms)==2 and not unsupported:
            a,b=arms[0][0],arms[1][0];vec,ridge=routers[r['rotation']]
            estimate=float(b['gain']-a['gain']+ridge.predict(vec.transform([features(a,b)]))[0])
        choices.append(dict(key=r['key'],estimate=estimate,unsupported=unsupported,
                            chosen=int(estimate is not None and estimate>.30)))
    atomic_json(ROOT/'choices.json',dict(choices=choices,head=sha(ROOT/'routers.joblib'),
                training=sha(ROOT/'training.json'),schedule=sha(ROOT/'schedule.json'),protocol=sha(ROOT/'protocol.json')))
    print('Frozen prospective routes and net-correction heads',flush=True)
    errors={tuple(r['key']):r['details'] for r in run.prev.read(run.prev.ROOT/'source-opportunities/observations.json')}
    rows=[];panels={'primary':[],'force_nominated':[]};units=[];trace=[];diag=Counter()
    for n,(rec,r,c) in enumerate(zip(records,parents,choices,strict=True)):
        arms=opts[n,'evaluation'];results=[]
        for j,(a,probes) in enumerate(arms):
            q=a['q'];o=run.route.run_action(rec,r,a,probes,assets)
            results.append(o)
            if len(arms)==1 or j==1:
                pub,one,turn=run.route.locked_record(rec,q)[0].original[0]
                native=run.prev.base.run.base.prev.native
                val=native.read_log(one,q); truth=native.target(turn,pub)[1]
                for pos,b in probes.items():
                    ix=b.field.column(val)
                    if b.delta[ix]>.25:
                        diag.update(factual_proposals=1,pointed_to_truth=int(truth[pos]==b.predicted[ix]),
                                    scored=int(bool(truth[pos])))
                for z in errors.get(pub.key,()):
                    if z['right_methods']:continue
                    i=z['position'];y=z['source'];b=probes.get(i)
                    possible=b is not None and np.any((b.predicted==y)&(b.delta>.25))
                    factual=b is not None and b.delta[b.field.column(val)]>.25 and b.predicted[b.field.column(val)]==y
                    trace.append(dict(key=r['key'],i=i,q=q,possible=bool(possible),factual=bool(factual)))
        rows.append(dict(key=r['key'],labels=r['endpoints'],chosen=c['chosen'],options=results))
        units.append(dict(key=[(r['key'][0],)],endpoints=r['endpoints']))
        for mode,j in [('primary',c['chosen']),('force_nominated',len(arms)-1)]:
            o=results[j];panels[mode].append([*[run.engine.point(o['counts'][a],o['n']) for a in run.ARMS],
                run.engine.point(r['counts']['candidate'],r['alphabet']),run.engine.point(o['original']['candidate'],o['n'])])
    atomic_json(ROOT/'rows.json',rows);atomic_json(ROOT/'common-errors.json',trace)
    def compare(matrix):
        return run.prev.audit.stats.comparisons(units,np.array(matrix,dtype=float),dict(metrics=['state','copy_source'],
                controls=[*run.ARMS[1:],'retained_system','same_address_without_origin']),FAMILY)
    atomic_json(ROOT/'scores.json',dict(panels={k:compare(v) for k,v in panels.items()},factual=dict(diag),
        rows=sha(ROOT/'rows.json'),choices=sha(ROOT/'choices.json'),errors=sha(ROOT/'common-errors.json')))
    print(ROOT/'scores.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    run_study(parser.parse_args())
