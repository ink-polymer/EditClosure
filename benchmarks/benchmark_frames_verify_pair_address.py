"""Cross-fit net-correction routing to a full-menu corroborating cell for paired references."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_json,atomic_binary,sha
from . import edit_closure_frames_verify_pair_address as search

trial,job,run,model=search.trial,search.job,search.run,search.model
ROOT=trial.ROOT/'all-address-corroboration'
FAMILY=trial.FAMILY+128
SALT='frames-pair-corroboration-v1'


def inputs(args):
    priors,assets,parents,_,_,writers=job.locked_inputs(args)
    old=run.prev.read(trial.ROOT/'choices.json')
    lock=run.prev.read(job.ROOT/'choices.json')
    assert sha(trial.ROOT/'heads.joblib')==old['heads'] and sha(job.ROOT/'heads.joblib')==lock['heads']
    assert all(not c['chosen'] for c in old['choices'])
    pair_heads,_=joblib.load(trial.ROOT/'heads.joblib')
    margins,_=joblib.load(job.ROOT/'heads.joblib')
    return priors,assets,parents,{k:(pair_heads[k,True],writers[k],margins[k]) for k in range(3)}


def freeze_menu(args):
    priors,assets,parents,heads=inputs(args)
    atomic_json(ROOT/'protocol.json',dict(code=sha(__file__),model=sha(search.__file__),inputs=sha(args.inputs),
        law=sha(trial.ROOT/'heads.joblib'),previous=sha(trial.ROOT/'scores.json'),family=FAMILY,
        scope='rank_fit only; one address per arm. Existing Source, state, and routing gates .25, .02, .30; '
              'same MPNet, weights, response alphabet and 25% replacement.',
        design='For each paired source prior that prefers a nonzero alternative to the common start, search '
        'the entire legal menu using public data only. Discard addresses with no outcome that could license the '
        'proposed source at the given marginals. Rank the rest by expected clean net corrections of the proposed '
        'sources under the fitted gate, then clean probability of licensing, then clean mass of class outcomes '
        'that could admit a crossing under the best possible association. Ties take lexicographically first. '
        'Any unsupported address or frame falls back to the previous original read.',
        router='For source head k+1 estimate a branch-wise residual from one randomly assigned address on k+2, '
        'with centered full-decoder source counts including identity-preserving outcomes. Freeze before evaluation '
        'on k. Keep original read if the fit fold has no alternates. Diagnostic forced corroborator and primary '
        'are separate single-read policies. No oracle using multiple factual reads.',
        comparison='Three methods use identical public start, read and response. Primary compared also with '
        'previous policy at its own committed address and candidate without paired writer at same address. '
        '500000 paired dialogue resamples, original tail checks.'))
    entries=[]
    for rec,r in zip(run.records_for_fit(args),parents,strict=True):
        menu=search.FrameMenu(rec,assets,priors); anchor=tuple(r['q']); k=r['rotation']
        assert list(menu.pub.key)==r['key']
        roles={}
        for key,h in [('train',(k-1)%3),('evaluation',(k+1)%3)]:
            opts,summary=menu.nominate(anchor,*heads[h])
            roles[key]=dict(head=h,arms=opts,search=summary,
                assigned=run.engine.random_index(menu.pub.key,SALT,len(opts)) if key=='train' else None)
        entries.append(dict(key=r['key'],rotation=k,legal_count=len(menu.pub.menu),**roles))
    atomic_json(ROOT/'schedule.json',entries)
    print('Frozen full-menu nominations for both roles.',flush=True)


def route_features(arms,branch):
    f=job.features(arms,branch)
    for which,a in zip(('anchor','candidate'),arms,strict=True):
        f[which+'_clean_target_net']=a['target_net']
        f[which+'_clean_target_hit']=a['target_hit']
        f[which+'_feasible_mass']=a['reachable']
    return f


def fit(args):
    priors,assets,parents,heads=inputs(args)
    schedules=run.prev.read(ROOT/'schedule.json')
    training=defaultdict(list);logs=[]
    for rec,r,s in zip(run.records_for_fit(args),parents,schedules,strict=True):
        assert r['key']==s['key']
        obs=s['train'];arms=obs['arms']
        if len(arms)==1:continue
        k=s['rotation'];j=obs['assigned'];h=obs['head']
        assert h==(k-1)%3 and j==run.engine.random_index(tuple(r['key']),SALT,2)
        q=tuple(arms[j]['q']);menu=search.FrameMenu(rec,assets,priors)
        opt,d=menu.at(q)
        probes,_=model.propose(opt,menu.pairs,heads[h][0],heads[h][1],d,heads[h][2],True)
        pub,one,turn=run.route.locked_record(rec,q)[0].original[0]
        assert len(one)==1 and one[0]['frame_id']==q[0] and set(one[0]['info'])=={q[1]}
        truth=run.prev.base.run.base.prev.native.target(turn,pub)[1]
        center=sum(bool(y) and y==priors[pub.key,i]['start'] for i,y in enumerate(truth))
        out=run.route.run_action(rec,r,opt,probes,assets); counts=out['counts']['candidate']
        rewards=[Fraction(counts[0][1])-center,Fraction(counts[1][1],out['n'])-center]
        assert (3*rewards[0]+rewards[1])/4==run.engine.point(counts,out['n'])[1]-center
        for branch,v in zip(job.BRANCHES,rewards,strict=True):
            training[k,branch].append((route_features(arms,branch),(2 if j else -2)*(float(v)-arms[j][branch+'_gain'])))
        logs.append(dict(key=r['key'],j=j,q=q,rotation=k,center=center,n=out['n'],counts=counts,rewards=list(map(str,rewards))))
    atomic_json(ROOT/'training.json',logs)
    routers={}
    for k in range(3):
        for branch in job.BRANCHES:
            samples=training[(k+2)%3,branch]
            if not samples:
                routers[k,branch]=None
                continue
            x,y=zip(*samples,strict=True)
            vec=DictVectorizer()
            reg=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(x),y)
            routers[k,branch]=vec,reg
    choices=[]
    for s in schedules:
        k=s['rotation'];arms=s['evaluation']['arms']
        branches=[]
        if len(arms)>1 and routers[k,'clean'] is not None:
            for branch in job.BRANCHES:
                vec,reg=routers[k,branch]
                offset=arms[1][branch+'_gain']-arms[0][branch+'_gain']
                branches.append(float(offset+reg.predict(vec.transform([route_features(arms,branch)]))[0]))
        gain=.75*branches[0]+.25*branches[1] if branches else None
        choices.append(dict(key=s['key'],gain=gain,branches=branches,chosen=int(gain is not None and gain>.30),
                            unsupported=len(arms)>1 and not branches))
    with atomic_binary(ROOT/'routers.joblib',replace=False) as f:joblib.dump(routers,f,compress=3)
    atomic_json(ROOT/'choices.json',dict(choices=choices,routers=sha(ROOT/'routers.joblib'),schedule=sha(ROOT/'schedule.json'),
                training=sha(ROOT/'training.json'),protocol=sha(ROOT/'protocol.json')))
    print('Frozen estimated gains and final primary addresses.',flush=True)


def score(args):
    priors,assets,parents,heads=inputs(args)
    schedules=run.prev.read(ROOT/'schedule.json');lock=run.prev.read(ROOT/'choices.json')
    assert all(sha(ROOT/(k+suffix))==lock[k] for k,suffix in [('schedule','.json'),('training','.json'),
               ('routers','.joblib'),('protocol','.json')])
    old=run.prev.read(trial.ROOT/'rows.json')
    assert sha(trial.ROOT/'rows.json')==run.prev.read(trial.ROOT/'scores.json')['rows']
    ref=run.prev.read(trial.ROOT/'prior-to-read-traces.json')
    assert sha(trial.ROOT/'prior-to-read-traces.json')==run.prev.read(trial.ROOT/'pair-verification.json')['traces']
    expected={(tuple(z['key']),z['i'],z['source']) for z in ref}
    outcomes=[];traces=[];units=[];panels=defaultdict(list);checks=Counter()
    for rec,r,s,c,prev in zip(run.records_for_fit(args),parents,schedules,lock['choices'],old,strict=True):
        assert r['key']==s['key']==c['key']==prev['key']
        menu=search.FrameMenu(rec,assets,priors)
        ev=s['evaluation'];h=ev['head'];arm_results=[]
        assert h==(r['rotation']+1)%3
        targets=search.alternatives(menu.pairs,priors,menu.pub.key,heads[h][0])
        factual=[]
        for j,a in enumerate(ev['arms']):
            q=tuple(a['q']);opt,d=menu.at(q)
            pub,one,turn=run.route.locked_record(rec,q)[0].original[0]
            assert len(one)==1 and one[0]['frame_id']==q[0] and set(one[0]['info'])=={q[1]}
            native=run.prev.base.run.base.prev.native
            v=native.read_log(one,q);gold=native.target(turn,pub)
            probes,flags,forecast=search.observed_flags(menu,q,heads[h][0],heads[h][2],heads[h][1],v)
            for name in ('clean_gain','noise_gain','peak'):
                assert abs(forecast[name]-a[name])<1e-11
            o=run.route.run_action(rec,r,opt,probes,assets)
            checks['addresses']+=1
            checks['changed_response_replays']+=job.check_branch_replay(rec,q,assets,probes,v,gold,o['counts'],o['original'])
            if j==0:
                assert o['counts']==prev['options'][0]['scores']['coupled']
            factual.append(flags)
            arm_results.append(o)
        for alt in targets:
            if gold[1][alt.position]!=alt.target: continue
            traces.append(dict(key=r['key'],i=alt.position,target=alt.target,legal=s['legal_count'],
                search=ev['search'][str(alt.position)],chosen=c['chosen'],
                facts=[m[alt.position] for m in factual],addresses=[a['q'] for a in ev['arms']]))
        units.append(dict(key=[(r['key'][0],)],endpoints=r['endpoints']))
        old_point=run.engine.point(prev['options'][0]['scores']['coupled']['candidate'],prev['options'][0]['n'])
        for p,j in [('primary',c['chosen']),('forced',len(arm_results)-1)]:
            o=arm_results[j];n=o['n']
            panels[p].append([*[run.engine.point(o['counts'][a],n) for a in run.ARMS],
                old_point,run.engine.point(o['original']['candidate'],n)])
        outcomes.append(dict(key=r['key'],labels=r['endpoints'],chosen=c['chosen'],options=arm_results))
    assert {(tuple(z['key']),z['i'],z['target']) for z in traces}==expected
    controls=[*run.ARMS[1:],'previous_pair_policy','same_address_without_pair_gate']
    stats={k:run.prev.audit.stats.comparisons(units,np.asarray(m,dtype=float),
          dict(metrics=['state','copy_source'],controls=controls),FAMILY) for k,m in panels.items()}
    atomic_json(ROOT/'rows.json',outcomes)
    atomic_json(ROOT/'case-traces.json',traces)
    atomic_json(ROOT/'scores.json',dict(panels=stats,checks=dict(checks),choices=sha(ROOT/'choices.json'),
                rows=sha(ROOT/'rows.json'),cases=sha(ROOT/'case-traces.json')))
    print(ROOT/'scores.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phase',choices=('all','menu','fit','score'),default='all')
    args=parser.parse_args()
    if args.phase in ('all','menu'):freeze_menu(args)
    if args.phase in ('all','fit'):fit(args)
    if args.phase in ('all','score'):score(args)
