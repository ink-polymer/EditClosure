"""Fit and evaluate a single-read, explicit clue verification channel on the original train folds."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_json,atomic_binary,sha
from . import benchmark_frames_verify_pair_address as routing
from . import edit_closure_frames_owner_clue as model

job,run,trial= routing.job,routing.run,routing.trial
ROOT=routing.ROOT/'direct-owner-clue'
FAMILY=routing.FAMILY+128


def single_cell(rec,q):
    pub,one,turn=run.route.locked_record(rec,q)[0].original[0]
    assert len(one)==1 and one[0]['frame_id']==q[0] and set(one[0]['info'])=={q[1]}
    native=run.prev.base.run.base.prev.native
    return native.read_log(one,q), native.target(turn,pub)


def freeze(args):
    priors,assets,parents,heads=routing.inputs(args)
    atomic_json(ROOT/'protocol.json',dict(code=sha(__file__),model=sha(model.__file__),parent=sha(routing.ROOT/'scores.json'),
        heads=sha(trial.ROOT/'heads.joblib'),inputs=sha(args.inputs),family=FAMILY,
        population='626 rank_fit dialogues only. Cross-fit three disjoint dialogue groups. Upstream training as archived.',
        method='A positive predicate tests whether the returned named slot of this owner contains a canonical affirmative '
        'value of this specific public reference. A non-owner or a corroborating response to the wrong offer is '
        'retained in training. Fit the binary factual response likelihood conditional on three mutually exclusive '
        'referent roles using a logistic model with C=1 and equal total frame weight. Include the known uniform '
        'replacement probability of the predicate. The public paired prior or singleton prior is fixed. Permit only '
        'a positive return for which the owner is uniquely preferred to the starting source by more than .25, '
        'with both registered pre-read margins at most .25. Existing licensed moves take precedence.',
        data='Source-fit role buys one randomly allocated legal owner/slot with an explicit predicate per eligible '
        'frame, or its original read otherwise. Address-fit role randomizes anchor vs maximum predicted true '
        'mixture gain actionable by the trained clue decoder. Its regression targets are the complete system '
        'clean and uniform-mean net source corrections at that one address, relative to the common start. '
        'Source fold, router fold and comparison fold are distinct for a fitted policy. Freeze before scoring.',
        comparators='Same paid field and return for all four arms. State .02, source .25, route .30; 25% uniform '
        'replacement, unchanged frozen MPNet, 500000 paired draws with registered corrections. The clue '
        'ablation retains previous paired gates at the same address. Report separate forced read diagnostic.'))
    records=list(run.records_for_fit(args));source=[];fit_rows=defaultdict(list);source_counts=Counter()
    for rec,r in zip(records,parents,strict=True):
        menu=routing.search.FrameMenu(rec,assets,priors)
        tests=model.candidates(menu);options=sorted(tests) or [tuple(r['q'])]
        j=run.engine.random_index(menu.pub.key,'frames-owner-clue-source-v1',len(options))
        q=options[j]
        source.append(dict(key=r['key'],q=q,options=len(options),tests=len(tests.get(q,[]))))
    atomic_json(ROOT/'source-schedule.json',source)
    source_receipts=[]
    for rec,r,s in zip(records,parents,source,strict=True):
        q=tuple(s['q']);menu=routing.search.FrameMenu(rec,assets,priors)
        tests=model.candidates(menu).get(q,[]);v,gold=single_cell(rec,q)
        checks=[]
        for t in tests:
            g=t.ids.index(gold[1][t.i]);role=model.role_of(t,g);hit=t.clue.column(v)
            fit_rows[r['rotation']].append((model.role_features(t,role),hit,1./len(tests)))
            source_counts[role+('_match' if hit else '_miss')]+=1
            checks.append(dict(i=t.i,role=role,match=hit))
        source_receipts.append(dict(key=s['key'],q=q,labels=checks))
    channels={k:model.fit(fit_rows[k]) for k in range(3)}
    atomic_json(ROOT/'source-training.json',dict(totals=dict(source_counts),logs=source_receipts))
    with atomic_binary(ROOT/'channels.joblib',replace=False) as f:joblib.dump(channels,f,compress=3)
    schedule=[]
    for rec,r in zip(records,parents,strict=True):
        menu=routing.search.FrameMenu(rec,assets,priors);anchor=tuple(r['q']);k=r['rotation']
        assert list(menu.pub.key)==r['key']
        ev=model.plan(menu,channels[(k+1)%3],heads[(k+1)%3][0],anchor)
        train=model.plan(menu,channels[(k-1)%3],heads[(k-1)%3][0],anchor)
        j=run.engine.random_index(menu.pub.key,'frames-owner-clue-router-v1',len(train))
        schedule.append(dict(key=r['key'],rotation=k,evaluation=ev,train=train,j=j))
    atomic_json(ROOT/'schedule.json',schedule)
    examples=defaultdict(list);rewards=[]
    for rec,r,s in zip(records,parents,schedule,strict=True):
        arms=s['train']
        if len(arms)==1:continue
        j=s['j'];k=r['rotation'];h=(k-1)%3;q=tuple(arms[j]['q']);menu=routing.search.FrameMenu(rec,assets,priors)
        opt,probes,_,_=model.evaluate_at(menu,q,heads[h],channels[h])
        _,truth=single_cell(rec,q)
        center=sum(bool(y) and y==priors[menu.pub.key,i]['start'] for i,y in enumerate(truth[1]))
        out=run.route.run_action(rec,r,opt,probes,assets);c=out['counts']['candidate']
        values=[Fraction(c[0][1])-center,Fraction(c[1][1],out['n'])-center]
        for branch,reward in zip(job.BRANCHES,values,strict=True):
            examples[k,branch].append((job.features(arms,branch),(2 if j else -2)*(float(reward)-arms[j][branch+'_gain'])))
        rewards.append(dict(key=r['key'],q=q,j=j,center=center,n=out['n'],counts=c,reward=list(map(str,values))))
    routers={}
    for k in range(3):
        for branch in job.BRANCHES:
            logs=examples[(k+2)%3,branch]
            if logs:
                x,y=zip(*logs,strict=True);vec=DictVectorizer()
                reg=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(x),y)
                routers[k,branch]=vec,reg
            else:routers[k,branch]=None
    choices=[]
    for s in schedule:
        a=s['evaluation'];k=s['rotation'];pred=[]
        if len(a)==2 and routers[k,'clean'] is not None:
            for branch in job.BRANCHES:
                vec,reg=routers[k,branch]
                pred.append(float(a[1][branch+'_gain']-a[0][branch+'_gain']+
                    reg.predict(vec.transform([job.features(a,branch)]))[0]))
        g=.75*pred[0]+.25*pred[1] if pred else None
        choices.append(dict(key=s['key'],estimates=pred,gain=g,chosen=int(g is not None and g>.30),
                            unsupported=len(a)>1 and not pred))
    atomic_json(ROOT/'reward-training.json',rewards)
    with atomic_binary(ROOT/'routers.joblib',replace=False) as f:joblib.dump(routers,f,compress=3)
    receipts={f:sha(ROOT/f) for f in ('protocol.json','source-schedule.json','source-training.json','channels.joblib',
                                      'schedule.json','reward-training.json','routers.joblib')}
    atomic_json(ROOT/'choices.json',dict(choices=choices,receipts=receipts))
    print('Frozen owner clue, purchased-address schedules and net-correction router.',flush=True)


def fair_replay(rec,opt,probes,original_probes,before,output,assets,v,gold,details):
    """Leave unrelated TripPy coordinates intact when this experiment supplies a new posterior."""
    q=opt['q'];alpha=assets[5].get(q[1],{()});deltas=np.zeros((2,2),int);checks=Counter()
    if not any(b.delta[1]>.25 for b,_ in details.values()):
        return output['trippy_mpnet'],checks
    decode=job.verifier.direct_decoder(rec,q,assets)
    for value in alpha|{v}:
        active={i for i,(b,_) in details.items() if b.delta[b.field.column(value)]>.25 and
                (i not in original_probes or original_probes[i].delta[original_probes[i].field.column(value)]<=.25)}
        if not active:continue
        checks['newly_licensed_responses']+=1
        old=decode(value,original_probes)['trippy_mpnet']
        new=decode(value,probes)['trippy_mpnet']
        dst=list(old[1])
        for i in active:
            b=probes[i]
            dst[i]=int(b.predicted[b.field.column(value)])
        checks['unlicensed_raw_moves']+=sum(i not in active and a!=b for i,(a,b) in enumerate(zip(old[1],new[1],strict=True)))
        checks['licensed_raw_map_mismatches']+=sum(dst[i]!=new[1][i] for i in active)
        # The same-start adaptation retains its own state decoder. Receive the new source
        # distribution only at positions with a newly licensed crossing, using its MAP.
        a=run.prev.audit.count(old,q,value,gold)[0];b=run.prev.audit.count((old[0],dst),q,value,gold)[0]
        deltas+=np.outer([value==v,value in alpha],np.subtract(b,a))
    return (np.array(before['trippy_mpnet'])+deltas).tolist(),checks


def score(args):
    priors,assets,parents,heads=routing.inputs(args)
    lock=run.prev.read(ROOT/'choices.json');assert all(sha(ROOT/k)==v for k,v in lock['receipts'].items())
    channels=joblib.load(ROOT/'channels.joblib');schedule=run.prev.read(ROOT/'schedule.json')
    previous=run.prev.read(routing.ROOT/'rows.json')
    assert sha(routing.ROOT/'rows.json')==run.prev.read(routing.ROOT/'scores.json')['rows']
    units=[];panels=defaultdict(list);rows=[];checks=Counter();actual_moves=[]
    source=run.prev.read(ROOT/'source-schedule.json');validation=[];cases=[]
    old_cases=run.prev.read(routing.ROOT/'case-traces.json')
    keys={(tuple(z['key']),z['i'],z['target']) for z in old_cases}
    for rec,r,s,c,last,logged in zip(run.records_for_fit(args),parents,schedule,lock['choices'],previous,source,strict=True):
        assert r['key']==s['key']==c['key']==last['key']==logged['key']
        h=(r['rotation']+1)%3;menu=routing.search.FrameMenu(rec,assets,priors)
        tests=model.candidates(menu);prior=model.paired_priors(menu,heads[h][0])
        sq=tuple(logged['q']);read,truth=single_cell(rec,sq)
        for t in tests.get(sq,[]):
            b,z=model.probe(t,prior[t.i],np.asarray(priors[menu.pub.key,t.i]['p']),channels[h])
            match=t.clue.column(read);correct=t.ids[t.owner]==truth[1][t.i]
            validation.append(dict(key=r['key'],fold=r['rotation'],q=sq,i=t.i,match=match,correct=correct,
                                   licensed=z['licensed'],hit_mass=z['clean_hit']))
        if any((menu.pub.key,i,y) in keys for i,y in enumerate(truth[1])):
            all_details={q:model.assess(tests,menu,prior,channels[h],q) for q in tests}
            for i,y in enumerate(truth[1]):
                if (menu.pub.key,i,y) not in keys:continue
                applicable=[(q,d[i][1]) for q,d in all_details.items() if q[0]==y and i in d]
                cases.append(dict(key=r['key'],i=i,y=y,testable=len(applicable),can_license=sum(x['licensed'] for _,x in applicable)))
        opts=[]
        for j,a in enumerate(s['evaluation']):
            q=tuple(a['q'])
            opt,probes,old,d=model.evaluate_at(menu,q,heads[h],channels[h])
            v,gold=single_cell(rec,q)
            o=run.route.run_action(rec,r,opt,probes,assets)
            # score_at accepts the archived JSON address representation.
            base,_=job.decoder.score_at(rec,opt,old,dict(o,q=list(q)),assets)
            checks['addresses']+=1
            checks['raw_replayed_responses']+=job.check_branch_replay(rec,q,assets,probes,v,gold,o['counts'],o['original'])
            raw_trip=o['counts']['trippy_mpnet']
            fair,flags=fair_replay(rec,opt,probes,old,base,o['counts'],assets,v,gold,d)
            checks.update(flags)
            for i,(b,z) in d.items():
                if (z['licensed'] and b.field.column(v) and
                    (i not in old or old[i].delta[old[i].field.column(v)]<=.25)):
                    actual_moves.append(dict(key=r['key'],i=i,q=q,primary=j==c['chosen'],
                        forced=j==len(s['evaluation'])-1,inc=priors[menu.pub.key,i]['start'],
                        source=q[0],gold=gold[1][i]))
            o['counts']['trippy_mpnet']=fair
            opts.append(dict(q=q,n=o['n'],counts=o['counts'],without=base['candidate'],legacy_trip=raw_trip))
        prev=last['options'][last['chosen']]
        oldpoint=run.engine.point(prev['counts']['candidate'],prev['n'])
        units.append(dict(key=[(r['key'][0],)],endpoints=r['endpoints']))
        for panel,j in [('primary',c['chosen']),('forced',len(opts)-1)]:
            o=opts[j];n=o['n']
            panels[panel].append([*[run.engine.point(o['counts'][arm],n) for arm in run.ARMS],oldpoint,
                run.engine.point(o['without'],n),run.engine.point(o['legacy_trip'],n)])
        rows.append(dict(key=r['key'],labels=r['endpoints'],chosen=c['chosen'],options=opts))
    assert {(tuple(z['key']),z['i'],z['y']) for z in cases}==keys
    controls=[*run.ARMS[1:],'previous_pair_policy','same_address_without_clue','legacy_trip_replay']
    summary={k:run.prev.audit.stats.comparisons(units,np.asarray(x,dtype=float),
        dict(metrics=['state','copy_source'],controls=controls),FAMILY) for k,x in panels.items()}
    for name,value in [('rows',rows),('factual-moves',actual_moves),('common-cases',cases),('source-validation',validation)]:
        atomic_json(ROOT/(name+'.json'),value)
    atomic_json(ROOT/'scores.json',dict(panels=summary,checks=dict(checks),score_code=sha(__file__),choices=sha(ROOT/'choices.json'),
        data={name:sha(ROOT/(name+'.json')) for name in ('rows','factual-moves','common-cases','source-validation')}))
    print(ROOT/'scores.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phase',choices=('all','freeze','score'),default='all')
    args=parser.parse_args()
    if args.phase in ('all','freeze'):freeze(args)
    if args.phase in ('all','score'):score(args)
