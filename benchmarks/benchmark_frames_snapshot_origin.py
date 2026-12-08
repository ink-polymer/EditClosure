"""Cross-fit a writer-based one-read channel and an end-to-end address reward on Frames."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import certify_frames_reference_veto as veto
from . import edit_closure_frames_snapshot_origin as model
from . import edit_closure_frames_data as data


previous=veto.job
route,prev,engine,study=previous.route,previous.prev,previous.engine,previous.study
ROOT=previous.ROOT.parent/'snapshot-origin-continuous'
FAMILY=veto.FAMILY+512
ARMS=previous.ARMS
SALT='frames-snapshot-origin-read-20261207'


def records_for_fit(args):
    corpus=data.original(args.archive)
    for frame,addr,sensors,(writes,parents) in prev.audit.records(args.inputs):
        d,t=frame.original[0][0].key
        yield frame,addr,sensors,(model.PublicWrites(writes,corpus[d]['turns'][:t]),parents)


def inputs(args):
    roster=engine.run.ranking.check_inputs(args)
    src=engine.run.ranking.ROOT/'public-priors.json'
    assert sha(src)==prev.read(engine.run.ranking.ROOT/'public-scores.json')['priors']
    infos={(tuple(r['key']),r['i']):{s:r[s] for s in ('ids','p','fold','start')} for r in prev.read(src)}
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),
            joblib.load(study.PARENT/'heads.joblib'))
    parents=prev.read(prev.old.ROOT/'rows.json')
    return roster,infos,assets,parents


def load_menus(records,infos,assets,parents,roster):
    menus=[];schedule=[]
    for rec,row,key in zip(records,parents,roster,strict=True):
        pub=rec[0].original[0][0]
        assert list(pub.key)==key==row['key']
        options=model.options(rec,tuple(row['q']),assets,infos)
        j=engine.random_index(pub.key,SALT,len(options))
        schedule.append(dict(key=key,rotation=row['rotation'],j=j,options=[o['q'] for o in options]))
        menus.append(options)
    return menus,schedule


def freeze(args):
    roster,infos,assets,parents=inputs(args)
    protocol=dict(code=sha(__file__),model=sha(model.__file__),inputs=sha(args.inputs),
        baseline=sha(prev.old.ROOT/'scores.json'),prior=sha(engine.run.ranking.ROOT/'public-priors.json'),
        reference=sha(previous.ROOT/'veto-ceiling.json'),fold='rank_fit only',family=FAMILY,
        proposal='All legal addresses compete to verify either a publicly observed tagged writer or an offer '
                 'which captured that value. At a fork only pre-birth parent writes can be inherited. An '
                 'unaddressed write, unknown value, or empty value cannot license a new origin. '
                 'Tracked fields must have continuous public key presence from the attributed write, '
                 'including across each fork; reintroduced keys require new evidence.',
        training='Randomly log one original or writer-nominated address per frame. Learn the source-conditional '
                 'concrete report channel on one rotation, fit the address residual on another rotation from '
                 'the actual complete-decoder net correct source count relative to the same public start, '
                 'evaluate on the third. Historical upstream heads keep their previous fit history.',
        gate='A legal nonzero writer or snapshot holder must be MAP after the read and cross the original '
             '0.25 source margin. Use original 0.02 state guard, 0.30 address threshold, original MPNet, '
             '25% uniform replacement and 500000 paired dialogue bootstrap samples.')
    atomic_json(ROOT/'protocol.json',protocol)
    records=list(records_for_fit(args))
    menus,schedule=load_menus(records,infos,assets,parents,roster)
    atomic_json(ROOT/'schedule.json',schedule)
    samples=defaultdict(list);logs=[]
    for rec,opts,decision in zip(records,menus,schedule,strict=True):
        j=decision['j'];a=opts[j];q=a['q']
        pub,one,turn=route.locked_record(rec,q)[0].original[0]
        assert len(one)==1 and one[0]['frame_id']==q[0] and set(one[0]['info'])=={q[1]}
        native=prev.base.run.base.prev.native
        v=native.read_log(one,q)
        y=native.target(turn,pub)[1]
        for i,t in a['tests'].items():
            samples[decision['rotation']].append((t['x'],t['h'],t['p'],t['nu'],t['ids'].index(y[i]),
                                                   t['c'].column(v),1/len(a['tests'])))
        logs.append(dict(key=decision['key'],address=q,factual=v,
                         center=sum(bool(z) and z==infos[pub.key,i]['start'] for i,z in enumerate(y))))
    gates={k:route.donor.channel.train(samples[k]) for k in range(3)}
    training=defaultdict(list);frozen=[];routers={}
    for rec,r,options,c,log in zip(records,parents,menus,schedule,logs,strict=True):
        if len(options)==1:continue
        k=r['rotation'];head=(k-1)%3;j=c['j']
        forecasts=[model.proposals(a,gates[head]) for a in options]
        result=route.run_action(rec,r,options[j],forecasts[j][0],assets)
        reward=engine.point(result['counts']['candidate'],result['n'])[1]-log['center']
        left,right=[f[1] for f in forecasts]
        residual=(2 if j else -2)*(float(reward)-forecasts[j][1]['gain'])
        training[k].append((route.action_features(left,right),residual))
        log.update(reward=str(reward),counts=result['counts'],n=result['n'],head=head,residual=residual)
    atomic_json(ROOT/'training.json',logs)
    for k in range(3):
        fit=(k+2)%3
        vec=DictVectorizer()
        x,y=zip(*training[fit],strict=True)
        ridge=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(x),y)
        routers[k]=vec,ridge
    for r,opts in zip(parents,menus,strict=True):
        k=r['rotation'];estimate=None
        if len(opts)==2:
            a,b=[model.proposals(o,gates[(k+1)%3])[1] for o in opts]
            vec,model_head=routers[k]
            estimate=float(b['gain']-a['gain']+model_head.predict(vec.transform([route.action_features(a,b)]))[0])
        frozen.append(dict(key=r['key'],prediction=estimate,chosen=int(estimate is not None and estimate>.30)))
    with atomic_binary(ROOT/'heads.joblib',replace=False) as f:joblib.dump((gates,routers),f,compress=3)
    atomic_json(ROOT/'choices.json',dict(choices=frozen,head=sha(ROOT/'heads.joblib'),training=sha(ROOT/'training.json'),
                schedule=sha(ROOT/'schedule.json'),protocol=sha(ROOT/'protocol.json')))
    print('Frozen source models and address choices',flush=True)


def score(args):
    roster,infos,assets,parents=inputs(args)
    lock=prev.read(ROOT/'choices.json')
    for name,path in [('protocol','protocol.json'),('head','heads.joblib'),('training','training.json'),
                      ('schedule','schedule.json')]:
        assert lock[name]==sha(ROOT/path)
    gates,_=joblib.load(ROOT/'heads.joblib')
    schedule=prev.read(ROOT/'schedule.json'); logs=prev.read(ROOT/'training.json')
    earlier=prev.read(route.ROOT/'public.json')
    observations={tuple(r['key']):r['details'] for r in prev.read(prev.ROOT/'source-opportunities/observations.json')}
    rows=[];counts=Counter();units=[];primary=[];forced=[];source_trace=[]
    for rec,r,c,assignment,logged,prior_menu,key in zip(records_for_fit(args),parents,lock['choices'],
                schedule,logs,earlier,roster,strict=True):
        assert r['key']==c['key']==assignment['key']==logged['key']==prior_menu['key']==key
        pub=study.design.public_record(rec)[0].original[0][0];k=r['rotation']
        opts=model.options(rec,tuple(r['q']),assets,infos)
        assert [list(o['q']) for o in opts]==assignment['options']
        info=[infos[pub.key,i] for i in range(len(pub.links))]
        references=previous.language.describe(pub,info)
        old_pool=defaultdict(set)
        for old in prior_menu['options']:
            for idx,t in old['tests'].items():
                i=int(idx)
                old_pool[i].update([t['alt'],t['start']])
                old_pool[i].update(f for f,roles in zip(references[i].ids,references[i].roles,strict=True)
                                   if 'affirmed' in roles or 'same_annotated_value' in roles)
        outcomes=[]
        for a in opts:
            probes,_=model.proposals(a,gates[(k+1)%3])
            o=route.run_action(rec,r,a,probes,assets)
            q=a['q']
            one=route.locked_record(rec,q)[0].original[0][1]
            factual=prev.base.run.base.prev.native.read_log(one,q)
            if list(q)==logged['address'] and 'reward' in logged:
                # Training and cross-fitted evaluation use distinct source heads.
                assert logged['head']!=(k+1)%3 and tuple(logged['factual'])==factual
            o['permitted']=sum(bool((b.delta>.25).any()) for b in probes.values())
            outcomes.append(o)
            for z in observations.get(pub.key,()):
                if z['right_methods']:continue
                i=z['position'];y=z['source'];t=a['tests'].get(i)
                available=t is not None and t['allowed'][t['ids'].index(y)].any()
                factual_support=t is not None and t['allowed'][t['ids'].index(y),t['c'].column(factual)]
                licensed=t is not None and probes[i].predicted[t['c'].column(factual)]==y and probes[i].delta[t['c'].column(factual)]>.25
                source_trace.append(dict(key=key,i=i,q=q,old=y in old_pool[i],any_response=bool(available),
                                         factual=bool(factual_support),licensed=bool(licensed)))
        counts['new_address_outside_old']+=int(len(opts)==2 and list(opts[1]['q']) not in
                                              [a['q'] for a in prior_menu['options']])
        for matrix,j in ((primary,c['chosen']),(forced,len(opts)-1)):
            o=outcomes[j];n=o['n']
            matrix.append([*[engine.point(o['counts'][a],n) for a in ARMS],
                          engine.point(r['counts']['candidate'],r['alphabet']),
                          engine.point(o['original']['candidate'],n)])
        rows.append(dict(key=key,labels=r['endpoints'],chosen=c['chosen'],options=outcomes))
        units.append(dict(key=[(key[0],)],endpoints=r['endpoints']))
    atomic_json(ROOT/'rows.json',rows)
    atomic_json(ROOT/'coverage.json',source_trace)
    controls=[*ARMS[1:],'retained_system','same_address_without_origin']
    def paired(matrix):
        return prev.audit.stats.comparisons(units,np.array(matrix,dtype=float),
                         dict(metrics=['state','copy_source'],controls=controls),FAMILY)
    atomic_json(ROOT/'scores.json',dict(primary=paired(primary),forced=paired(forced),counts=dict(counts),
                    choices=sha(ROOT/'choices.json'),rows=sha(ROOT/'rows.json'),coverage=sha(ROOT/'coverage.json')))
    print(ROOT/'scores.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--phase',choices=('freeze','score','all'),default='all')
    args=parser.parse_args()
    if args.phase in ('freeze','all'):freeze(args)
    if args.phase in ('score','all'):score(args)
