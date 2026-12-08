"""Fit, lock and compare a single read for inform, affirm, negate and request links."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from experiments.io import atomic_json, atomic_binary, sha
from . import edit_closure_frames_reply_evidence as model
from . import audit_frames_value_projection as projection

run,prev=projection.run,projection.prev
ROOT=projection.ROOT/'reply-acts'
FAMILY=projection.FAMILY+128
ARMS=run.ARMS
point=projection.calibration.evaluator.point


def random_index(key,salt,n):
    seed=int.from_bytes(sha256(f'{salt}/{key[0]}/{key[1]}'.encode()).digest()[:16],'big')
    return int(np.random.default_rng(seed).integers(n))


def regression_features(m):
    a,b=m['arms']
    return dict(origin=a['q'][1],alternative=b['q'][1],same_owner=a['q'][0]==b['q'][0],a=a['estimate'],
                b=b['estimate'],a_priority=a['priority'],b_priority=b['priority'],
                alternative_cues=b['cue'],alternative_offers=b['partner'],slots=np.log1p(m['pool']))


def fit_channel(records,menus):
    public=defaultdict(list);source=defaultdict(list);receipts=[]
    for rec,m in zip(records,menus,strict=True):
        frame=rec[0];pub,past,turn=frame.original[0];k=m['k'];pool=model.questions(frame,rec[3])
        anchor=tuple(m['q']);keys=list(pool)
        q=keys[random_index(pub.key,'reply-act-channel',len(keys))] if keys else anchor
        use=[]
        if q in pool:
            truth=prev.base.run.base.prev.native.target(turn,pub)[1]
            observed=prev.base.run.base.prev.native.read_log(past,q);spec=pool[q]
            z=spec.column(observed);ids=frame.original[2][1][2]
            use=[i for i,l in enumerate(pub.links) if l.action in model.ACTIONS]
            for i in use:
                x,cond=model.design(rec,spec,i)
                source[k].append((cond[ids.index(truth[i])],z,1/len(use)))
            public[k].append((x,z,1.))
        receipts.append(dict(key=pub.key,q=q,rotation=k,used=len(use)))
    heads={k:(run.model.fit_logit(public[k]),run.model.fit_logit(source[k])) for k in range(3)}
    return heads,receipts


def main():
    cli=ArgumentParser(description=__doc__)
    for x in ('inputs','archive','weights','cache'):
        cli.add_argument('--'+x,required=True,type=Path)
    cli.add_argument('stage',choices=('fit','menu','log','route','score'))
    args=cli.parse_args()
    proto=dict(code=sha(__file__),model=sha(model.__file__),previous=sha(projection.ROOT/'verification.json'),
               actions=list(model.ACTIONS),family=FAMILY,draws=500000,
               thresholds=prev.read(projection.ROOT/'protocol.json')['thresholds'],
               method='One returned value gives the joint outcome of two observable propositions: signed match to a current public reference cue and identity match to a field written in the preceding wizard turn. Fit the association with source identity and the marginal report law from the same one uniform eligible address per channel-training frame. Each response is shared by all current references; their total training weight per frame is one. Test new moves only on the four named acts, with matched public priors and shared source scores. An empty proposal leaves the frozen predecessor at that address unchanged.',
               assignment='For evaluation rotation k use only (k+1)%3 to fit its read channel, and only (k+2)%3 to train a signed net-utility router. The router sees one randomized anchor-or-alternative address with complete-system expected correct sources minus same-address locked count, including zeros and negative rewards. Use Ridge with regularization 3 and the logged assignment residual. Change the default address only for predicted gain above 0.30. The preselected alternative alone is a separate diagnostic. Original rank_fit and frozen MPNet; inherited heads retain original fit history.')
    if args.stage=='fit':atomic_json(ROOT/'protocol.json',proto)
    else:assert prev.read(ROOT/'protocol.json')==proto
    roster=run.ranking.check_inputs(args)
    if args.stage=='route':
        menus=prev.read(ROOT/'menus.json');logs=prev.read(ROOT/'logs.json');lock=prev.read(ROOT/'log-lock.json')
        assert sha(ROOT/'logs.json')==lock['logs'] and sha(ROOT/'menus.json')==lock['menu']
        mindex={(tuple(m['key']),m['head']):m for m in menus}
        out=[];models={}
        for test in range(3):
            head=(test+1)%3;other=(test+2)%3
            tr=[r for r in logs if r['k']==other and r['head']==head]
            te=[m for m in menus if m['k']==test and m['head']==head]
            assert {r['key'][0] for r in tr}.isdisjoint(m['key'][0] for m in te)
            vec=DictVectorizer()
            X=[];y=[]
            for r in tr:
                m=mindex[tuple(r['key']),head];a=r['action']
                X.append(regression_features(m));y.append((4*a-2)*(r['reward']-m['arms'][a]['estimate']))
            reg=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(X),y)
            models[test]=vec,reg
            for m in te:
                b=0.
                if len(m['arms'])>1:
                    b=reg.predict(vec.transform([regression_features(m)]))[0]+m['arms'][1]['estimate']-m['arms'][0]['estimate']
                act=int(b>.30);out.append(dict(key=m['key'],k=test,head=head,q=m['arms'][act]['q'],index=act,pred=float(b)))
        by_key={tuple(r['key']):r for r in out};choices=[by_key[tuple(key)] for key in roster]
        with atomic_binary(ROOT/'routers.joblib',replace=False) as f:joblib.dump(models,f)
        atomic_json(ROOT/'choices.json',choices)
        atomic_json(ROOT/'decision-lock.json',dict(choices=sha(ROOT/'choices.json'),router=sha(ROOT/'routers.joblib'),log=sha(ROOT/'log-lock.json')))
        return
    records=list(prev.audit.records(args.inputs))
    previous=prev.read(prev.old.ROOT/'rows.json')
    assert [list(r[0].original[0][0].key) for r in records]==roster==[r['key'] for r in previous]
    original=[dict(key=r['key'],k=r['rotation'],q=r['q']) for r in previous]
    if args.stage=='fit':
        heads,receipts=fit_channel(records,original)
        with atomic_binary(ROOT/'heads.joblib',replace=False) as f:joblib.dump(heads,f)
        atomic_json(ROOT/'channel-reads.json',receipts)
        atomic_json(ROOT/'fit-lock.json',dict(weights=sha(ROOT/'heads.joblib'),reads=sha(ROOT/'channel-reads.json')))
        return
    assert sha(ROOT/'heads.joblib')==prev.read(ROOT/'fit-lock.json')['weights']
    heads=joblib.load(ROOT/'heads.joblib')
    h,_,reader,_,fitted=prev.audit.training.inputs(args);vocab={s:set(a) for s,a in h[0][-1].items()}
    ref={(tuple(r['key']),r['i']):{x:r[x] for x in ('p','start')} for r in prev.read(run.ranking.ROOT/'public-priors.json')}
    if args.stage=='menu':
        menus=[]
        for rec,m in zip(records,original,strict=True):
            pool=model.questions(rec[0],rec[3]);anchor=tuple(m['q'])
            for head in ((m['k']+1)%3,(m['k']+2)%3):
                def public_action(q):
                    s=pool.get(q);value=model.probe(rec,s,ref,heads[head],vocab.get(q[1],{()}))[1]
                    return dict(q=q,estimate=value,priority=s.priority if s else 0.,cue=bool(s and s.cue),partner=bool(s and s.offer))
                arms=[public_action(anchor)]
                alt=max((public_action(q) for q in pool if q!=anchor),key=lambda a:(a['estimate'],a['priority']),default=None)
                if alt:arms.append(alt)
                menus.append(dict(**m,head=head,pool=len(pool),arms=arms))
        atomic_json(ROOT/'menus.json',menus)
        atomic_json(ROOT/'menu-lock.json',dict(menu=sha(ROOT/'menus.json'),fit=sha(ROOT/'fit-lock.json')))
        return
    assert sha(ROOT/'menus.json')==prev.read(ROOT/'menu-lock.json')['menu']
    menus={(tuple(m['key']),m['head']):m for m in prev.read(ROOT/'menus.json')}
    native=joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    state=joblib.load(prev.base.old.PARENT/'snapshot-head.joblib')
    saved=joblib.load(prev.old.ROOT/'models.joblib')
    if args.stage=='score':
        choices=prev.read(ROOT/'choices.json');assert sha(ROOT/'choices.json')==prev.read(ROOT/'decision-lock.json')['choices']
    rows=[]; logs=[]
    for no,(rec,r) in enumerate(zip(records,previous,strict=True)):
        frame=rec[0];pub=frame.original[0][0];k=r['rotation']
        head=(k+(1 if args.stage=='score' else 2))%3
        m=menus[pub.key,head];arms=m['arms'];pool=model.questions(frame,rec[3])
        def at(a):
            q=tuple(arms[a]['q']);alpha=vocab.get(q[1],{()})
            spec=pool.get(q)
            sensors=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
            base=r['counts'] if a==0 else prev.old.result_for(rec,q,{q:sensors},h,fitted,reader,state,*saved[k][:2],vocab)['counts']['full']
            options,val=model.probe(rec,spec,ref,heads[head],alpha);assert abs(val-arms[a]['estimate'])<1e-10
            cc,diag=run.fit.add_branch(rec,q,options,base,h,fitted,reader,state,sensors,saved[k],alpha) if options else (base,{})
            return dict(q=q,n=len(alpha),counts={t:cc[t] for t in ARMS},previous=base['candidate'],diag=dict(diag))
        if args.stage=='log':
            if len(arms)<2:continue
            a=random_index(pub.key,'reply-act-route',2);o=at(a);n=o['n'];cc=o['counts']
            reward=point(cc['candidate'],n)[1]-point(cc['fixed_plan'],n)[1]
            logs.append(dict(key=pub.key,k=k,head=head,action=a,q=o['q'],reward=float(reward),fraction=str(reward)))
        else:
            d=choices[no];assert d['key']==list(pub.key) and d['head']==head
            trial=d['index'];alt=len(arms)-1
            panels={a:at(a) for a in set((trial,alt))}
            assert list(panels[trial]['q'])==d['q']
            rows.append(dict(key=pub.key,labels=r['endpoints'],chosen=panels[trial],forced=panels[alt],
                             old_anchor=r['counts']['candidate'],old_n=r['alphabet']))
    if args.stage=='log':
        atomic_json(ROOT/'logs.json',logs)
        atomic_json(ROOT/'log-lock.json',dict(logs=sha(ROOT/'logs.json'),menu=sha(ROOT/'menus.json')))
        return
    atomic_json(ROOT/'rows.json',rows);results={}
    units=[dict(key=[(r['key'][0],)],endpoints=r['labels']) for r in rows]
    for scenario in ('chosen','forced'):
        values=[];counts=Counter()
        for r in rows:
            a=r[scenario];n=a['n']
            values.append([*[point(a['counts'][t],n) for t in ARMS],point(a['previous'],n),point(r['old_anchor'],r['old_n'])])
            counts.update(a['diag'])
        results[scenario]=dict(observed_source_changes=counts,scores=prev.audit.stats.comparisons(units,np.asarray(values,dtype=float),
             dict(metrics=['state','copy_source'],controls=[*ARMS[1:],'previous_same_address','previous_anchor']),FAMILY))
    atomic_json(ROOT/'scores.json',dict(results=results,rows=sha(ROOT/'rows.json'),choices=sha(ROOT/'choices.json'),
                switched=sum(x['index']>0 for x in choices), max_forecast=max(x['pred'] for x in choices)))
    print('Completed reply act experiment',flush=True)


if __name__=='__main__':
    main()
