"""One-read selection using simulated terminal plans and randomized, label-assisted rewards."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_json,atomic_binary,sha
from . import edit_closure_frames_plan_value as design
from . import compare_frames_reply_objectives as prior

engine, prev, model=design.engine,design.prev,design.model
PARENT=design.posterior.ROOT
ROOT=PARENT/'plan-value'
FAMILY=prior.FAMILY+128
ARMS=engine.ARMS


def inputs(args):
    h,_,reader,_,fitted=prev.audit.training.inputs(args)
    native=joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    saved=joblib.load(prev.old.ROOT/'models.joblib')
    vocab={s:set(a) for s,a in h[0][-1].items()}
    ref={(tuple(r['key']),r['i']):{x:r[x] for x in ('p','start')} for r in prev.read(engine.run.ranking.ROOT/'public-priors.json')}
    return h,reader,fitted,native,saved,vocab,ref


def build_public(args,roster,original):
    h,_,fitted,native,saved,vocab,ref=inputs(args)
    heads=joblib.load(PARENT/'heads.joblib')
    rows=[]
    for rec,r,key in zip(prev.audit.records(args.inputs),original,roster,strict=True):
        frame=rec[0];pub=frame.original[0][0];k=r['rotation'];anchor=tuple(r['q'])
        assert list(pub.key)==key==r['key']
        pool=model.questions(frame,rec[3])
        alternatives=[q for q in pool if q!=anchor]
        if not alternatives:
            for head in ((k+1)%3,(k+2)%3):
                rows.append(dict(key=key,k=k,head=head,arms=[dict(q=anchor)],pool=len(pool)))
            continue
        generator=design.Forecaster(rec,(h,fitted,native,saved[k],vocab),ref)
        for head in ((k+1)%3,(k+2)%3):
            a=generator.predict(anchor,heads[head])
            options=[generator.predict(q,heads[head]) for q in alternatives]
            by_gate=max(options,key=lambda t:(t['proposal'],t['priority']))
            by_plan=max(options,key=lambda t:(t['value'],t['priority']))
            arms=[a,by_gate]
            if by_plan['q']!=by_gate['q']:arms.append(by_plan)
            rows.append(dict(key=key,k=k,head=head,arms=arms,by_gate=by_gate['q'],by_plan=by_plan['q'],
                             pool=len(pool),ids=list(generator.ids),start=list(generator.start),
                             actions=[l.action for l in pub.links]))
    atomic_json(ROOT/'public.json',rows)
    atomic_json(ROOT/'public-lock.json',dict(public=sha(ROOT/'public.json'),model=sha(PARENT/'heads.joblib'),
                                            receipt=sha(ROOT/'protocol.json')))


def feature(m,j):
    base,b=m['arms'][0],m['arms'][j]
    x=dict(a=base['q'][1],b=b['q'][1],same_owner=base['q'][0]==b['q'][0],n_links=len(m['actions']),
           n_addresses=np.log1p(m['pool']),alt_plan=b['q']==m['by_plan'],alt_gate=b['q']==m['by_gate'])
    for tag,row in [('base',base),('alt',b)]:
        for key in ('value','correct','harm','proposal','cue','offer','priority'):
            x[tag+'_'+key]=row[key]
    return x


def replay(rec,old,q,head,assets):
    h,reader,fitted,native,saved,vocab,ref,state,heads=assets
    frame=rec[0];k=old['rotation'];alpha=vocab.get(q[1],{()})
    sensors=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
    base=old['counts'] if list(q)==old['q'] else prev.old.result_for(rec,q,{q:sensors},h,fitted,reader,state,*saved[k][:2],vocab)['counts']['full']
    spec=model.questions(frame,rec[3]).get(q)
    opts,_=model.probe(rec,spec,ref,heads[head],alpha)
    cc,d=engine.run.fit.add_branch(rec,q,opts,base,h,fitted,reader,state,sensors,saved[k],alpha) if opts else (base,{})
    return dict(q=q,n=len(alpha),counts={a:cc[a] for a in ARMS},factual_changes=dict(d))


def logged(args,roster,original,public):
    assets=(*inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(PARENT/'heads.joblib'))
    logs=[]
    for rec,r,key in zip(prev.audit.records(args.inputs),original,roster,strict=True):
        k=r['rotation'];head=(k+2)%3;pub,_,turn=rec[0].original[0]
        m=public[tuple(key),head];arms=m['arms'];n=len(arms)
        if n==1:continue
        j=engine.random_index(pub.key,'terminal-plan-route-20261207',n)
        q=tuple(arms[j]['q']); obs=replay(rec,r,q,head,assets)
        cc=obs['counts'];alphabet=obs['n'];gold=prev.base.run.base.prev.native.target(turn,pub)[1]
        frozen=sum(bool(g) and g==v for g,v in zip(gold,m['start'],strict=True))
        assert cc['fixed_plan'][0][1]==frozen and cc['fixed_plan'][1][1]==alphabet*frozen
        ctr=[sum(a['effects'][i][m['ids'].index(g)] for i,g in enumerate(gold) if g) for a in arms]
        exact=engine.point(cc['candidate'],alphabet)[1]-frozen
        logs.append(dict(key=key,k=k,head=head,action=j,q=q,reward=float(exact),exact=str(exact),model_given_labels=ctr,
                         source_labels=list(gold),observed_counts=cc['candidate'],n=alphabet,frozen_hits=frozen))
    atomic_json(ROOT/'one-read.json',logs)
    atomic_json(ROOT/'log-lock.json',dict(logs=sha(ROOT/'one-read.json'),public=sha(ROOT/'public-lock.json')))


def fit_routes(menus,logs):
    models={};choices=[]
    for k in range(3):
        head=(k+1)%3
        fit=[m for m in menus if m['head']==head and m['k']==(k+2)%3 and len(m['arms'])>1]
        test=[m for m in menus if m['head']==head and m['k']==k]
        assert {m['key'][0] for m in fit}.isdisjoint(m['key'][0] for m in test)
        x=[];y=[];w=[]
        for m in fit:
            log=logs[tuple(m['key'])];a=log['action'];arms=m['arms'];n=len(arms)
            assert log['head']==head and log['q']==arms[a]['q']
            cond=log['model_given_labels']
            for j in range(1,n):
                predicted=arms[j]['value']-arms[0]['value']
                corrected=cond[j]-cond[0]+n*(int(a==j)-int(a==0))*(log['reward']-cond[a])
                x.append(feature(m,j));y.append(corrected-predicted);w.append(1/(n-1))
        vec=DictVectorizer()
        reg=Ridge(alpha=3.,solver='lsqr',tol=1.e-10).fit(vec.fit_transform(x),y,sample_weight=w)
        models[k]=vec,reg
        for m in test:
            arms=m['arms'];n=len(arms);direct=[];v=[]
            if n>1:
                direct=[o['value']-arms[0]['value'] for o in arms[1:]]
                v=(reg.predict(vec.transform([feature(m,j) for j in range(1,n)]))+direct).tolist()
            def select(a):
                return int(np.argmax(a))+1 if max(a,default=0.)>.30 else 0
            j=select(v);b=select(direct)
            choices.append(dict(key=m['key'],head=head,chosen=j,direct=b,q=arms[j]['q'],forecast=v,simulated=direct))
    return models,choices


def main():
    parser=ArgumentParser(description=__doc__)
    for x in ('inputs','archive','weights','cache'):parser.add_argument('--'+x,required=True,type=Path)
    parser.add_argument('stage',choices=('public','log','route','score'))
    args=parser.parse_args()
    roster=engine.run.ranking.check_inputs(args)
    protocol=dict(code=sha(__file__),simulation=sha(design.__file__),parent=sha(PARENT/'joint-comparison.json'),
                  decisions='Original fallback plus the best distinct alternative under the frozen gate and under the expected terminal source score across all four-act cue addresses. Public simulation receives no history values or target. For each possible report, apply the actual admission and identity constraints. Simulate a concrete report from the frozen value model within each coarser cue/offer outcome. Source evaluation uses native final branches and the original replacement alphabet.',
                  training='Score rotation k uses channel fit on (k+1)%3 and router trained on one randomized action per frame in (k+2)%3. Use model-assisted doubly robust treatment contrasts, using existing source labels to evaluate hypothetical probabilities and one actual read to correct them. Each fitted policy pays one factual read per eligible frame in each of its disjoint learning roles. Regression uses the public terminal value as an offset. Include every sign. Compare the uncalibrated terminal policy and the old gate-based nomination under the same conditions.',
                  thresholds=prev.read(PARENT/'protocol.json')['thresholds'],draws=500000,family=FAMILY)
    if args.stage=='public':
        atomic_json(ROOT/'protocol.json',protocol)
    else:assert prev.read(ROOT/'protocol.json')==protocol
    original=prev.read(prev.old.ROOT/'rows.json')
    if args.stage=='public':
        build_public(args,roster,original);return
    menus=prev.read(ROOT/'public.json')
    assert sha(ROOT/'public.json')==prev.read(ROOT/'public-lock.json')['public']
    public={(tuple(m['key']),m['head']):m for m in menus}
    if args.stage=='log':
        logged(args,roster,original,public);return
    if args.stage=='route':
        logs=prev.read(ROOT/'one-read.json')
        assert sha(ROOT/'one-read.json')==prev.read(ROOT/'log-lock.json')['logs']
        models,choices=fit_routes(menus,{tuple(r['key']):r for r in logs})
        with atomic_binary(ROOT/'router.joblib',replace=False) as f:joblib.dump(models,f)
        by_key={tuple(r['key']):r for r in choices}
        atomic_json(ROOT/'choices.json',[by_key[tuple(k)] for k in roster])
        atomic_json(ROOT/'decision-lock.json',dict(decisions=sha(ROOT/'choices.json'),model=sha(ROOT/'router.joblib'),logs=sha(ROOT/'one-read.json')))
        return
    choices=prev.read(ROOT/'choices.json')
    assert sha(ROOT/'choices.json')==prev.read(ROOT/'decision-lock.json')['decisions']
    frozen=prev.read(PARENT/'rows.json')
    assets=(*inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(PARENT/'heads.joblib'))
    rows=[];counter=Counter()
    for rec,r,d,old in zip(prev.audit.records(args.inputs),original,choices,frozen,strict=True):
        key=tuple(r['key']); assert r['key']==d['key']==old['key'] and tuple(d['q']) in rec[0].original[0][0].menu
        m=public[key,d['head']]
        assert old['chosen']['q']==r['q'] # archived predecessor retained all anchors
        opts=[]
        for a in m['arms']:
            q=a['q']
            if q==old['chosen']['q']:s=old['chosen']
            elif q==old['forced']['q']:s=old['forced']
            else:s=replay(rec,r,tuple(q),d['head'],assets)
            opts.append({k:s[k] for k in ('q','n','counts')})
        if len(opts)>1:assert opts[1]['q']==old['forced']['q']
        picked=d['chosen'];bt=d['direct'];sim=next((i for i,a in enumerate(m['arms']) if a['q']==m.get('by_plan')),0)
        counter.update(switched=int(picked!=0),direct_switched=int(bt!=0),new_nominee=int(len(opts)>2),eligible=int(len(opts)>1))
        rows.append(dict(key=r['key'],labels=r['endpoints'],chosen=picked,direct=bt,nominee=sim,options=opts))
    atomic_json(ROOT/'rows.json',rows)
    units=[dict(key=[(r['key'][0],)],endpoints=r['labels']) for r in rows]
    audits={}
    for scope in ('chosen','direct','nominee'):
        scores=[]
        for r in rows:
            o=r['options'];v=o[r[scope]]
            vals=[engine.point(v['counts'][a],v['n']) for a in ARMS]
            vals.extend(engine.point(o[j]['counts']['candidate'],o[j]['n']) for j in (0,r['direct'],min(1,len(o)-1)))
            scores.append(vals)
        audits[scope]=prev.audit.stats.comparisons(units,np.asarray(scores,dtype=float),
            dict(metrics=['state','copy_source'],controls=[*ARMS[1:],'anchor','direct','gate_nominee']),FAMILY)
    atomic_json(ROOT/'scores.json',dict(results=audits,checks=counter,choices=sha(ROOT/'choices.json'),rows=sha(ROOT/'rows.json')))
    print('Finished planned one-read comparison',counter,flush=True)


if __name__=='__main__':
    main()
