"""Frozen one-read address rerouting from competing source profiles on Frames rank_fit."""
from collections import Counter, defaultdict
from fractions import Fraction as F
import json

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import edit_closure_frames_contrastive_address as model
from . import benchmark_frames_bound_source_conflicts as conflict

exp=model.previous
obs,ex,base,run,trial=exp.obs,exp.ex,exp.base,exp.run,exp.trial
ROOT=exp.ROOT/'competing-addresses'
FAMILY=conflict.FAMILY+384
ARMS=['candidate','fixed_plan','independent_own_accept','trippy_own_accept']
rand=base.run.engine.random_index


def save(name,obj):
    path=ROOT/name
    if path.exists():assert trial.read(path)==json.loads(json.dumps(obj,allow_nan=False))
    else:atomic_json(path,obj)


def schedules(records, parents, shared, picks, menus, xs):
    pre=joblib.load(run.ROOT/'request-heads.joblib')
    pools=[]; prior_rows=[];alloc=[];total=0
    for rec,p,pick,x in zip(records,parents,picks,xs,strict=True):
        masked=base.run.study.design.public_record(rec);pub,past,gold=masked[0].original[0]
        assert past is gold is None and list(pub.key)==p['key']==pick['key']
        anchor=tuple(pick['q'][pick['chosen']])
        assert anchor in pub.menu
        tests,cnt=model.address_tests(pub,masked[3],shared[0],anchor) if any(l.action=='switch_frame' for l in pub.links) else ([],0)
        pools.append(tests);total+=cnt
        k=p['rotation'];priors={}
        if tests:
            design=x or run.model.utterance_rows(pub,masked[3][0],shared[0])
            for h in ((k+1)%3,(k-1)%3):
                pp=trial.pair_priors(masked,h,shared);vec,w=pre[h]
                for i in {t.i for t in tests}:
                    info=shared[0][pub.key,i]
                    priors[h,i]=(info['ids'],[np.array(info['p']),pp[i],run.model.tilt(pp[i],vec.transform(design[i])@w)])
        prior_rows.append(priors)
        j=rand(pub.key,'contrastive-address-source-log-v1',len(tests)) if tests else None
        alloc.append(dict(key=list(pub.key),q=list(tests[j].q if tests else anchor),test=j,full_fields=cnt,
                          offers=[[t.i,t.target,list(t.q)] for t in tests]))
    save('allocation.json',alloc)
    if not (ROOT/'channels.joblib').exists():
        sets=defaultdict(list);labels=[]
        for rec,p,ts,choice in zip(records,parents,pools,alloc,strict=True):
            if not ts:continue
            t=ts[choice['test']]
            val,(_,ys)=base.p.old.single_cell(rec,t.q)
            sets[p['rotation']].append((model.source_features(t,ys[t.i]),t.column(val)))
            labels.append(dict(key=p['key'],q=list(t.q),source=int(ys[t.i]),column=t.column(val)))
        models={}
        for k,st in sets.items():
            v=DictVectorizer();xx,y=zip(*st,strict=True)
            fit=LogisticRegression(C=1.,max_iter=800,tol=1e-8,random_state=737).fit(v.fit_transform(xx),y)
            assert list(fit.classes_)==[0,1,2]
            models[k]=v,fit
        save('source-log.json',labels)
        with atomic_binary(ROOT/'channels.joblib') as file:joblib.dump(models,file,compress=3)
    channels=joblib.load(ROOT/'channels.joblib')
    schedule=[]
    for rec,p,pick,ts,priors in zip(records,parents,picks,pools,prior_rows,strict=True):
        key=tuple(p['key']);anchor=pick['q'][pick['chosen']];k=p['rotation'];opts={}
        for kind,h in [('fit',(k-1)%3),('eval',(k+1)%3)]:
            offers=[];vec,clf=channels[h]
            for t in ts:
                ids,ps=priors[h,t.i]
                law=clf.predict_proba(vec.transform([model.source_features(t,f) for f in ids]))
                offers.append(model.proposal(t,ids,ps,law,shared[1][5].get(t.q[1],{()})))
            opts[kind]=model.best(offers) if offers else None
        schedule.append(dict(key=p['key'],rotation=k,anchor=anchor,**opts,
             logged=rand(key,'contrastive-address-net-payoff-v1',2) if ts else 0))
    save('schedule.json',schedule)
    print('Public menu:',total,'fields,',sum(bool(ts) for ts in pools),'offered frames',flush=True)
    return schedule


def evaluate(rec,p,q,extra,h,shared,m,x,fit,pre,exact=False):
    """Group identical downstream branches, including every response's exact read mass."""
    locked=base.run.route.locked_record(rec,q)
    real,gold=base.p.old.single_cell(locked,q)
    masked=base.run.study.design.public_record(locked)
    frame,_,_,local=masked;assets=shared[1]
    heads,reader,fitted,native,saved,vocab,_,state,_=assets
    ctx=base.p.routing.search.FrameMenu(masked,assets,shared[0])
    _,legacy,_,_=base.prep.prev.channel.base.owner.evaluate_at(ctx,q,shared[2][h],shared[-1][h])
    alpha=vocab.get(q[1],{()});pool=None
    if q in m:
        actions,_=ex.options(masked,{q:m[q]},x,q,h,shared,fit,pre)
        pool=actions[q][1]
    fresh,_=base.run.prev.snapshot.mem.new_frame(frame,q,local,fitted,heads)
    (pub,no_history,no_label),addr,prep,*_=fresh.original
    assert no_history is no_label is None and addr==q
    compiled=base.run.prev.base.ENGINE.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],.30,trip=True,prepared=prep,address=q)
    sensors=base.run.prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},heads[0][-1]).get(q,())
    _,first,_=base.run.prev.old.menu.proposals(frame,q,local,*saved[p['rotation']][:2],alpha)
    emb=heads[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    probes=[*first,*legacy.values()]+([pool[1]] if pool else [])
    lits={real,(),pub.current.get(q[1]),pub.mentions.get(q[1]),pub.recent.get(q[1]),
          *(b.get(q[1]) for b in pub.bank.values()),*(o.value for o in prep[1][0].get(q[1],()))}
    if extra:lits.update([tuple(extra['tv']),tuple(extra['cv'])])
    groups=defaultdict(set)
    for val in sorted(alpha|{real}):
        if exact or val in lits or any(b.delta[b.field.column(val)]>.25 for b in probes):sign=('literal',val)
        else:sign=('other',compiled[1](val),tuple(s.test.hit(val) for s in sensors))
        groups[sign].add(val)
    sums={a:np.zeros((2,3),dtype=int) for a in [*ARMS,'no_new_binding']}
    advance=Counter();pts=base.run.prev.base.ENGINE.decode.conditional_points;travel=run.TRAVEL
    for group in groups.values():
        v=min(group);raw,_=base.run.prev.base.exp.amend(pub,q,v,compiled[2](v),prep,fresh.ordering[1],sensors,heads)
        for i,b in enumerate(first):
            if b.delta[b.field.column(v)]>.25:
                raw=base.run.prev.base.replace_switch(pub,q,v,prep,raw,b,i,heads)
        def apply(probes):
            updated=raw
            for i,b in probes.items():
                if b.delta[b.field.column(v)]>.25:
                    updated=base.run.prev.base.replace_switch(pub,q,v,prep,updated,b,i,heads)
            return base.run.prev.identity.binary.decoded(pub,q,v,updated,fresh,heads,reader,emb,state)
        native_plans=apply(legacy)
        plans={a:native_plans[k] for a,k in exp.CONTROLS.items()};plans['fixed_plan']=native_plans['fixed_plan']
        veto={i for i,b in legacy.items() if b.delta[b.field.column(v)]>.25}
        if pool:
            t,b=pool
            if b.delta[b.field.column(v)]>.25 and t.i not in veto:
                proposed=apply({**legacy,t.i:b})
                joint=ex.prior.shared_gate.revise(native_plans,proposed,t.i,t.incumbent,t.target)
                plans.update(candidate=joint['candidate'],**obs.audit.separate(native_plans,proposed,t))
                veto.add(t.i)
        plans['no_new_binding']=plans['candidate']
        if extra and tuple(extra['tv'])==v and extra['confirmed'] and extra['i'] not in veto:
            i=extra['i'];f=extra['target']
            for a in exp.CONTROLS:
                slots,refs=plans[a]
                if (refs[i]==extra['inc'] and f in exp.support(slots,q,v,[f],ctx.ledger,pub.key[1]-1,set(pub.menu))):
                    copy=list(refs);copy[i]=f; plans[a]=slots,copy
                    advance[a+'/accepted_factual']+=int(v==real)
                    advance[a+'/accepted_uniform']+=len(group&alpha)
        for a,(slots,refs) in plans.items():
            full=np.asarray(pts((slots,refs),q,group,alpha,real,*gold))
            filtered={s:c for s,c in slots.items() if s in travel}
            small={s:c for s,c in gold[0].items() if s in travel}
            five=np.asarray(pts((filtered,refs),q,group,alpha,real,small,gold[1]))
            sums[a]+=np.column_stack((full,five[:,0]))
    start=sum(bool(y) and y==shared[0][pub.key,i]['start'] for i,y in enumerate(gold[1]))
    diag=dict(advance)
    if extra:
        t=extra; y=gold[1][t['i']]
        diag.update(truth=int(y),correct=t['target']==y,inc_correct=t['inc']==y,confirmed_factual=tuple(t['tv'])==real,
            incumbent_literal=tuple(t['cv'])==real)
    return dict(key=p['key'],q=list(q),labels=sum(bool(y) for y in gold[1]),n=len(alpha),start=start,diag=diag,
                counts={a:v.tolist() for a,v in sums.items()})


def action_features(a,branch):
    return {k:a[k] for k in ('slot','gap','prior','inc_prior','mass','cue','mention','unique','target_written','incumbent_written',
                              'target_age','incumbent_age','holder_similarity','incumbent_similarity','five','confirmed',branch+'_gain')}


def main(args):
    read=trial.read;parent=read(exp.previous.ROOT/'scores.json')
    assert parent['rows']==sha(exp.previous.ROOT/'rows.json') and parent['choices']==sha(exp.previous.ROOT/'choices.json')
    save('protocol.json',dict(code=sha(__file__),model=sha(model.__file__),inputs=sha(args.inputs),parent=sha(exp.previous.ROOT/'scores.json'),
        precedent=sha(exp.ROOT/'joint-gate-ceiling.json'),family=FAMILY,design='Original rank_fit. For each switch '
        'offer, require a nonempty, different public value at the incumbent and at the challenger. Select one field '
        'per challenger by public cue, mention, identified writers, uniqueness, travel-five, then address order. '
        'Fit a three-outcome observation law from one uniformly nominated logged challenger per eligible '
        'fitting frame. Separate by dialogue the channel, the randomized-logging route fit and the evaluation. '
        'Post-read changes require source .25 crossing, unchanged upstream prior guards, target-confirming literal, '
        'and another live slot consistent with the purchased field. Common likelihood and individually accepted '
        'source decisions across the arms. Same original MPNet and state .02. Learn the .30 routing decision from '
        'actual final-source net gains including zero. Primary and forced-alternative panels each use one field '
        'per frame, .25 uniform replacement, paired dialogue inference. Old evaluation not reopened.'))
    records,parents,shared,_,menus,xs=ex.load(args);picks=read(exp.previous.ROOT/'choices.json')['rows']
    old=read(exp.previous.ROOT/'rows.json')
    fit=joblib.load(ex.ROOT/'heads.joblib');fit=(*fit[:2],joblib.load(obs.ROOT/'weights.joblib'),fit[3])
    pre=joblib.load(run.ROOT/'request-heads.joblib')
    if not (ROOT/'schedule.json').exists():sched=schedules(records,parents,shared,picks,menus,xs)
    else:sched=read(ROOT/'schedule.json')
    if not (ROOT/'choices.json').exists():
        rewards=[];train=defaultdict(list)
        for rec,p,m,x,s in zip(records,parents,menus,xs,sched,strict=True):
            a=s['fit'];j=s['logged'];k=p['rotation']
            if a is None:continue
            q=tuple(a['q'] if j else s['anchor'])
            z=evaluate(rec,p,q,a if j else None,(k-1)%3,shared,m,x,fit,pre)
            c,u=z['counts']['candidate'];net=[c[1]-z['start'],float(F(u[1],z['n'])-z['start'])]
            rewards.append(dict(key=s['key'],j=j,q=list(q),n=z['n'],anchor_hits=z['start'],counts=[c[1],u[1]],net=net))
            for branch,reward in zip(['clean','noise'],net,strict=True):
                expected=a[branch+'_gain'] if j else 0.
                train[k,branch].append((action_features(a,branch),(2 if j else -2)*(reward-expected)))
        heads={}
        for key,group in train.items():
            v=DictVectorizer();xx,yy=zip(*group,strict=True)
            head=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(v.fit_transform(xx),yy)
            heads[key]=v,head
        choices=[]
        for s in sched:
            a=s['eval'];gain=None
            if a is not None:
                forecast=[]
                for branch in ('clean','noise'):
                    vec,head=heads[(s['rotation']+2)%3,branch]
                    forecast.append(a[branch+'_gain']+float(head.predict(vec.transform([action_features(a,branch)]))[0]))
                gain=.75*forecast[0]+.25*forecast[1]
            choices.append(dict(key=s['key'],chosen=gain is not None and gain>.30,gain=gain))
        save('rewards.json',rewards)
        with atomic_binary(ROOT/'routers.joblib') as f:joblib.dump(heads,f,compress=3)
        save('choices.json',dict(rows=choices,receipts={k:sha(ROOT/k) for k in ('allocation.json','schedule.json','source-log.json','channels.joblib','routers.joblib','rewards.json','protocol.json')}))
        print('Frozen router;',sum(r['chosen'] for r in choices),'switches',flush=True)
    lock=read(ROOT/'choices.json');assert all(sha(ROOT/k)==h for k,h in lock['receipts'].items())
    alternate=[];checked=0
    for rec,p,m,x,s,pick,oldr in zip(records,parents,menus,xs,sched,lock['rows'],old,strict=True):
        assert p['key']==s['key']==pick['key']==oldr['key']
        a=s['eval']
        if a is None:alternate.append(None);continue
        q=tuple(a['q']);h=(s['rotation']+1)%3
        z=evaluate(rec,p,q,a,h,shared,m,x,fit,pre)
        assert z['labels']==oldr['labels']
        if rand(tuple(p['key']),'contrastive-source-exhaustive-audit',29)==0:
            direct=evaluate(rec,p,q,a,h,shared,m,x,fit,pre,exact=True)
            assert direct==z
            checked+=1
        alternate.append(z)
    save('alternates.json',alternate)
    panels={}
    for label in ('primary','forced'):
        rows=[]
        for o,alt,route in zip(old,alternate,lock['rows'],strict=True):
            z=alt if alt and (label=='forced' or route['chosen']) else o
            rows.append(dict(key=o['key'],labels=o['labels'],n=z['n'],counts=z['counts'],old=o))
        tables={}
        for name,ix in [('full',0),('five',2)]:
            def points(r,key):
                if key=='original_address':
                    r=r['old'];key='candidate'
                if key=='no_new_binding' and key not in r['counts']:key='candidate'
                f,u=r['counts'][key];return [(3*f[j]+F(u[j],r['n']))/4 for j in (ix,1)]
            t=run.prev.past.paired.paired(rows,[*ARMS,'no_new_binding','original_address'],points,FAMILY)
            tables[name]=t['state'];tables['source']=t['copy_source']
        panels[label]=tables
    save('scores.json',dict(choices=sha(ROOT/'choices.json'),alternates=sha(ROOT/'alternates.json'),family=FAMILY,
         exhaustive=checked,panels=panels))
    print('Frozen and forced arms scored,',checked,'exhaustive checks',flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
