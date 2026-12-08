"""Frozen comparison of concrete and pooled report likelihoods at identical one-read addresses."""
from collections import Counter, defaultdict
from fractions import Fraction

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_incumbent_conflict as prior
from . import edit_closure_frames_concrete_response as model

run,base,trial=prior.run,prior.base,prior.trial
ROOT=prior.ROOT/'concrete-reports'
FAMILY=15040
ARMS=[*base.run.ARMS,'same_address_pooled','no_new_update','native_independent','native_trippy','previous_policy']


def receipt(name, payload):
    path=ROOT/name
    if path.exists():
        import json
        assert trial.read(path)==json.loads(json.dumps(payload,allow_nan=False))
    else:atomic_json(path,payload)


def load(args):
    parents,shared=base.prep.load(args);records=list(base.run.records_for_fit(args))
    previous=trial.read(prior.ROOT/'rows.json')
    assert sha(prior.ROOT/'rows.json')==trial.read(prior.ROOT/'scores.json')['rows']
    groups=[{r['key'][0] for r in parents if r['rotation']==k} for k in range(3)]
    assert len(set.union(*groups))==sum(map(len,groups))==626
    menus=[]; xs=[]
    for rec,p,o in zip(records,parents,previous,strict=True):
        mask=base.run.study.design.public_record(rec);pub=mask[0].original[0][0]
        assert p['key']==list(pub.key)==o['key']
        menus.append(model.menus(mask,shared[0]))
        xs.append(run.model.utterance_rows(pub,mask[3][0],shared[0]) if menus[-1] else [])
    return records,parents,shared,previous,menus,xs


def fit_heads(records,parents,menus,shared):
    coarse,ranks,alloc,logs=run.prev.heads_for(records,menus,parents,shared)
    observations=defaultdict(list);freq=[defaultdict(Counter) for _ in range(3)]
    for rec,p,m,a in zip(records,parents,menus,alloc,strict=True):
        if not m:continue
        q=tuple(a['q']);k=p['rotation'];v,(_,ys)=base.p.old.single_cell(rec,q)
        freq[k][q[1]][v]+=1
        for t in m[q]:observations[k].append((rec,t,ys[t.i],v,1/len(m[q])))
    details={};weights={}
    for k,rows in observations.items():
        fit=[]
        for rec,t,y,v,wt in rows:
            pub=rec[0].original[0][0]
            f=model.features(pub,rec[3][0],t,shared[1][5].get(t.q[1],{()}),freq[k])
            fit.append((f,t,y,v,wt))
        weights[k],details[k]=model.fit(fit)
    receipt('allocation.json',alloc);receipt('fit.json',dict(loss=details,observations={k:len(v) for k,v in observations.items()}))
    with atomic_binary(ROOT/'heads.joblib',replace=False) as file:joblib.dump((coarse,ranks,weights,freq),file,compress=3)


def options(rec, m, x, anchor, h, shared, fitted, pre):
    pub=rec[0].original[0][0];coarse,ranks,w,freq=fitted
    actions={anchor:(base.p.option(anchor),None,None)}
    actions[anchor][0]['support']=0.
    if not m:return actions,[actions[anchor][0]]
    pair=trial.pair_priors(rec,h,shared);v,weight=pre[h]
    ps=[run.model.tilt(p,v.transform(z)@weight) for p,z in zip(pair.values() if isinstance(pair,dict) else pair,x,strict=True)]
    for q,group in run.prev.rank_menu(m,shared[0],pub.key,ranks[h]).items():
        t=group[0];i=t.i;info=shared[0][pub.key,i];ids=info['ids']
        al=shared[1][5].get(q[1],{()})
        f=model.features(pub,rec[3][0],t,al,freq[h]);oldlaw=coarse[h].conditional(t,ids)
        law=model.conditional(f,t,ids,oldlaw,w[h])
        probe,stats=model.decision(t,ids,[pair[i],ps[i]],info['p'],f.field,law,f.noise,f.field.bins,len(f.field.values))
        pooled_noise=np.bincount(f.field.bins,weights=f.noise,minlength=3)
        pooled,_=model.decision(t,ids,[pair[i],ps[i]],info['p'],t.witness,oldlaw,pooled_noise,np.arange(3),3)
        ti,ci=ids.index(t.target),ids.index(t.incumbent)
        expected_bin=1 if q[0]==t.target else 2
        valid=(f.field.bins==expected_bin)&(np.arange(len(f.field.bins))<len(f.field.values))
        support=float(np.max((law[ti]-law[ci])[valid],initial=0))
        a=dict(q=list(q),slot=q[1],i=i,target=t.target,support=support,**stats)
        actions[q]=a,(t,probe),(t,pooled)
    other=[q for q in actions if q!=anchor]
    chosen=[anchor]+([min(other,key=lambda q:trial.arm_key(actions[q][0]))] if other else [])
    return {q:actions[q] for q in chosen},[actions[q][0] for q in chosen]


def evaluate(rec,p,arm,concrete,pooled,h,shared,*,coarse_arm=True):
    q=tuple(arm['q']);native=trial.execute(rec,p,base.p.option(q),{},h,shared,{})
    arr={n:np.array(native['counts'][n],dtype=int) for n in base.run.ARMS}
    for k,n in [('no_new_update','candidate'),('same_address_pooled','candidate'),
                ('native_independent','rules_on_independent'),('native_trippy','trippy_mpnet')]:
        arr[k]=arr[n].copy()
    flags=Counter();details=None
    if concrete:
        t,b=concrete
        actual,gold=base.p.old.single_cell(rec,q);y=gold[1][t.i]
        alpha=shared[1][5].get(q[1],{()});col=b.field.column(actual)
        cc=t.witness.column(actual);pos=1 if t.target==q[0] else 2
        flags.update(nominated=1, target_right=int(t.target==y), real_evidence=int(cc==pos),
            correct_and_evidence=int(t.target==y and cc==pos),real_licensed=int(b.delta[col]>.25))
        details=dict(i=t.i, target=t.target, incumbent=t.incumbent,truth=int(y),bin=cc,expected=pos,
            concrete_gap=float(b.posterior[col,b.ids.index(t.target)]-b.posterior[col,b.ids.index(t.incumbent)]),
            pooled_gap=float(pooled[1].posterior[cc,b.ids.index(t.target)]-pooled[1].posterior[cc,b.ids.index(t.incumbent)]),
            clean_licensed=bool(b.delta[col]>.25))
        tests=[('concrete',b)]+([('pooled',pooled[1])] if coarse_arm else [])
        if any(max(probe.delta)>.25 for name,probe in tests):
            table=base.p.routing.search.FrameMenu(rec,shared[1],shared[0])
            _,old,_,_=base.prep.prev.channel.base.owner.evaluate_at(table,q,shared[2][h],shared[-1][h])
            decode=base.p.job.verifier.direct_decoder(rec,q,shared[1])
            for v in sorted(alpha|{actual}):
                if t.i in old and old[t.i].delta[old[t.i].field.column(v)]>.25:continue
                eligible=[(n,probe) for n,probe in tests if probe.delta[probe.field.column(v)]>.25]
                if not eligible:continue
                before=decode(v,old)
                for n,probe in eligible:
                    proposed=decode(v,{**old,t.i:probe});final=prior.shared_gate.revise(before,proposed,t.i,t.incumbent,t.target)
                    if final is before:continue
                    flags[n+'_accepted_branches']+=1
                    for key in (base.run.ARMS if n=='concrete' else ['candidate']):
                        def hit(plan):return np.asarray(base.run.prev.audit.count(plan,q,v,gold)[0])
                        diff=hit(final[key])-hit(before[key])
                        arr[key if n=='concrete' else 'same_address_pooled']+=np.outer((v==actual,v in alpha),diff)
                        if key=='candidate' and v==actual:
                            flags[n+'_real_repairs']+=int(diff[1]>0);flags[n+'_real_errors']+=int(diff[1]<0)
    return dict(q=list(q),n=native['n'],start=native['start'],flags=dict(flags),details=details,counts={n:v.tolist() for n,v in arr.items()})


def freeze_routes(records,parents,menus,xs,previous,shared,fitted,pre):
    sched=[];rewards=[];training=defaultdict(list)
    for rec,p,m,x,ancestor in zip(records,parents,menus,xs,previous,strict=True):
        k=p['rotation'];key=tuple(p['key']);q=tuple(ancestor['options'][ancestor['chosen']]['q'])
        actions,arms=options(rec,m,x,q,(k-1)%3,shared,fitted,pre)
        _,ev=options(rec,m,x,q,(k+1)%3,shared,fitted,pre)
        j=base.run.engine.random_index(key,trial.ROUTE_SALT,len(arms))
        sched.append(dict(key=list(key),rotation=k,fit=arms,eval=ev,j=j))
        if len(arms)==1:continue
        a,t,b=actions[tuple(arms[j]['q'])]
        out=evaluate(rec,p,a,t,b,(k-1)%3,shared,coarse_arm=False)
        f,u=out['counts']['candidate'];rw=(Fraction(f[1]-out['start']),Fraction(u[1],out['n'])-out['start'])
        rewards.append(dict(key=list(key),j=j,q=out['q'],net=list(map(str,rw))))
        for name,g in zip(base.p.job.BRANCHES,rw,strict=True):
            training[k,name].append((base.p.job.features(arms,name),(2 if j else -2)*(float(g)-a[name+'_gain'])))
    routers={}
    for (k,b),rows in training.items():
        x,y=zip(*rows);v=DictVectorizer()
        routers[k,b]=v,Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(v.fit_transform(x),y)
    picks=[]
    for s in sched:
        a=s['eval'];g=[]
        if len(a)==2:
            for name in base.p.job.BRANCHES:
                v,head=routers[(s['rotation']+2)%3,name]
                g.append(float(a[1][name+'_gain']-a[0][name+'_gain']+
                               head.predict(v.transform([base.p.job.features(a,name)]))[0]))
        picks.append(dict(key=s['key'],chosen=int(bool(g) and .75*g[0]+.25*g[1]>.30),gains=g))
    receipt('schedule.json',sched);receipt('rewards.json',rewards)
    with atomic_binary(ROOT/'routers.joblib') as f:joblib.dump(routers,f,compress=3)
    receipt('choices.json',dict(rows=picks,receipts={n:sha(ROOT/n) for n in ('protocol.json','fit.json',
        'allocation.json','heads.joblib','schedule.json','rewards.json','routers.joblib')}))


def main(args):
    records,parents,shared,previous,menus,xs=load(args)
    receipt('protocol.json',dict(code=sha(__file__),model=sha(model.__file__),prior=sha(prior.ROOT/'scores.json'),
        inputs=sha(args.inputs),pre=sha(run.ROOT/'request-heads.joblib'),family=FAMILY,
        design='rank_fit original frozen MPNet. Fit the probability of the individual report within each '
        'of 3 coarse bins conditional on the source role. Share the categorical coarse likelihood and '
        'source priors in the exact-versus-pooled ablation. Use incumbent contradictions and any legal '
        'candidate-owned field testing one positive request predicate. Same .25 posterior margin and '
        'pre-read guards, positive likelihood evidence, .02 state, .30 address. One allocated paid field '
        'per frame per arm, 25% uniform replacement. Each new head, randomized net-gain router and '
        'comparison are in distinct dialogue roles; retain shared final admission and same-start TripPy.'))
    if not (ROOT/'heads.joblib').exists():fit_heads(records,parents,menus,shared)
    fitted=joblib.load(ROOT/'heads.joblib');pre=joblib.load(run.ROOT/'request-heads.joblib')
    print('Source fits ready; eligible frames',sum(bool(m) for m in menus),flush=True)
    if not (ROOT/'choices.json').exists():freeze_routes(records,parents,menus,xs,previous,shared,fitted,pre)
    lock=trial.read(ROOT/'choices.json');sched=trial.read(ROOT/'schedule.json')
    assert all(sha(ROOT/n)==v for n,v in lock['receipts'].items())
    print('Frozen route switches',sum(r['chosen'] for r in lock['rows']),flush=True)
    if not (ROOT/'rows.json').exists():
        rows=[]
        for rec,p,m,x,ancestor,s,pick in zip(records,parents,menus,xs,previous,sched,lock['rows'],strict=True):
            assert p['key']==s['key']==pick['key']
            h=(p['rotation']+1)%3;q=tuple(ancestor['options'][ancestor['chosen']]['q'])
            actions,arms=options(rec,m,x,q,h,shared,fitted,pre)
            results=[]
            for a,reg in zip(arms,s['eval'],strict=True):
                assert tuple(a['q'])==tuple(reg['q']) and abs(a['peak']-reg['peak'])<1e-11
                aa,t,b=actions[tuple(a['q'])]
                results.append(evaluate(rec,p,aa,t,b,h,shared))
            rows.append(dict(key=p['key'],labels=p['endpoints'],chosen=pick['chosen'],options=results))
        receipt('rows.json',rows)
    rows=trial.read(ROOT/'rows.json')
    old={tuple(r['key']):r['options'][r['chosen']] for r in previous};panels={};flags={}
    for n,select in [('primary',lambda r:r['chosen']),('forced',lambda r:-1),('original',lambda r:0)]:
        def point(r,k):
            if k=='previous_policy':return run.prev.past.paired.point(old[tuple(r['key'])],'candidate')
            return run.prev.past.paired.point(r['options'][select(r)],k)
        panels[n]=run.prev.past.paired.paired(rows,ARMS,point,FAMILY)
        cnt=Counter()
        for r in rows:cnt.update(r['options'][select(r)]['flags'])
        flags[n]=dict(cnt)
    receipt('scores.json',dict(rows=sha(ROOT/'rows.json'),lock=sha(ROOT/'choices.json'),family=FAMILY,panels=panels,flags=flags))
    print(flags,flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
