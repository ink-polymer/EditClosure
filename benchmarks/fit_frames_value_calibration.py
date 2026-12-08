"""Calibrate a nested report model from a single randomized read per training frame."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from experiments.io import atomic_binary,atomic_json,sha
from . import evaluate_frames_within_descriptor as evaluator

run=evaluator.run
prev,fit,model=run.prev,run.fit,run.model
ROOT=run.ROOT/'calibration'
FAMILY=run.FAMILY+128
GROUPS=('typed','utterance','reply')


def part(key):
    return int.from_bytes(sha256(('field-calibration-third/'+key).encode()).digest()[:8],'big')%3


def mixfit(records):
    """Global and three partial-pooling simplex weights for coarse, blind, and full."""
    reference=np.array([1.,0.,0.])
    ratios=np.vstack([r[1] for r in records])
    w=np.concatenate([r[2] for r in records])
    groups=np.concatenate([np.full(len(r[2]),1+GROUPS.index(r[0])) for r in records])
    def objective(flat):
        theta=flat.reshape(4,3)
        pred=np.maximum((theta[groups]*ratios).sum(axis=1),1e-250)
        d=theta[1:]-theta[0]
        g=np.vstack((theta[0]-reference-4*d.sum(axis=0),4*d))
        np.add.at(g,groups,-(w/pred)[:,None]*ratios)
        return -w@np.log(pred)+.5*np.sum((theta[0]-reference)**2)+2*np.sum(d*d),g.ravel()
    constraint=np.repeat(np.eye(4),3,axis=1)
    opt=minimize(objective,np.full(12,1/3),jac=True,method='SLSQP',bounds=[(0.,1.)]*12,
        constraints=[dict(type='eq',fun=lambda x:constraint@x-1,jac=lambda x:constraint)],
        options={'maxiter':400,'ftol':1e-11})
    if not opt.success:raise RuntimeError(opt.message)
    theta=np.maximum(opt.x.reshape(4,3),0.)
    return theta/theta.sum(axis=1,keepdims=True)


def sources(key,diagnostics,theta):
    opts={};gain=0.;loss=Counter()
    for i,inc,p,coarse,full,blind,field in diagnostics:
        mass=full.sum(axis=0)
        mix=theta[0]*coarse[field.bit].T*mass + theta[1]*blind + theta[2]*full
        np.testing.assert_allclose(mix.sum(axis=1),p,atol=1e-10)
        np.testing.assert_allclose(mix.sum(axis=0),mass,atol=1e-10)
        post=mix.T/mass[:,None]
        acts=[prev.base.exp.field.move(p,v,inc) for v in post]
        delta=np.array([d for _,d in acts])
        opts[i]=prev.identity.binary.Probe(field,field.ids,post,[field.ids[j] for j,_ in acts],delta)
        for z,(j,d) in enumerate(acts):
            if d>.25:gain+=mass[z]*(post[z,j]-(post[z,inc] if field.ids[inc] else 0.))
    return opts,float(gain)


def main():
    cli=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','weights','cache'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('stage',choices=('fit','prepare','route','score'))
    args=cli.parse_args()
    menus=prev.read(run.ROOT/'menus.json'); logs=prev.read(run.ROOT/'training.json')
    assigned={tuple(r['key']):r for r in logs}
    protocol=dict(code=sha(__file__),previous=sha(run.ROOT/'report.json'),menus=sha(run.ROOT/'menus.json'),
        stage='For each outer gate fold, split its previously held dialogues into three fixed, disjoint groups. Fit the calibration weights on one third, the net-utility regressor on another third, and score on the final third. Rotate. Both fitting components use the original randomized one-read assignments. Learn one simplex mixture per public descriptor kind with a shared regularized global mean. Minimize integrated source log loss. The response law and coarsened posterior remain unchanged; weights cannot depend on the purchased value.',
        statistics='All rank_fit, 500000 paired dialogue bootstrap draws under unchanged strict thresholds and cumulative correction. Compare both metrics to all three frozen matched controls. Include uncalibrated and binary same-address controls. Test a separately forced full-value nomination for attribution.',family=FAMILY,thresholds=prev.read(run.ROOT/'protocol.json')['threshold'])
    if args.stage=='fit':atomic_json(ROOT/'protocol.json',protocol)
    else:assert prev.read(ROOT/'protocol.json')==protocol
    if args.stage=='route':
        public=prev.read(ROOT/'public-choices.json')
        rewards={tuple(r['key']):r for r in prev.read(ROOT/'randomized-rewards.json')}
        models={};pred={}
        for k in range(3):
            for third in range(3):
                train=[m for m in public if m['k']==k and m['validation']==third and m['role']=='fit' and len(m['actions'])>1]
                test=[m for m in public if m['k']==k and m['validation']==third and m['role']=='score' and len(m['actions'])>1]
                assert {m['key'][0] for m in train}.isdisjoint(m['key'][0] for m in test)
                xs=[];ys=[];weights=[]
                for m in train:
                    r=rewards[tuple(m['key'])];acts=m['actions'];j=r['action']
                    assert r['validation']==third
                    err=r['value']-acts[j]['expected'][0]
                    for a in range(1,len(acts)):
                        xs.append(evaluator.paired_feature(m,a))
                        ys.append(len(acts)*(int(a==j)-int(0==j))*err)
                        weights.append(1/(len(acts)-1))
                vec=DictVectorizer()
                reg=Ridge(alpha=3.,solver='lsqr',tol=1.e-10).fit(vec.fit_transform(xs),ys,sample_weight=weights)
                models[k,third]=vec,reg
                for m in test:
                    acts=m['actions']
                    v=reg.predict(vec.transform([evaluator.paired_feature(m,j) for j in range(1,len(acts))]))
                    pred[tuple(m['key'])]=[float(d+a['expected'][0]-acts[0]['expected'][0]) for d,a in zip(v,acts[1:],strict=True)]
        out=[]
        for m in menus:
            v=pred.get(tuple(m['key']),[])
            j=int(np.argmax(v))+1 if v and max(v)>.30 else 0
            out.append(dict(key=m['key'],index=j,q=m['actions'][j]['q'],forecast=v))
        with atomic_binary(ROOT/'routers.joblib',replace=False) as stream:joblib.dump(models,stream)
        atomic_json(ROOT/'choices.json',out)
        atomic_json(ROOT/'choice-lock.json',dict(choices=sha(ROOT/'choices.json'),weights=sha(ROOT/'routers.joblib'),
                                                 assignments=sha(ROOT/'randomized-rewards.json'),public=sha(ROOT/'public-choices.json')))
        return
    roster=run.ranking.check_inputs(args)
    records=list(prev.audit.records(args.inputs))
    assert roster==[list(r[0].original[0][0].key) for r in records]==[m['key'] for m in menus]
    h,_,reader,_,trained=prev.audit.training.inputs(args)
    vocab={s:set(v) for s,v in h[0][-1].items()}
    ref={(tuple(r['key']),r['i']):{k:r[k] for k in ('p','start')} for r in prev.read(run.ranking.ROOT/'public-priors.json')}
    heads=joblib.load(run.ROOT/'heads.joblib'); binary=joblib.load(fit.ROOT/'heads.joblib')
    def detail(rec,spec,k):
        return model.options(rec,spec,ref,binary[k],heads[k],vocab.get(spec.address[1],{()}))[-1] if spec else []
    if args.stage=='fit':
        blocks=defaultdict(list);inventory=Counter()
        for rec,m in zip(records,menus,strict=True):
            frame=rec[0];pub,past,turn=frame.original[0];k=m['k'];j=part(pub.key[0])
            if pub.key not in assigned:continue
            q=tuple(assigned[pub.key]['read']);spec=fit.model.questions(frame,rec[3]).get(q)
            # No gain can depend on the mixture at a non-descriptor address.
            if spec is None:continue
            observed=prev.base.run.base.prev.native.read_log(past,q)
            truth=prev.base.run.base.prev.native.target(turn,pub)[1]
            items=detail(rec,spec,k)
            n=sum(bool(truth[i]) for i,*_ in items)
            for i,_,_,coarse,full,blind,field in items:
                if not truth[i]:continue
                y=field.ids.index(truth[i]);den=full.sum(axis=0);base=coarse[field.bit,y]
                x=np.column_stack((np.ones_like(base),blind[y]/den/base,full[y]/den/base))
                law=.25*field.noise.copy();law[field.column(observed)]+=.75
                blocks[k,j].append((spec.cue,x,law/n));inventory[f'{k}/{j}']+=1
        mix={key:mixfit(rows) for key,rows in blocks.items()}
        with atomic_binary(ROOT/'weights.joblib',replace=False) as f:joblib.dump(mix,f)
        atomic_json(ROOT/'calibration-lock.json',dict(model=sha(ROOT/'weights.joblib'),protocol=sha(ROOT/'protocol.json'),
            label_counts=inventory,weights={f'{a}/{b}':w.tolist() for (a,b),w in mix.items()}))
        return
    assert sha(ROOT/'weights.joblib')==prev.read(ROOT/'calibration-lock.json')['model']
    mix=joblib.load(ROOT/'weights.joblib');saved=joblib.load(prev.old.ROOT/'models.joblib')
    native=joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    state=joblib.load(prev.base.old.PARENT/'snapshot-head.joblib')
    previous=prev.read(prev.old.ROOT/'rows.json')
    original=prev.read(run.ROOT/'interventions.json') if args.stage=='score' else None
    decision=prev.read(ROOT/'choices.json') if args.stage=='score' else None
    if decision is not None:assert sha(ROOT/'choices.json')==prev.read(ROOT/'choice-lock.json')['choices']
    forecasts=[]; rewards=[]; scored=[];totals=defaultdict(Counter)
    for no,(rec,m,old) in enumerate(zip(records,menus,previous,strict=True)):
        frame=rec[0];pub=frame.original[0][0];k=m['k'];anchor=tuple(m['anchor']);j=part(pub.key[0])
        pool=fit.model.questions(frame,rec[3]);opts={};raw={}
        def evaluate(col,which):
            act=m['actions'][col];q=tuple(act['q'])
            if q not in raw:
                raw[q]=detail(rec,pool.get(q),k)
            key=(q,which)
            if key not in opts:
                theta=mix[k,which][1+GROUPS.index(pool[q].cue)] if q in pool else np.array([1.,0.,0.])
                opts[key]=sources(pub.key,raw[q],theta)
            return opts[key]
        def replay(col,which):
            q=tuple(m['actions'][col]['q']);alpha=vocab.get(q[1],{()})
            base=old['counts'] if q==anchor else None
            sens=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
            if base is None:base=prev.old.result_for(rec,q,{q:sens},h,trained,reader,state,*saved[k][:2],vocab)['counts']['full']
            op,_=evaluate(col,which)
            cc,diag=fit.add_branch(rec,q,op,base,h,trained,reader,state,sens,saved[k],alpha) if op else (base,{})
            return cc,diag,len(alpha)
        if args.stage=='prepare':
            for phase,validation,cal in [('fit',(j+1)%3,(j+2)%3),('score',j,(j+1)%3)]:
                # fit role: router group j=(validation+2)%3; calibration group=(validation+1)%3.
                actions=[]
                for col,a in enumerate(m['actions']):
                    _,value=evaluate(col,cal)
                    actions.append({**a,'expected':(value,a['expected'][1])})
                forecasts.append({**m,'actions':actions,'role':phase,'validation':validation})
                if phase=='fit' and pub.key in assigned:
                    col=assigned[pub.key]['action'];cc,_,n=replay(col,cal)
                    value=evaluator.point(cc['candidate'],n)[1]-evaluator.point(cc['fixed_plan'],n)[1]
                    rewards.append(dict(key=pub.key,validation=validation,action=col,read=actions[col]['q'],value=float(value),exact=str(value)))
        else:
            actual=decision[no];panel=original[no];assert actual['key']==panel['key']==m['key']
            trial=actual['index'];alt=next((i for i,a in enumerate(m['actions']) if a['q']==m['full']),0)
            row={}
            for col in set((trial,alt)):
                cc,diag,n=replay(col,(j+1)%3);x=panel['actions'][col]
                assert cc['fixed_plan']==x['arms']['fixed_plan']
                row[col]=dict(counts={a:cc[a] for a in run.ARMS},n=n,full=x['arms']['candidate'],
                    blind=x['blind'],bit=x['bit'],diag=dict(diag),q=x['q'])
            scored.append(dict(key=pub.key,labels=old['endpoints'],chosen=row[trial],forced=row[alt],
                old=old['counts']['candidate'],old_n=old['alphabet']))
    if args.stage=='prepare':
        atomic_json(ROOT/'public-choices.json',forecasts);atomic_json(ROOT/'randomized-rewards.json',rewards)
        return
    atomic_json(ROOT/'outcomes.json',scored)
    controls=[*run.ARMS[1:],'uncalibrated','reliability_only','binary','previous_candidate']
    units=[dict(key=[(r['key'][0],)],endpoints=r['labels']) for r in scored]
    reports={}
    for key in ('chosen','forced'):
        xs=[]
        for r in scored:
            a=r[key];n=a['n']
            xs.append([*[evaluator.point(a['counts'][t],n) for t in run.ARMS],
                       *[evaluator.point(a[t],n) for t in ('full','blind','bit')],evaluator.point(r['old'],r['old_n'])])
            totals[key].update(a['diag'])
        reports[key]=prev.audit.stats.comparisons(units,np.asarray(xs,dtype=float),dict(metrics=['state','copy_source'],controls=controls),FAMILY)
    atomic_json(ROOT/'report.json',dict(results=reports,diagnostics=totals,scored=sha(ROOT/'outcomes.json'),
        choices=sha(ROOT/'choices.json'),changed_addresses=sum(r['index']!=0 for r in decision),
        max_prediction=max(max(r['forecast'],default=0.) for r in decision)))
    print('Finished source calibration and routed comparisons',flush=True)


if __name__=='__main__':main()
