"""Search the full counterfactual field menu under a source-supervised fixed marginal law."""
from collections import Counter,defaultdict
from fractions import Fraction as F
import json

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_json,atomic_binary,sha
from . import benchmark_frames_contrastive_address as first
from . import edit_closure_frames_address_margin as model

exp,ex,base,run,trial=first.exp,first.ex,first.base,first.run,first.trial
ROOT=first.ROOT/'marginal-constrained'
FAMILY=first.FAMILY+384
ARMS=first.ARMS


def save(name,obj):
    if (ROOT/name).exists():assert trial.read(ROOT/name)==json.loads(json.dumps(obj,allow_nan=False))
    else:atomic_json(ROOT/name,obj)


def build(records,parents,shared,alloc,old,sources,xs,pre):
    examples=defaultdict(list);contexts=[];bykey={tuple(r['key']):r for r in sources}
    for rec,p,a,s,x in zip(records,parents,alloc,old,xs,strict=True):
        masked=base.run.study.design.public_record(rec);pub,history,truth=masked[0].original[0];k=p['rotation']
        assert history is truth is None and list(pub.key)==p['key']==a['key']==s['key']
        if a['test'] is None:
            assert a['full_fields']==0
            contexts.append(None);continue
        ts=model.all_fields(pub,masked[3],shared[0],tuple(s['anchor']))
        assert len({t.q for t in ts})==a['full_fields']
        indices={(t.i,t.q):j for j,t in enumerate(ts)}
        assert len(indices)==len(ts)
        rep=[indices[i,tuple(q)] for i,_,q in a['offers']]
        assert all(ts[j].target==row[1] for j,row in zip(rep,a['offers'],strict=True))
        log=bykey[pub.key];where=rep[a['test']];t=ts[where]
        assert log['q']==a['q']==list(t.q)
        feats=x or run.model.utterance_rows(pub,masked[3][0],shared[0])
        priors={}
        for h in range(3):
            pairs=trial.pair_priors(masked,h,shared);vec,w=pre[h]
            for i in {t.i for t in ts}:
                info=shared[0][pub.key,i]
                priors[h,i]=(info['ids'],[np.asarray(info['p']),pairs[i],run.model.tilt(pairs[i],vec.transform(feats[i])@w)])
        ids,ps=priors[k,t.i];alphabet=shared[1][5].get(t.q[1],{()})
        examples[k].append((t,ids,ps[-1],log['source'],int(log['column']==0),int(t.target_value in alphabet)/len(alphabet)))
        contexts.append((ts,priors,rep,where))
    heads={};fits={}
    for k,examples_k in examples.items():heads[k],fits[str(k)]=model.fit(examples_k)
    if not (ROOT/'heads.joblib').exists():
        with atomic_binary(ROOT/'heads.joblib') as f:joblib.dump(heads,f,compress=3)
    save('fit.json',fits)
    generative=joblib.load(first.ROOT/'channels.joblib')
    result=[];details=[];logloss=[];total=Counter()
    for p,context,s in zip(parents,contexts,old,strict=True):
        k=p['rotation'];opts={}
        if context:
            ts,priors,rep,where=context
            for kind,h in [('fit',(k-1)%3),('eval',(k+1)%3)]:
                sets=[priors[h,t.i] for t in ts];ids=[z[0] for z in sets];ps=[z[1][-1] for z in sets]
                marginals,laws=heads[h].batch(ts,ids,ps)
                gs,fit=generative[h]
                if kind=='eval':
                    mat=gs.transform([first.model.source_features(t,y) for t,domain in zip(ts,ids,strict=True) for y in domain])
                    usual=np.split(fit.predict_proba(mat)[:,0],np.cumsum([len(domain) for domain in ids])[:-1])
                choices=[];unrestricted=[];eligible=[];old_licenses=[]
                for j,(t,law,domain,(_,prior),m) in enumerate(zip(ts,laws,ids,sets,marginals,strict=True)):
                    alpha=shared[1][5].get(t.q[1],{()});nu=int(t.target_value in alpha)/len(alpha)
                    def candidate(ll):
                        kernel=np.column_stack((ll,1-ll,np.zeros(len(ll))))
                        return first.model.proposal(t,domain,prior,kernel,alpha)
                    z=candidate(law);choices.append(z)
                    if kind=='eval':
                        available=model.opportunity(prior[-1],prior,domain.index(t.target),domain.index(t.incumbent),m,nu)
                        assert available or not z['confirmed']
                        if available:eligible.append(j)
                        if z['confirmed']:unrestricted.append(j)
                        if candidate(usual[j])['confirmed']:old_licenses.append(j)
                        if j==where:
                            log=bykey[tuple(p['key'])];truth=domain.index(log['source']);a=.75*(log['column']==0)+.25*nu
                            obsrow=dict(key=p['key'],source=log['source'],inc=t.incumbent,target=t.target,hit=log['column']==0,
                                marginal=float(m),noise=nu)
                            for name,ll in [('public_only',np.full(len(law),m)),('generative',usual[j]),('source_trained',law)]:
                                qq=.75*ll+.25*nu;pr=prior[-1];jpos=pr*qq;jneg=pr*(1-qq)
                                obsrow[name]=-float(a*np.log(jpos[truth]/jpos.sum())+(1-a)*np.log(jneg[truth]/jneg.sum()))
                                obsrow[name+'_map']=float(a*(jpos.argmax()==truth)+(1-a)*(jneg.argmax()==truth))
                            logloss.append(obsrow)
                opts[kind]=first.model.best(choices)
                if kind=='eval':
                    right=bykey[tuple(p['key'])]['source']
                    details.append(dict(key=p['key'],source=right,rows=len(ts),representatives=len(rep),
                        oracle_marginal=[[ts[j].target,list(ts[j].q)] for j in eligible],
                        conditional=[list(ts[j].q) for j in unrestricted],generative=[list(ts[j].q) for j in old_licenses],
                        selected_representative=first.model.best([choices[j] for j in rep])['q']))
                    total.update(fields=len(ts),admissible=len(eligible),learned=len(unrestricted),generative=len(old_licenses),
                        feasible_frames=bool(eligible),learned_frames=bool(unrestricted),generative_frames=bool(old_licenses),
                        correct_within_ceiling=any(ts[j].target==right for j in eligible))
        result.append(dict(key=p['key'],rotation=k,anchor=s['anchor'],fit=opts.get('fit'),eval=opts.get('eval'),logged=s['logged']))
    save('scope.json',dict(counts=dict(total),rows=details))
    save('logged-predictions.json',logloss)
    save('schedule.json',result)
    print('Complete public field search:',dict(total),flush=True)
    return result


def main(args):
    read=trial.read;initial=read(first.ROOT/'scores.json')
    assert initial['choices']==sha(first.ROOT/'choices.json') and initial['alternates']==sha(first.ROOT/'alternates.json')
    save('protocol.json',dict(code=sha(__file__),model=sha(model.__file__),initial=sha(first.ROOT/'scores.json'),
        inputs=sha(args.inputs),original_log=sha(first.ROOT/'source-log.json'),family=FAMILY,
        design='Same randomized one-read source supervision and three dialogue roles. Search all distinct known '
        'incumbent-versus-challenger fields instead of pruning to one per offer. Learn field match probability '
        'without source, preserve that marginal exactly, fit role contrasts under true-source posterior '
        'logarithmic loss integrated over the original noise channel. Before scoring, freeze receiver gates '
        'at .25 with every original prior guard, then refit .30 read selection on the realized net corrections '
        'of this fixed decoder. All original budgets, legal-support controls, and intact old test. '
        'Report source-blind, generative and terminal loss at the same one randomized logged address; '
        'conditional oracle at estimated match marginal is diagnostic.'))
    records,parents,shared,_,menus,xs=ex.load(args)
    old=read(first.ROOT/'schedule.json'); alloc=read(first.ROOT/'allocation.json');logs=read(first.ROOT/'source-log.json')
    pre=joblib.load(run.ROOT/'request-heads.joblib')
    fitted=joblib.load(ex.ROOT/'heads.joblib');fitted=(*fitted[:2],joblib.load(exp.obs.ROOT/'weights.joblib'),fitted[3])
    schedule=read(ROOT/'schedule.json') if (ROOT/'schedule.json').exists() else build(records,parents,shared,alloc,old,logs,xs,pre)
    prior_pay={tuple(z['key']):z for z in read(first.ROOT/'rewards.json')}
    if not (ROOT/'choices.json').exists():
        rewards=[];train=defaultdict(list)
        for rec,p,m,x,s,previous in zip(records,parents,menus,xs,schedule,old,strict=True):
            a=s['fit'];j=s['logged'];k=p['rotation'];key=tuple(p['key'])
            if not a:continue
            q=tuple(a['q'] if j else s['anchor'])
            legacy=prior_pay[key]
            if list(q)==legacy['q'] and (not j or (not a['confirmed'] and not previous['fit']['confirmed'])):
                net=legacy['net']
            else:
                z=first.evaluate(rec,p,q,a if j else None,(k-1)%3,shared,m,x,fitted,pre)
                c,u=z['counts']['candidate'];net=[c[1]-z['start'],float(F(u[1],z['n'])-z['start'])]
            rewards.append(dict(key=p['key'],q=list(q),j=j,net=net))
            for branch,reward in zip(('clean','noise'),net,strict=True):
                train[k,branch].append((first.action_features(a,branch),(2 if j else -2)*(reward-(a[branch+'_gain'] if j else 0.))))
        heads={}
        for key,rs in train.items():
            xx,yy=zip(*rs,strict=True);v=DictVectorizer()
            heads[key]=v,Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(v.fit_transform(xx),yy)
        choices=[]
        for p,s in zip(parents,schedule,strict=True):
            gain=None;a=s['eval']
            if a:
                pred=[]
                for branch in ('clean','noise'):
                    v,head=heads[(p['rotation']+2)%3,branch]
                    pred.append(a[branch+'_gain']+float(head.predict(v.transform([first.action_features(a,branch)]))[0]))
                gain=.75*pred[0]+.25*pred[1]
            choices.append(dict(key=p['key'],gain=gain,chosen=gain is not None and gain>.30))
        save('rewards.json',rewards)
        with atomic_binary(ROOT/'routers.joblib') as f:joblib.dump(heads,f,compress=3)
        save('choices.json',dict(rows=choices,receipts={name:sha(ROOT/name) for name in
            ('protocol.json','heads.joblib','fit.json','schedule.json','logged-predictions.json','scope.json','rewards.json','routers.joblib')}))
    picks=read(ROOT/'choices.json')
    assert all(sha(ROOT/n)==v for n,v in picks['receipts'].items())
    parentscores=read(exp.previous.ROOT/'rows.json');altold=read(first.ROOT/'alternates.json')
    alternates=[];checks=0
    for rec,p,m,x,s,last,prev in zip(records,parents,menus,xs,schedule,old,altold,strict=True):
        a=s['eval']
        if not a:alternates.append(None);continue
        if a['q']==last['eval']['q'] and not a['confirmed'] and not last['eval']['confirmed']:
            assert a['target']==last['eval']['target'] and a['tv']==last['eval']['tv']
            alternates.append(prev);continue
        z=first.evaluate(rec,p,tuple(a['q']),a,(p['rotation']+1)%3,shared,m,x,fitted,pre)
        if first.rand(tuple(p['key']),'contrastive-calibrated-exhaustive-audit',37)==0:
            assert z==first.evaluate(rec,p,tuple(a['q']),a,(p['rotation']+1)%3,shared,m,x,fitted,pre,exact=True)
            checks+=1
        alternates.append(z)
    save('alternates.json',alternates)
    panels={}
    for name in ('primary','forced'):
        rows=[]
        for o,alternate,prior_alt,decision in zip(parentscores,alternates,altold,picks['rows'],strict=True):
            z=alternate if alternate and (name=='forced' or decision['chosen']) else o
            rows.append(dict(key=o['key'],labels=o['labels'],z=z,old=o,pruned=prior_alt or o))
        results={}
        for metric,ix in [('five',2),('full',0)]:
            def points(r,a):
                source=r['z']
                if a in ('original_address','previous_forced'):
                    source=r['old' if a=='original_address' else 'pruned'];a='candidate'
                if a=='no_new_binding' and a not in source['counts']:a='candidate'
                f,u=source['counts'][a];return [(3*f[j]+F(u[j],source['n']))/4 for j in (ix,1)]
            table=run.prev.past.paired.paired(rows,[*ARMS,'no_new_binding','original_address','previous_forced'],points,FAMILY)
            results[metric]=table['state'];results['source']=table['copy_source']
        panels[name]=results
    save('scores.json',dict(choices=sha(ROOT/'choices.json'),alternates=sha(ROOT/'alternates.json'),panels=panels,
        exhaustive_new=checks,family=FAMILY))
    print('Selected',sum(z['chosen'] for z in picks['rows']),'new routes, completed both panels',flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
