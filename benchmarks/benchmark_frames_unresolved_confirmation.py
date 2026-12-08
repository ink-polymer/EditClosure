"""Train the source gate on the user's predicate at one already committed unresolved field."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import sha
from . import diagnose_frames_unresolved_address as diag
from . import benchmark_frames_address_margin as study

ex,exp,base,run,trial=study.ex,study.exp,study.base,study.run,study.trial
ROOT=study.ROOT
FAMILY=study.FAMILY+384


@dataclass(frozen=True)
class Positive:
    check:object

    def column(self,value):
        return int(self.check.column(value)==1)


def construct(records,parents,shared,menu,logs,xs,pre):
    examples=defaultdict(list);data=[];heads={};bykey={tuple(v['key']):v for v in logs}
    for rec,p,line,x in zip(records,parents,menu,xs,strict=True):
        if line['selected'] is None:data.append(None);continue
        a=line['options'][line['selected']];q=tuple(a['q']);i=a['i'];target=a['target'];inc=a['incumbent']
        masked=base.run.study.design.public_record(rec);pub,history,gold=masked[0].original[0]
        assert history is gold is None and list(pub.key)==line['key']==p['key']
        k=p['rotation'];feat=x or run.model.utterance_rows(pub,masked[3][0],shared[0])
        info=shared[0][pub.key,i];ids=info['ids'];priors={}
        for h in range(3):
            pair=trial.pair_priors(masked,h,shared)[i];v,w=pre[h]
            priors[h]=[np.asarray(info['p']),pair,run.model.tilt(pair,v.transform(feat[i])@w)]
        clue,_=diag.typed.descriptions(pub,pub.links[i])[q[1]]
        pred=Positive(diag.typed.Check(q[1],clue))
        nu=sum(pred.column(v) for v in shared[1][5].get(q[1],{()}))/len(shared[1][5].get(q[1],{()}))
        assert abs(nu-a['uniform'])<1e-14
        props={'slot':q[1],'explicit':a['kind']=='explicit','inc_conflict':a['conflict'],'action':a['action'],
               'inc_sim':float(pub.similarity.get(inc,0.)),'target_sim':float(pub.similarity.get(target,0.)),
               'rivals':sum(z['i']==i and z['q'][1]==q[1] for z in line['options']),
               'recent_target':1/(pub.key[1]-pub.created[target]),'references':len(pub.links)}
        test=study.first.model.Test(i,target,inc,q,(),(),props);log=bykey[pub.key]
        assert log['q']==list(q) and log['reference']==i and log['picked']==target
        examples[k].append((test,ids,priors[k][-1],log['true_source'],log['column']==1,nu))
        data.append((test,ids,priors,pred,nu))
    fits={}
    for k,group in examples.items():heads[k],fits[str(k)]=study.model.fit(group)
    study.save('unresolved-fit.json',fits)
    schedule=[];actions=[]
    for p,row,item in zip(parents,menu,data,strict=True):
        if item is None:schedule.append(None);actions.append(None);continue
        k=p['rotation'];t,ids,pp,field,nu=item;ix=ids.index(t.target);c=ids.index(t.incumbent)
        result={};effects={};truth=bykey[tuple(p['key'])]
        for name,h in [('fit',(k-1)%3),('eval',(k+1)%3)]:
            marginal,laws=heads[h].batch([t],[ids],[pp[h][-1]]);match=laws[0];prior=pp[h][-1]
            joint=prior[:,None]*(.75*np.column_stack((1-match,match))+.25*np.array([1-nu,nu]))
            posterior=(joint/joint.sum(axis=0)).T;gap=posterior[1,ix]-posterior[1,c]
            allow=(posterior[1].argmax()==ix and match[ix]>match[c] and gap>.25 and max(pr[ix]-pr[c] for pr in pp[h])<=.25)
            d=float(gap) if allow else 0.
            probe=base.run.prev.identity.binary.Probe(field,ids,posterior,np.array([t.incumbent,t.target if allow else t.incumbent]),np.array([0.,d]))
            effects[name]=(t,probe)
            result[name]=dict(q=list(t.q),target=t.target,inc=t.incumbent,slot=t.q[1],gap=float(gap),
                feasible=study.model.opportunity(prior,pp[h],ix,c,marginal[0],nu),confirmed=bool(allow),
                clean_gain=float((prior[ix]*match[ix]-prior[c]*match[c])*bool(allow)),
                noise_gain=float((prior[ix]-prior[c])*nu*bool(allow)),mass=float(joint[:,1].sum()),prior=float(prior[ix]),
                match_marginal=float(marginal[0]),inc_match=float(match[c]),target_match=float(match[ix]))
        actions.append(effects);schedule.append(dict(key=p['key'],anchor=row['anchor'],**result,
            logged=study.first.rand(tuple(p['key']),'unresolved-source-correction-route-v1',2)))
    study.save('unresolved-schedule.json',schedule)
    return schedule,actions


def updated(rec,p,q,option,h,shared,menu,x,fit,pre):
    raw=study.first.evaluate(rec,p,q,None,h,shared,menu,x,fit,pre)
    if option is None:return raw
    t,b=option
    if b.delta[1]<=.25:return raw
    masked=base.run.study.design.public_record(rec);ctx=base.p.routing.search.FrameMenu(masked,shared[1],shared[0])
    _,legacy,_,_=base.prep.prev.channel.base.owner.evaluate_at(ctx,q,shared[2][h],shared[-1][h])
    old=None
    if q in menu:old=ex.options(masked,{q:menu[q]},x,q,h,shared,fit,pre)[0][q][1]
    decoder=base.p.job.verifier.direct_decoder(masked,q,shared[1]);actual,gold=base.p.old.single_cell(rec,q)
    alpha=shared[1][5].get(q[1],{()});out={a:np.array(v) for a,v in raw['counts'].items()}
    for v in sorted(alpha|{actual}):
        if not b.field.column(v) or any(j.delta[j.field.column(v)]>.25 for j in legacy.values()):continue
        if old and old[1].delta[old[1].field.column(v)]>.25:continue
        before=decoder(v,legacy);proposed=decoder(v,{**legacy,t.i:b})
        common=ex.prior.shared_gate.revise(before,proposed,t.i,t.incumbent,t.target)
        after={'candidate':common['candidate'],**exp.obs.audit.separate(before,proposed,t)}
        for arm,result in after.items():
            def hit(plan):
                (state,source),material,_=base.run.prev.audit.count(plan,q,v,gold)
                return np.array([state,source,int(all(material.get(s)==gold[0].get(s) for s in run.TRAVEL))])
            delta=hit(result)-hit(before[exp.CONTROLS[arm]])
            out[arm]+=np.outer((v==actual,v in alpha),delta)
    raw['counts']={a:v.tolist() for a,v in out.items()}
    return raw


def main(args):
    read=trial.read;diagnosis=read(ROOT/'unresolved-scores.json')
    assert diagnosis['choices']==sha(ROOT/'unresolved-choices.json')
    study.save('unresolved-head-protocol.json',dict(code=sha(__file__),data=sha(ROOT/'unresolved-scores.json'),
        model=sha(study.model.__file__),family=FAMILY,design='Keep the unresolved-read diagnostic field for '
        'each example. Use the single logged outcome and official label to fit a clean binary predicate '
        'marginal and source-conditioned posterior loss, on a different dialogue rotation. Unknown and '
        'negative factual responses keep the old binding. Positive predicate uses .25 noisy MAP gap, '
        'positive likelihood and all prior gates, sharing evidence with the independently accepting arms '
        'without overwriting an existing licensed decision. Retrain .30 routing on complete realized '
        'source gain from one assigned anchor or alternative. Keep .02 state threshold.'))
    records,parents,shared,_,menus,xs=ex.load(args);ui=read(ROOT/'unresolved-choices.json')
    old=read(exp.previous.ROOT/'rows.json');pre=joblib.load(run.ROOT/'request-heads.joblib')
    fit=joblib.load(ex.ROOT/'heads.joblib');fit=(*fit[:2],joblib.load(exp.obs.ROOT/'weights.joblib'),fit[3])
    schedule,actions=construct(records,parents,shared,ui,diagnosis['rows'],xs,pre)
    sr=[];training=defaultdict(list)
    def features(a,branch):
        return {n:a[n] for n in ('slot','gap','prior','mass','confirmed','match_marginal',branch+'_gain')}
    for rec,p,m,x,s,t in zip(records,parents,menus,xs,schedule,actions,strict=True):
        if not s:continue
        k=p['rotation'];j=s['logged'];a=s['fit'];q=tuple(a['q'] if j else s['anchor'])
        z=updated(rec,p,q,t['fit'] if j else None,(k-1)%3,shared,m,x,fit,pre)
        f,u=z['counts']['candidate']; rewards=[f[1]-z['start'],float(F(u[1],z['n'])-z['start'])]
        sr.append(dict(key=p['key'],j=j,q=list(q),net=rewards))
        for branch,r in zip(('clean','noise'),rewards,strict=True):
            training[k,branch].append((features(a,branch),(2 if j else -2)*(r-(a[branch+'_gain'] if j else 0.))))
    heads={}
    for tag,data in training.items():
        xx,y=zip(*data,strict=True);v=DictVectorizer()
        heads[tag]=v,Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(v.fit_transform(xx),y)
    picks=[]
    for row,p in zip(schedule,parents,strict=True):
        gain=None
        if row:
            val=[]
            for branch in ('clean','noise'):
                v,mdl=heads[(p['rotation']+2)%3,branch];a=row['eval']
                val.append(a[branch+'_gain']+float(mdl.predict(v.transform([features(a,branch)]))[0]))
            gain=.75*val[0]+.25*val[1]
        picks.append(dict(key=p['key'],gain=gain,chosen=gain is not None and gain>.30))
    study.save('unresolved-route-payoffs.json',sr);study.save('unresolved-route-lock.json',picks)
    alts=[];counts=Counter()
    for rec,p,m,x,s,t,pick in zip(records,parents,menus,xs,schedule,actions,picks,strict=True):
        if s is None:alts.append(None);continue
        a=s['eval'];h=(p['rotation']+1)%3
        counts.update(learned_crossing=int(a['confirmed']),possible_at_marginal=int(a['feasible']),switches=int(pick['chosen']))
        alts.append(updated(rec,p,tuple(a['q']),t['eval'],h,shared,m,x,fit,pre))
    study.save('unresolved-gated-alternates.json',alts)
    panels={}
    for name in ('primary','forced'):
        rs=[]
        for o,alt,pick in zip(old,alts,picks,strict=True):
            z=alt if alt and (name=='forced' or pick['chosen']) else o
            rs.append(dict(key=o['key'],labels=o['labels'],out=z,old=o))
        tab={}
        for metric,i in [('full',0),('five',2)]:
            def points(r,a):
                z=r['out']
                if a=='original_address':z=r['old'];a='candidate'
                if a=='no_new_binding' and a not in z['counts']:a='candidate'
                f,u=z['counts'][a];return [(3*f[j]+F(u[j],z['n']))/4 for j in (i,1)]
            tbl=run.prev.past.paired.paired(rs,[*study.ARMS,'original_address','no_new_binding'],points,FAMILY)
            tab[metric]=tbl['state'];tab['source']=tbl['copy_source']
        panels[name]=tab
    study.save('unresolved-gated-scores.json',dict(protocol=sha(ROOT/'unresolved-head-protocol.json'),family=FAMILY,
        schedule=sha(ROOT/'unresolved-schedule.json'),route=sha(ROOT/'unresolved-route-lock.json'),
        outcomes=sha(ROOT/'unresolved-gated-alternates.json'),counts=counts,panels=panels))
    print(dict(counts),flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
