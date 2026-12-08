"""Check outcome-level evidence, five-slot scoring, and independent acceptance of one posterior."""
from collections import Counter, defaultdict
from fractions import Fraction

import joblib
import numpy as np

from experiments.io import sha
from . import benchmark_frames_concrete_response as experiment
from . import audit_frames_grounded_request as travel
from . import audit_frames_conflict_resolution as previous_cases

run,base,trial=experiment.run,experiment.base,experiment.trial
FAMILY=experiment.FAMILY+256
ARMS=[*base.run.ARMS,'independent_own_accept','trippy_own_accept','pooled','no_update']


def separate(before,proposed,t):
    # Each control applies the posterior to its own read-conditioned binding.
    # Neither control can rewrite another pointer as a side effect of this gate.
    output={}
    for name,arm in [('independent_own_accept','rules_on_independent'),('trippy_own_accept','trippy_mpnet')]:
        old=before[arm];new=proposed[arm]
        allowed=old[1][t.i]==t.incumbent and new[1][t.i]==t.target
        if arm=='rules_on_independent':
            allowed=allowed and all(x==y for j,(x,y) in enumerate(zip(old[1],new[1],strict=True)) if j!=t.i)
            output[name]=new if allowed else old
        else:
            pointers=list(old[1])
            if allowed:pointers[t.i]=new[1][t.i]
            output[name]=old[0],pointers
    return output


def exact(rec,q,h,shared,actions):
    _,fine,pool=actions
    actual,gold=base.p.old.single_cell(rec,q)
    alpha=shared[1][5].get(q[1],{()})
    decoder=base.p.job.verifier.direct_decoder(rec,q,shared[1])
    menu=base.p.routing.search.FrameMenu(rec,shared[1],shared[0])
    _,old,_,_=base.prep.prev.channel.base.owner.evaluate_at(menu,q,shared[2][h],shared[-1][h])
    counts={a:np.zeros((2,3),int) for a in ARMS};transitions=Counter()
    for v in sorted(alpha|{actual}):
        before=decoder(v,old); after=dict(before,independent_own_accept=before['rules_on_independent'],
            trippy_own_accept=before['trippy_mpnet'],pooled=before['candidate'],no_update=before['candidate'])
        for name,option in [('fine',fine),('coarse',pool)]:
            if not option:continue
            t,b=option;col=b.field.column(v)
            if b.delta[col]<=.25 or (t.i in old and old[t.i].delta[old[t.i].field.column(v)]>.25):continue
            assert int(b.posterior[col].argmax())==b.ids.index(t.target)
            proposed=decoder(v,{**old,t.i:b})
            common=experiment.prior.shared_gate.revise(before,proposed,t.i,t.incumbent,t.target)
            if name=='coarse':
                after['pooled']=common['candidate']
            else:
                after.update(common);after.update(separate(before,proposed,t))
                own=after['trippy_own_accept'][1][t.i]!=before['trippy_mpnet'][1][t.i]
                shared_change=after['trippy_mpnet'][1][t.i]!=before['trippy_mpnet'][1][t.i]
                if own!=shared_change:
                    transitions['different_factual']+=int(v==actual)
                    transitions['different_uniform_values']+=int(v in alpha)
        for name,(plan,refs) in after.items():
            (full,source),material,_=base.run.prev.audit.count((plan,refs),q,v,gold)
            five=int(all(material.get(s)==gold[0].get(s) for s in run.TRAVEL))
            counts[name]+=np.outer((actual==v,v in alpha),(full,source,five))
    return counts,transitions


def evidence_case(rec,q,actions,fitted,shared,h,pair,updated):
    a,fine,coarse=actions;t,f=fine;b=coarse[1];pub=rec[0].original[0][0];key=pub.key
    al=shared[1][5].get(q[1],{()})
    feat=experiment.model.features(pub,rec[3][0],t,al,fitted[3][h])
    clean_coarse=fitted[0][h].conditional(t,f.ids)
    law=experiment.model.conditional(feat,t,f.ids,clean_coarse,fitted[2][h])
    assert np.allclose(law.sum(axis=1),1.,atol=1e-12,rtol=0)
    for j in range(3):
        np.testing.assert_allclose(law[:,feat.field.bins==j].sum(axis=1),clean_coarse[:,j],rtol=1e-12)
    p=updated[t.i];raw=shared[0][key,t.i]['p']
    ti,ci=f.ids.index(t.target),f.ids.index(t.incumbent)
    low=max(pr[ti]-pr[ci] for pr in (p,pair[t.i],raw))
    v,(_,truth)=base.p.old.single_cell(rec,q);idx=f.ids.index(truth[t.i]);j=f.field.column(v);k=b.field.column(v)
    if low>.25:assert not any(f.delta>.25)
    known=f.field.values
    clean=law*p[:,None];noisy=.75*clean+.25*p[:,None]*feat.noise
    np.testing.assert_allclose(f.posterior,(noisy/noisy.sum(axis=0)).T,atol=1e-12,rtol=0)
    assert f.delta[j]<=.25 or (j<len(known) and law[ti,j]>law[ci,j] and low<=.25)
    correct=f.posterior[:,idx];pooled=b.posterior[feat.field.bins,idx]
    def measurement(scores):
        factual=-np.log(scores[j])
        return [float(factual),float(.75*factual-.25*feat.noise@np.log(scores))]
    return dict(key=list(key),i=t.i,q=list(q),target=t.target,incumbent=t.incumbent,truth=int(truth[t.i]),
        fine_logloss=measurement(correct),pooled_logloss=measurement(pooled),
        fine_right=f.ids[int(f.posterior[j].argmax())]==truth[t.i],coarse_right=b.ids[int(b.posterior[k].argmax())]==truth[t.i],
        literal_known=j<len(known),factual_bins=[j,k],fine_gap=float(f.posterior[j,ti]-f.posterior[j,ci]),
        pooled_gap=float(b.posterior[k,ti]-b.posterior[k,ci]),licensed=bool(f.delta[j]>.25),
        requested_bin=1 if t.target==q[0] else 2,pre_gap=float(p[ti]-p[ci]))


def main(args):
    root=experiment.ROOT;read=trial.read;scores=read(root/'scores.json')
    assert scores['rows']==sha(root/'rows.json') and scores['lock']==sha(root/'choices.json')
    records,parents,shared,previous,menus,xs=experiment.load(args)
    rows=read(root/'rows.json');sched=read(root/'schedule.json');fit=joblib.load(root/'heads.joblib')
    pre=joblib.load(run.ROOT/'request-heads.joblib')
    stem={tuple(r['key']):r for r in read(travel.travel.travel.ROOT/'rows.json')}
    public_heads=joblib.load(travel.travel.previous.ROOT/'public-models.joblib')
    assoc=joblib.load(base.ROOT/'weights.joblib')
    all_rows=[];evidence=[];part=Counter();admissions=Counter();cases=[]
    old_cases=read(experiment.prior.ROOT/'resolution-bound.json')['cases']
    keys={(tuple(r['key']),tuple(r['address']),r['i']) for r in old_cases}
    for rec,p,o,m,x,s,r in zip(records,parents,previous,menus,xs,sched,rows,strict=True):
        key=tuple(r['key']);q0=tuple(o['options'][o['chosen']]['q']);h=(p['rotation']+1)%3
        assert list(key)==p['key']==s['key']
        acts,arms=experiment.options(rec,m,x,q0,h,shared,fit,pre)
        q=tuple(arms[r['chosen']]['q']);arm,t,b=acts[q];out=r['options'][r['chosen']]
        assert q==tuple(out['q'])
        if m:
            paired=trial.pair_priors(rec,h,shared);v,w=pre[h]
            updated=[run.model.tilt(paired[i],v.transform(z)@w) for i,z in enumerate(x)]
            if t:evidence.append(evidence_case(rec,q,acts[q],fit,shared,h,paired,updated))
            for k,j,i in keys:
                if k!=key:continue
                if j in acts and acts[j][1] and acts[j][1][0].i==i:
                    cases.append(evidence_case(rec,j,acts[j],fit,shared,h,paired,updated))
        original=stem[key];old_probe=True
        licensed=t and (any(t[1].delta>.25) or any(b[1].delta>.25))
        if q==tuple(original['q']) and not licensed:
            ctx=base.context(rec,h,shared)
            refs=[travel.travel.previous.model.reference(ctx,i) for i in range(len(ctx.specs))]
            pi=[public_heads[h].predict(v,ctx.pub.embedding,'semantic') for v in refs]
            old_probe=travel.travel.previous.model.select(ctx,q,shared[2][h][2],assoc[h,'candidate'],pi)
        if old_probe or licensed:
            data,fl=exact(rec,q,h,shared,acts[q]);admissions.update(fl);part['exhaustive']+=1
        else:
            core={n:np.asarray([original['counts'][n][0],original['counts'][n][-1],original['counts'][n][1]]).T for n in base.run.ARMS}
            data=dict(core,independent_own_accept=core['rules_on_independent'],trippy_own_accept=core['trippy_mpnet'],
                      pooled=core['candidate'],no_update=core['candidate']);part['identical']+=1
        for n in [*base.run.ARMS,'pooled','no_update']:
            stored={'pooled':'same_address_pooled','no_update':'no_new_update'}.get(n,n)
            assert data[n][:,:2].tolist()==out['counts'][stored],(key,n)
        all_rows.append(dict(key=r['key'],labels=r['labels'],n=out['n'],counts={a:b.tolist() for a,b in data.items()}))
    def metric(i):
        def pts(row,n):
            f,u=row['counts'][n];return [(3*f[j]+Fraction(u[j],row['n']))/4 for j in (i,1)]
        return run.prev.past.paired.paired(all_rows,ARMS,pts,FAMILY)
    experiment.receipt('audit-counts.json',all_rows)
    experiment.receipt('audit.json',dict(code=sha(__file__),parent=sha(root/'scores.json'),counts=sha(root/'audit-counts.json'),
        family=FAMILY,primary=metric(0),five=metric(2)['state'],checks=part,admissions=admissions,
        evidence=evidence,previous_examples=cases))
    print(dict(part),dict(admissions),len(evidence),flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
