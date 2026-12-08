"""Verify source margins, genuine corrections and the projection to the five travel slots."""
from collections import Counter, defaultdict
from fractions import Fraction

import joblib
import numpy as np

from experiments.io import sha
from . import benchmark_frames_incumbent_conflict as task
from . import audit_frames_grounded_request as audit
from . import edit_closure_frames_shared_admission as guard

run, base, trial = task.run, task.base, task.trial
ROOT = task.ROOT
FAMILY = task.FAMILY + 128


def replay(rec, q, arm, record, shared, h, test):
    value, gold = base.p.old.single_cell(rec,q)
    alpha = shared[1][5].get(q[1],{()})
    assert record['n'] == len(alpha)
    dec = base.p.job.verifier.direct_decoder(rec,q,shared[1])
    menu = base.p.routing.search.FrameMenu(rec,shared[1],shared[0])
    _, inherited, _, _ = base.prep.prev.channel.base.owner.evaluate_at(menu,q,shared[2][h],shared[-1][h])
    counts = {n:np.zeros((2,3),int) for n in base.run.ARMS}
    events = []
    for v in sorted(alpha | {value}):
        before = dec(v,inherited); final = before
        if test and arm['peak']>.25:
            t,b=test; i=t.i
            if b.delta[b.field.column(v)]>.25 and not(i in inherited and inherited[i].delta[inherited[i].field.column(v)]>.25):
                assert b.field.column(v)==2
                proposed=dec(v,{**inherited,i:b})
                final=guard.revise(before,proposed,i,t.incumbent,t.target)
                if final is not before:
                    current=before['candidate'][1][i]
                    assert final['candidate'][1][i]==final['trippy_mpnet'][1][i]==t.target
                    events.append(dict(real=v==value,uniform=v in alpha,n=len(alpha),target=t.target,
                        original=current,truth=int(gold[1][i]),
                        source_change=int(bool(gold[1][i]) and t.target==gold[1][i])-int(bool(gold[1][i]) and current==gold[1][i])))
        for n in counts:
            (full,ref),state,_=base.run.prev.audit.count(final[n],q,v,gold)
            five=int(all(state.get(s)==gold[0].get(s) for s in run.TRAVEL))
            counts[n]+=np.outer([v==value,v in alpha],[full,ref,five])
    for n,val in counts.items():
        assert val[:,:2].tolist()==record['counts'][n]
    return counts,events


def main(args):
    read=trial.read; root=ROOT
    scores=read(root/'scores.json'); lock=read(root/'choices.json'); sched=read(root/'schedule.json')
    assert all(sha(root/n)==v for n,v in lock['receipts'].items())
    assert scores['rows']==sha(root/'rows.json') and scores['choices']==sha(root/'choices.json')
    parents,shared=base.prep.load(args)
    records=list(base.run.records_for_fit(args)); rows=read(root/'rows.json')
    anchors=read(run.ROOT/'rows.json')
    stem={tuple(r['key']):r for r in read(audit.travel.travel.ROOT/'rows.json')}
    prior_models=joblib.load(audit.travel.previous.ROOT/'public-models.joblib')
    assoc=joblib.load(base.ROOT/'weights.joblib')
    heads,ranks=joblib.load(root/'heads.joblib'); pre=joblib.load(run.ROOT/'request-heads.joblib')
    evidence=[];five_rows=[];flags=Counter();charges=[];support=defaultdict(Counter)
    orphan=Counter()
    for rec,p,old,r,s in zip(records,parents,anchors,rows,sched,strict=True):
        key=tuple(p['key']); mask=base.run.study.design.public_record(rec);pub=mask[0].original[0][0]
        assert pub.key==key==tuple(old['key'])==tuple(r['key'])==tuple(s['key'])
        h=(p['rotation']+1)%3; anchor=tuple(old['options'][old['chosen']]['q'])
        m=task.model.build(mask,shared[0])
        if m:
            x=run.model.utterance_rows(pub,mask[3][0],shared[0]);v,w=pre[h]
            ranked=run.prev.rank_menu(m,shared[0],key,ranks[h]); prior=trial.pair_priors(rec,h,shared)
            acts,arms=run.choices(ranked,anchor,pub,shared,[v.transform(y)@w for y in x],prior,heads[h])
        else:
            acts={anchor:(base.p.option(anchor),None)};arms=[acts[anchor][0]]
        for a,registered in zip(arms,s['eval'],strict=True):
            q=tuple(a['q']);assert q==tuple(registered['q']) and (a['peak']>.25)==(registered['peak']>.25)
            if acts[q][1]:
                t,b=acts[q][1]; assert t.q==q and q[0]==t.incumbent and t.target==a['target']==registered['target']
                assert t.i==registered['i']
                for k in ['margin','inherited','before','support']:
                    assert abs(a[k]-registered[k])<1e-10
                assert b.delta[0]==b.delta[1]==0
                if a['peak']>.25:
                    assert a['support']>0 and max(a['inherited'],a['before'])<=.25
                    ids=shared[0][key,t.i]['ids']; target=ids.index(t.target); idx=ids.index(t.incumbent)
                    original=shared[0][key,t.i]['p']
                    assert original[target]-original[idx]<=.25 and int(b.posterior[2].argmax())==target
        j=r['chosen']; arm=arms[j]; q=tuple(arm['q']); o=r['options'][j]; orig=stem[key];test=acts[q][1]
        if test:
            t,_=test; truth=o['nomination']['truth']
            if t.target==truth and o['nomination']['conflict']:
                charges.append(dict(key=list(key), panel='primary',margin=arm['margin'],support=arm['support'],
                    pre=arm['before'],old_pre=arm['inherited'],prior=shared[0][key,t.i]['p'][shared[0][key,t.i]['ids'].index(t.target)]))
        if m:
            for panel,idx in [('primary',j),('forced',len(arms)-1)]:
                qa=tuple(arms[idx]['q'])
                if qa not in m:continue
                val,truth=base.p.old.single_cell(rec,qa);truth=truth[1]
                natives=acts[qa][1][0];items=m[qa]
                viable=[t for t in items if t.target==truth[t.i] and t.witness.column(val)==2]
                cnt=support[panel]
                cnt['frames']+=1;cnt['any_nominee_correct']+=any(t.target==truth[t.i] for t in items)
                cnt['any_correct_and_factual_conflict']+=int(bool(viable))
                cnt['chosen_correct_and_factual_conflict']+=int(any(t==natives for t in viable))
        old_probe=True
        if q==tuple(orig['q']) and arm['peak']<=.25:
            ctx=base.context(rec,h,shared);refs=[audit.travel.previous.model.reference(ctx,i) for i in range(len(ctx.specs))]
            pi=[prior_models[h].predict(v,ctx.pub.embedding,'semantic') for v in refs]
            old_probe=audit.travel.previous.model.select(ctx,q,shared[2][h][2],assoc[h,'candidate'],pi)
        if old_probe or q!=tuple(orig['q']) or arm['peak']>.25:
            counts,ev=replay(rec,q,arm,o,shared,h,test); flags['enumerated']+=1
            if ev:evidence.append(dict(key=list(key),events=ev))
        else:
            counts={n:np.asarray([orig['counts'][n][0],orig['counts'][n][-1],orig['counts'][n][1]]).T
                    for n in base.run.ARMS};flags['identical']+=1
        for n,val in counts.items():assert val[:,:2].tolist()==o['counts'][n]
        five_rows.append(dict(key=list(key),labels=r['labels'],n=o['n'],counts={a:v.tolist() for a,v in counts.items()}))
    def five(r,n):
        f,u=r['counts'][n]
        return [(3*f[j]+Fraction(u[j],r['n']))/4 for j in (2,1)]
    metrics=run.prev.past.paired.paired(five_rows,base.run.ARMS,five,FAMILY)
    result=dict(code=sha(__file__),source=sha(root/'scores.json'),family=FAMILY,metrics=metrics,
                checks=dict(flags),opportunities={k:dict(v) for k,v in support.items()},charges=charges,
                changes=evidence)
    assert task.frozen('audit.json',result)==result
    print(dict(flags),dict(support),charges,[(r['key'],len(r['events'])) for r in evidence],flush=True)


if __name__=='__main__':
    main(base.prep.prev.prev.parser().parse_args())
