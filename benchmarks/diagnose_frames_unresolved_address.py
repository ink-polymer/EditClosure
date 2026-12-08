"""Test whether a user-mentioned property opens source opportunities hidden in public offer profiles."""
from collections import Counter,defaultdict
from fractions import Fraction as F

import joblib
import numpy as np

from experiments.io import sha
from . import benchmark_frames_address_margin as study
from . import edit_closure_frames_incumbent_conflict as typed
from .certify_frames_concrete_response import possible

ex,exp,base,run,trial=study.ex,study.exp,study.base,study.run,study.trial


def main(args):
    root=study.ROOT;read=trial.read
    result=read(root/'sensitivity.json')
    assert result['scores']==sha(root/'scores.json')
    study.save('unresolved-protocol.json',dict(code=sha(__file__),inputs=sha(args.inputs),
        parent=sha(root/'sensitivity.json'),family=study.FAMILY+256,
        design='Rank-fit only. Use the original positive request predicate extractor. Target-owned legal '
        'fields whose publicly carried latest value cannot answer the predicate; incumbent does not already '
        'match. Distinct corroborated write identities only when present. Preserve original posterior gates, '
        'use generous best-possible response association for opportunity diagnosis only. Prespecify one '
        'forced alternative by mathematical eligibility, incumbent conflict, target prior, uniform witness '
        'rarity and lexicographic order. Evaluate all native arms using their frozen evidence gate at exactly '
        'that address. Keep original route outside the new menu. Report source opportunities and actual effects.'))
    records,parents,shared,_,menus,xs=ex.load(args)
    orig=read(exp.previous.ROOT/'choices.json')['rows'];old=read(exp.previous.ROOT/'rows.json')
    pre=joblib.load(run.ROOT/'request-heads.joblib')
    fit=joblib.load(ex.ROOT/'heads.joblib');fit=(*fit[:2],joblib.load(exp.obs.ROOT/'weights.joblib'),fit[3])
    schedule=[];design=[]
    for rec,p,pick,x in zip(records,parents,orig,xs,strict=True):
        masked=base.run.study.design.public_record(rec);pub,hist,gold=masked[0].original[0]
        assert hist is gold is None and p['key']==list(pub.key)==pick['key']
        h=(p['rotation']+1)%3;anchor=tuple(pick['q'][pick['chosen']]);pool=[]
        for i,link in enumerate(pub.links):
            inc=shared[0][pub.key,i]['start']
            if not inc:continue
            attrs=typed.descriptions(pub,link)
            if not attrs:continue
            ledger=exp.origins.Ledger(pub,masked[3])
            for slot,(predicate,kind) in sorted(attrs.items()):
                check=typed.Check(slot,predicate)
                def lookup(f):
                    event=ledger.at(f,slot,pub.key[1]-1)
                    value=event.value if event else pub.bank.get(f,{}).get(slot,())
                    return check.column(value),event
                status,origin=lookup(inc)
                if status==1:continue
                al=shared[1][5].get(slot,{()});nu=sum(check.column(v)==1 for v in al)/len(al)
                for f in pub.frames:
                    q=(f,slot)
                    if f==inc or q==anchor or q not in pub.menu:continue
                    expected,other=lookup(f)
                    if expected or (origin is not None and origin==other):continue
                    pool.append((i,f,inc,q,check,status,nu,kind))
        items=[];chosen=None
        if pool:
            pp=trial.pair_priors(masked,h,shared);xx=x or run.model.utterance_rows(pub,masked[3][0],shared[0]);vec,w=pre[h]
            posterior={i:run.model.tilt(pp[i],vec.transform(xx[i])@w) for i in {v[0] for v in pool}}
            for i,f,inc,q,check,status,nu,kind in pool:
                info=shared[0][pub.key,i];a=info['ids'].index(f);c=info['ids'].index(inc);pr=posterior[i]
                feas=possible(pr,info['p'],pp[i],a,c,nu)
                items.append(dict(i=i,target=f,incumbent=inc,q=list(q),feasible=bool(feas),conflict=status==2,
                              target_prior=float(pr[a]),uniform=nu,kind=kind,action=pub.links[i].action))
            chosen=min(range(len(items)),key=lambda j:(not items[j]['feasible'],not items[j]['conflict'],
                -items[j]['target_prior'],items[j]['uniform'],items[j]['q'],items[j]['i']))
        schedule.append(dict(key=p['key'],anchor=list(anchor),selected=chosen,options=items))
        design.append(pool)
    study.save('unresolved-choices.json',schedule)
    totals=Counter();details=[];scored=[]
    for rec,p,m,x,o,s,opts in zip(records,parents,menus,xs,old,schedule,design,strict=True):
        j=s['selected']
        if j is None:
            scored.append(dict(key=o['key'],labels=o['labels'],out=o,old=o));continue
        i,f,inc,q,check,status,nu,kind=opts[j]
        candidate=study.first.evaluate(rec,p,q,None,(p['rotation']+1)%3,shared,m,x,fit,pre)
        real,(_,ys)=base.p.old.single_cell(rec,q)
        good=any(v['target']==ys[v['i']] for v in s['options'])
        feasible=any(v['target']==ys[v['i']] and v['feasible'] for v in s['options'])
        right=ys[i]==f;confirmed=check.column(real)==1
        totals.update(frames=1,addresses=len({tuple(v['q']) for v in s['options']}),candidate_reference_fields=len(opts),
            correct_source_in_pool=int(good),correct_mathematically_feasible=int(feasible),
            nominated_correct=int(right),observed_confirmation=int(confirmed),
            correct_and_confirmed=int(right and confirmed),previous_wrong=int(ys[i]!=inc and bool(ys[i])))
        scored.append(dict(key=o['key'],labels=o['labels'],out=candidate,old=o))
        details.append(dict(key=p['key'],q=list(q),reference=i,true_source=ys[i],picked=f,ambiguous=int(check.column(real)==0),
            column=check.column(real),correct_in_pool=good,feasible_correct=feasible))
    tables={}
    family=study.FAMILY+256
    for name,i in [('full',0),('five',2)]:
        def points(r,a):
            obj=r['out']
            if a=='original_address':obj=r['old'];a='candidate'
            f,u=obj['counts'][a];return [(3*f[j]+F(u[j],obj['n']))/4 for j in (i,1)]
        t=run.prev.past.paired.paired(scored,[*study.ARMS,'original_address'],points,family)
        tables[name]=t['state'];tables['source']=t['copy_source']
    study.save('unresolved-scores.json',dict(protocol=sha(root/'unresolved-protocol.json'),
        choices=sha(root/'unresolved-choices.json'),counts=totals,metrics=tables,rows=details,family=family))
    print(dict(totals),flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
