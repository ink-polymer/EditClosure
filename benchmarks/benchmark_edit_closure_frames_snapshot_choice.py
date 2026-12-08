"""Choose a complete historical snapshot or retain the frozen one-read plan."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_public_memory as mem


exp,run,shared=mem.experiment,mem.run,mem.shared
PARENT=mem.PARENT.parent/'edit_closure_frames_causal_memory_20261206'
FAMILY=1536
Choice=run.base.engine.models.Choice
CLEAR=Choice('clear',0,())


def vector(plan,fields,q,report):
    return tuple(report if (plan.get(s,CLEAR).frame,s)==q else plan.get(s,CLEAR).value for s in fields)


@dataclass
class CandidateSet:
    fields: tuple
    plans: list
    values: list
    x: list
    refs: tuple


def candidates(pub,q,report,menu,incumbent,raw,embedding):
    old,refs=incumbent
    fields=menu.fields
    seed=vector(old,fields,q,report)
    lookup={s:i for i,s in enumerate(fields)}
    plans,values=[old],[seed]
    seen={seed}
    features=[]
    valid={s:v for s,v in pub.current.items() if v and s in lookup}
    parents=tuple(f for f in refs if f) if run.base.engine.switch.pure_switch(pub) else pub.frames
    initial=menu.output(0)[0]
    opt,logits,*_=raw[2]
    local={}
    for s in fields:
        pairs=list(zip(opt.get(s,()),logits.get(s,()),strict=True))
        mx=max((z for _,z in pairs),default=0.)
        table=defaultdict(lambda:6.)
        for c,z in pairs:
            v=report if (c.frame,s)==q else c.value
            table[v]=min(table[v],float(mx-z))
        local[s]=table
    old_regret=[local[s][v] for s,v in zip(fields,seed,strict=True)]
    for f in dict.fromkeys(parents):
        cells={s for g,s in pub.menu if g==f and s in lookup}
        plan={}
        for s in cells:
            v=report if q==(f,s) else pub.bank[f].get(s,())
            if v:
                plan[s]=Choice('refer',f,v)
        written={s:Choice('span',0,v) for s,v in valid.items()}
        inherit={s:initial[s] for s in cells if s not in plan and s in initial}
        for kind,proposal in enumerate((plan,{**plan,**written},{**inherit,**plan,**written})):
            vals=vector(proposal,fields,q,report)
            if vals in seen:
                continue
            seen.add(vals)
            plans.append(proposal)
            values.append(vals)
            diff=[v!=z for v,z in zip(vals,seed,strict=True)]
            regret=[local[s][v] for s,v in zip(fields,vals,strict=True)]
            active={s for s,v in zip(fields,vals,strict=True) if v}
            delta=np.asarray(regret)-old_regret
            x=[kind==0,kind==1,kind==2,len(fields),len(cells),len(active),len(valid),len(pub.frames),
               len(cells-active),len(active-cells),len(cells ^ {s for s,v in zip(fields,seed) if v}),
               sum(diff),int(f in refs),int(f==q[0]),int(f==pub.frames[-1]),pub.key[1]-pub.created[f],
               pub.similarity.get(f,0.),sum(regret),sum(old_regret),
               delta.max(initial=0.),delta.min(initial=0.),sum(delta>0),sum(delta<0),
               sum(vals[lookup[s]]!=v for s,v in valid.items()),
               sum(seed[lookup[s]]!=v for s,v in valid.items()),len(pub.links),
               report==pub.bank[q[0]].get(q[1],()),run.base.engine.switch.pure_switch(pub),*embedding]
            for s in run.plans.rank.FIELDS:
                i=lookup.get(s)
                x.extend((s in cells,s in active,s in valid,i is not None and diff[i],
                          float(delta[i]) if i is not None else 0.))
            features.append(x)
    return CandidateSet(fields,plans,values,features,refs)


def branch(pub,q,report,prep,order,compiled,sensors,h,old_rank,embedding,rules):
    raw,_=exp.amend(pub,q,report,compiled[2](report),prep,order[1],sensors,h)
    menu=run.plans.rank.menu(pub,q,report,raw,prep[1],h[2],embedding,rules=rules)
    best,marginal,_=run.plans.rank.decide(menu,old_rank.predict_proba(menu.features)[:,1])
    refs,_=shared.paired_exchange.exchange(pub,prep[1][2],*order,prep[2][rules][1],best[1],raw[3])
    return candidates(pub,q,report,menu,(best[0],refs),raw,embedding),raw


def fit(items,h,old_rank,held):
    samples,labels,weights=[],[],[]
    receipt=Counter()
    for frame,q,sensors,local in items('rank_fit'):
        pub,past,turn=frame.original[0]
        fresh,_=mem.new_frame(frame,q,local,held[run.partition(pub.key[0])],h)
        item=fresh.original
        pub=item[0][0]
        truth=run.base.prev.native.target(turn,pub)[0]
        clean=run.base.prev.native.read_log(past,q)
        alphabet=sorted(set(h[0][-1].get(q[1],((),))))
        corrupt=alphabet[exp.seed(('snapshot',pub.key))%len(alphabet)]
        branches=Counter({clean:.75})
        branches[corrupt]+=.25
        compiled,embed=run.plans.compile_inputs(item,h)
        for val,mass in branches.items():
            cs,_=branch(pub,q,val,item[2],frame.ordering,compiled,sensors,h,old_rank,embed,True)
            if not cs.x:
                continue
            hits=[{s:v for s,v in zip(cs.fields,row,strict=True) if v}==truth for row in cs.values]
            assert sum(hits)<=1
            y=[1 if hit else 2 if hits[0] else 0 for hit in hits[1:]]
            samples.extend(cs.x)
            labels.extend(y)
            weights.extend([mass/len(y)]*len(y))
            receipt.update({'branches':1,'old_exact':hits[0],'possible_exact':any(hits),'candidate_pairs':len(y)})
    clf=HistGradientBoostingClassifier(max_iter=110,learning_rate=.075,max_leaf_nodes=15,
                          min_samples_leaf=45,l2_regularization=4.,early_stopping=False,random_state=737)
    clf.fit(np.asarray(samples,dtype=np.float32),labels,sample_weight=weights)
    assert clf.classes_.tolist()==[0,1,2]
    return clf,dict(receipt)


def decide(cs,probs):
    if not cs.x:
        return cs.plans[0],cs.plans[0]
    delta=probs[:,1]-probs[:,2]
    pos=int(delta.argmax())
    if delta[pos]<=.02:
        return cs.plans[0],cs.plans[0]
    # A single public score for each plan. Conditional odds relative to
    # the retained plan give a common scale for the matched marginal control.
    mass=np.r_[1.,probs[:,1]/np.maximum(probs[:,2],1e-10)]
    marginal={}
    for i,s in enumerate(cs.fields):
        weights=Counter()
        for row,weight in zip(cs.values,mass,strict=True):
            weights[row[i]]+=float(weight)
        wanted=max(weights,key=weights.get)
        index=next(j for j,row in enumerate(cs.values) if row[i]==wanted)
        if wanted:
            marginal[s]=cs.plans[index].get(s,CLEAR)
    return cs.plans[pos+1],marginal


def evaluate(fresh,q,sensors,h,old_rank,head,clean,previous,exhaustive=False):
    item=fresh.original
    (pub,_,turn),_,prep,*_=item
    compiled,embed=run.plans.compile_inputs(item,h)
    alpha=set(h[0][-1].get(q[1],((),)))
    literals={pub.current.get(q[1],()),pub.mentions.get(q[1],()),pub.recent.get(q[1],()),
              *[b.get(q[1],()) for b in pub.bank.values()]}
    def sig(v):
        return v if v in literals else (compiled[1](v),tuple(t.test.hit(v) for t in sensors))
    groups=run.base.engine.decode.letter_groups(alpha,clean,(lambda v:v) if exhaustive else sig)
    branches=[]
    xs=[]
    for group in groups:
        val=min(group)
        for rules in (True,False):
            cs,_=branch(pub,q,val,prep,fresh.ordering,compiled,sensors,h,old_rank,embed,rules)
            branches.append((group,cs,rules))
            xs.extend(cs.x)
    preds=head.predict_proba(np.asarray(xs,dtype=np.float32)) if xs else []
    gold,truth=run.base.prev.native.target(turn,pub)
    sums=defaultdict(lambda:np.zeros((2,2),dtype=np.int64))
    offset=0
    for group,cs,rules in branches:
        new,marginal=decide(cs,np.asarray(preds[offset:offset+len(cs.x)]))
        offset+=len(cs.x)
        arm='candidate' if rules else 'rules_off_closed'
        arms={arm:new,'old_'+arm:cs.plans[0]}
        if rules:
            arms['matched_marginal']=marginal
        for name,plan in arms.items():
            sums[name]+=run.base.engine.decode.conditional_points((plan,cs.refs),q,group,alpha,clean,gold,truth)
    assert offset==len(preds) and previous['address']==list(q) and previous['key']==list(pub.key)
    for k in ('candidate','rules_off_closed'):
        assert sums['old_'+k].tolist()==previous['outcomes'][k]
        assert all(t[1]==w[1] for t,w in zip(sums[k].tolist(),previous['outcomes'][k],strict=True))
    counts={k:v.tolist() for k,v in sums.items() if not k.startswith('old_')}
    return {**previous,'outcomes':{**previous['outcomes'],**counts}}


def main():
    args=run.plans.source.setup.arguments()
    h,split,old_rank,items=mem.environment(args)
    p=PARENT/'imputer-and-control.joblib'
    parent=run.base.prev.read_json(PARENT/'freeze.json')
    assert sha(p)==parent['heads'] and sha(mem.__file__)==parent['runner']
    imputer,matched=joblib.load(p)
    h=matched,*h[1:]
    blocks=[[] for _ in range(3)]
    for frame,q,_,local in items('rank_fit'):
        pub,past,_=frame.original[0]
        vals,rows=mem.memory.candidate(pub,q,*local)
        truth=run.base.prev.native.read_log(past,q)
        blocks[run.partition(pub.key[0])].append((rows,vals.index(truth) if truth in vals else len(vals)-1))
    held=[run.pointing.discourse.fit_ranker([r for j,b in enumerate(blocks) if j!=g for r in b]) for g in range(3)]
    head,receipt=fit(items,h,old_rank,held)
    blob=args.output/'snapshot-head.joblib'
    with atomic_binary(blob,replace=False) as f:
        joblib.dump(head,f,compress=3)
    atomic_json(args.output/'freeze.json',{'model':sha(blob),'runner':sha(__file__),'parent':sha(PARENT/'freeze.json'),
                'fit':receipt,'fit_dialogues':len(split['dialogues']['rank_fit']),'fit_frames':sum(map(len,blocks)),
                'state_margin':.02,'source_margin':.25,'read_margin':.30,'noise':.25,'read_budget':1,'family':FAMILY})
    print('Frozen snapshot choice',receipt,flush=True)
    for fold in ('gate_fit','select'):
        old=run.plans.source.pairs(PARENT,fold+'-rows.json.gz')
        rows=[]
        audit=Counter()
        for i,(frame,q,sensors,local) in enumerate(items(fold)):
            pub,past,_=frame.original[0]
            fresh,_=mem.new_frame(frame,q,local,imputer,h)
            clean=run.base.prev.native.read_log(past,q)
            row=evaluate(fresh,q,sensors,h,old_rank,head,clean,old[i])
            changed=row['outcomes']['candidate']!=old[i]['outcomes']['candidate']
            if i%97==0 or (changed and audit['exhaustive_changed']<15):
                raw=evaluate(fresh,q,sensors,h,old_rank,head,clean,old[i],True)
                assert raw['outcomes']==row['outcomes']
                audit['exhaustive_changed']+=int(changed)
                audit['exhaustive_total']+=1
            a=row['outcomes']['candidate'][0][0]-old[i]['outcomes']['candidate'][0][0]
            audit['corrected_clean']+=int(a>0)
            audit['harmed_clean']+=int(a<0)
            audit['changed_score']+=int(changed)
            rows.append(row)
        score=run.base.prev.prior.scorer.score(rows,{'roster':{'test':split['roster'][fold]},'family':FAMILY,
                                                      'bootstrap_draws':500000})
        score.pop('factorial_prediction_change_frames')
        shared.exact_check(rows,score)
        cl=[{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in rows]
        v=np.asarray([[run.base.scores(r,'candidate'),run.base.scores(r,'matched_marginal'),run.base.scores(o,'candidate')]
                      for r,o in zip(rows,old,strict=True)])
        score['matched']=run.base.prev.prior.scorer.stats.comparisons(cl,v,
                               {'metrics':['state','copy_source'],'controls':['matched_marginal','previous']},FAMILY)
        score['stage']='training_partition_'+fold
        score['audit']=dict(audit)
        run.base.prev.prior.dev.write_records(args.output/(fold+'-rows.json.gz'),rows)
        atomic_json(args.output/(fold+'-scores.json'),score)
        print(fold,score['scores_percent']['candidate'],dict(audit),flush=True)


if __name__=='__main__':
    main()
