"""Joint comparison-order decoding with one actual report in every arm."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_binary,atomic_json,sha
from . import edit_closure_frames_ordered_bindings as model
from . import fit_frames_randomized_report_route as old

identity,audit,base,snapshot=old.identity,old.audit,old.base,old.snapshot
ROOT=identity.ROOT.with_name('edit_closure_frames_ordered_bindings_20261207')
ARMS=('candidate','fixed_plan','rules_on_independent','trippy_mpnet','gated_marginal','pooled_order',
      'native_independent','native_trippy','previous_candidate')
read=lambda path:json.loads(path.read_text())


def inherited(row):
    mapping=('candidate','fixed_plan','rules_on_independent','trippy_mpnet','candidate','candidate',
             'rules_on_independent','trippy_mpnet','candidate')
    return {a:row['counts'][k] for a,k in zip(ARMS,mapping,strict=True)}


def decoded(pub,q,v,raw,fresh,h,reader,emb,state,g,actions):
    prep=fresh.original[2]
    menu=base.run.plans.rank.menu(pub,q,v,raw,prep[1],h[2],emb,rules=True)
    chosen,_,_=base.run.plans.rank.decide(menu,reader.predict_proba(menu.features)[:,1])
    refs,_=snapshot.shared.paired_exchange.exchange(pub,prep[1][2],*fresh.ordering,prep[2][True][1],chosen[1],raw[3])
    seed=tuple(g.ids[j] for j in g.seed)
    keep=tuple(refs[i] for i in g.positions)!=seed
    unique={}
    out={}
    def materialize(seq):
        if seq not in unique:
            cs=snapshot.candidates(pub,q,v,menu,(chosen[0],seq),raw,emb)
            pred=state.predict_proba(np.asarray(cs.x,dtype=np.float32)) if cs.x else []
            decision,_=snapshot.decide(cs,pred)
            unique[seq]=(decision,cs.refs)
        return unique[seq]
    for arm,act in actions.items():
        seq=list(refs)
        if not keep and act is not None:
            for i,j in zip(g.positions,act,strict=True):
                seq[i]=g.ids[j]
        out[arm]=materialize(tuple(seq))
    return out,keep


def evaluate(g,q,row,h,fitted,reader,state,native,saved,model_params,vocab):
    frame,_,_,local=g.record
    pub,past,turn=frame.original[0]
    alpha=vocab.get(q[1],{()})
    factual=base.run.base.prev.native.read_log(past,q)
    truth=base.run.base.prev.native.target(turn,pub)
    imputer,w,*_=saved
    _,legacy,_=old.menu.proposals(frame,q,local,imputer,w,alpha)
    field,pre,out=model.probe(g,q,*model_params,vocab)
    fresh,_=snapshot.mem.new_frame(frame,q,local,fitted,h)
    (pub,_,_),_,prep,*_=fresh.original
    compiled=base.ENGINE.compile_one(pub,h[0],h[1],h[3],h[4],h[5],.30,trip=True,prepared=prep,address=q)
    sensors=base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
    emb=h[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    counts={a:np.zeros((2,2),dtype=int) for a in ARMS}
    probes=[identity.binary.Probe(field,list(g.ids),out['closed']['post'][:,j],[],np.zeros(len(field.values)))
            for j in range(len(g.positions))]
    diag=Counter()
    actual_refs={}
    for val in sorted(alpha|{factual}):
        k=field.column(val)
        raw,_=base.exp.amend(pub,q,val,compiled[2](val),prep,fresh.ordering[1],sensors,h)
        for i,probe in enumerate(legacy):
            if probe.delta[probe.field.column(val)]>.25:
                raw=base.replace_switch(pub,q,val,prep,raw,probe,i,h)
        actions=dict(candidate=out['closed']['action'][k],gated_marginal=out['closed']['individual'][k],
                     pooled_order=out['pooled']['action'][k],previous_candidate=None)
        plans,override=decoded(pub,q,val,raw,fresh,h,reader,emb,state,g,actions)
        plans.update(fixed_plan=raw[1][True][0],native_independent=raw[0]['rules_on_independent'],native_trippy=raw[0]['trippy_mpnet'])
        shared=raw
        for j,i in enumerate(g.positions):
            shared=base.replace_switch(pub,q,val,prep,shared,probes[j],i,h)
        plans.update(rules_on_independent=shared[0]['rules_on_independent'],trippy_mpnet=shared[0]['trippy_mpnet'])
        for arm,plan in plans.items():
            score,_,refs=audit.count(plan,q,val,truth)
            counts[arm]+=np.outer([val==factual,val in alpha],score)
            if val==factual:
                actual_refs[arm]=[int(refs[i]) for i in g.positions]
        diag['reachable_updated_responses']+=int(not override and np.any(actions['candidate']!=g.seed))
        diag['reachable_individual_responses']+=int(not override and np.any(actions['gated_marginal']!=g.seed))
        if val==factual:
            diag['factual_legacy_guard']=int(override)
    result={a:x.tolist() for a,x in counts.items()}
    if row is not None:
        orig=inherited(row)
        assert all(result[k]==orig[k] for k in ('previous_candidate','fixed_plan','native_independent','native_trippy')),(pub.key,q)
    obs=field.column(factual)
    diag['public_order_map_hits']=int(((pre.argmax(axis=1)==g.gold)&(g.gold!=0)).sum())
    diag['locked_group_hits']=int(((g.seed==g.gold)&(g.gold!=0)).sum())
    diag['public_tuple_map_hits']=int(((g.tuples[(pre[np.arange(len(g.seed)),g.tuples]*(g.tuples!=0)).sum(axis=1).argmax()]==g.gold)&(g.gold!=0)).sum())
    return dict(counts=result,alphabet=len(alpha),q=q,key=pub.key,labels=sum(bool(y) for y in truth[1]),
                positions=g.positions,group_labels=[g.ids[x] for x in g.gold],prior_gap=(pre.max(axis=1)-pre[np.arange(len(g.seed)),g.seed]).tolist(),
                factual_posterior=out['closed']['post'][obs].tolist(),factual_refs=actual_refs,diag=diag)


def main():
    p=ArgumentParser(description=__doc__)
    for a in ('inputs','archive','cache','weights'):
        p.add_argument('--'+a,type=Path,required=True)
    args=p.parse_args()
    archive=read(identity.PARENT/'protocol.json')
    assert (sha(args.inputs),sha(args.archive),sha(args.cache/'dstc9-250.npz'))==(archive['inputs'],archive['archive'],archive['reader'])
    protocol=read(ROOT/'protocol.json')
    sc=read(old.ROOT/'scores.json')
    assert sc['models']==sha(old.ROOT/'models.joblib') and sc['rows']==sha(old.ROOT/'rows.json')
    h,split,reader,_,fitted=audit.training.inputs(args)
    state=joblib.load(base.old.PARENT/'snapshot-head.joblib')
    native=joblib.load(snapshot.mem.PARENT/'field-and-control.joblib')[0]
    saved=joblib.load(old.ROOT/'models.joblib')
    prev=read(old.ROOT/'rows.json')
    samples=list(audit.records(args.inputs))
    assert [list(r[0].original[0][0].key) for r in samples]==split['roster']['rank_fit']==[x['key'] for x in prev]
    groups=model.public_groups(samples)
    by_key={g.record[0].original[0][0].key:g for g in groups}
    assert len(by_key)==len(groups)
    imp=audit.fit_memory(args.inputs,split['roster']['rank_fit'])
    vocab={s:set(v) for s,v in h[0][-1].items()}
    params={}
    for k in range(3):
        training=[g for key,g in by_key.items() if base.run.partition(key[0])!=k]
        prior=model.fit_prior(training)
        params[k]=imp[k],prior,model.fit_channel(training,imp[k],prior,vocab)
        print('Fitted order and report rotation',k,flush=True)
    with atomic_binary(ROOT/'models.joblib',replace=False) as stream:
        joblib.dump(params,stream,compress=3)
    rows=[]
    for previous in prev:
        key=tuple(previous['key'])
        q=tuple(previous['q'])
        if key in by_key:
            k=previous['rotation']
            row=evaluate(by_key[key],q,previous,h,fitted,reader,state,native,saved[k],params[k],vocab)
        else:
            row=dict(counts=inherited(previous),alphabet=previous['alphabet'],q=q,key=key,labels=previous['endpoints'])
        rows.append(row)
    atomic_json(ROOT/'rows.json',rows)
    reports={}
    for name,sub in [('all',rows),('equal_annotation',[r for r in rows if 'diag' in r])]:
        units=[dict(key=[(r['key'][0],)],endpoints=r['labels']) for r in sub]
        values=[[.75*np.array(r['counts'][arm][0])+.25*np.array(r['counts'][arm][1])/r['alphabet'] for arm in ARMS] for r in sub]
        reports[name]=audit.stats.comparisons(units,np.array(values),dict(metrics=['state','copy_source'],controls=list(ARMS[1:])),protocol['family'])
    atomic_json(ROOT/'scores.json',dict(reports=reports,rows=sha(ROOT/'rows.json'),models=sha(ROOT/'models.joblib'),
        model_code=sha(model.__file__),runner=sha(__file__),protocol=sha(ROOT/'protocol.json'),replayed=sha(old.ROOT/'rows.json')))
    print('Completed',len(rows),'frames,',len(groups),'eligible ordered groups',flush=True)


if __name__=='__main__':
    main()
