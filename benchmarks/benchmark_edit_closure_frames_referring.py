"""One-read referring-expression policy on training-fold Frames dialogues."""

from collections import Counter, defaultdict
from hashlib import sha256

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_plan_rank as plans
from . import edit_closure_frames_referring as pointing


base = plans.base
PREVIOUS = plans.UPSTREAM.parent / 'edit_closure_frames_plan_rank_20261206'
FAMILY = plans.FAMILY + 96


def inputs(args):
    heads, split, cases=plans.load(args)
    corpus,_,_,parent=base.prev.inputs(args)
    assert not set(corpus)&set(parent['split_dialogues']['test'])
    f=PREVIOUS/'state-plan-ranker.joblib'
    freeze=base.prev.read_json(PREVIOUS/'freeze.json')
    assert sha(f)==freeze['head'] and sha(plans.rank.__file__)==freeze['model']
    def stream(fold):
        for item in cases(fold):
            pub=item[0][0]
            rows,queries=pointing.public_rows(pub,item[2],corpus[pub.key[0]]['turns'])
            yield item,rows,queries
    return heads,split,stream,joblib.load(f)


def partition(key):
    return int.from_bytes(sha256(('referring/'+key).encode()).digest()[:4],'big') % 3


def expected_source(item, heads):
    (pub,past,turn),q,*_=item
    compiled,_=plans.compile_inputs(item,heads)
    actual=base.prev.native.read_log(past,q)
    alpha=set(heads[0][-1].get(q[1],((),)))
    _,truth=base.prev.native.target(turn,pub)
    value=0.
    for group in base.engine.decode.letter_groups(alpha,actual,compiled[1]):
        report=min(group)
        raw=compiled[2](report)
        _,refs=plans.rank.incumbent(pub,q,report,raw,compiled[4],raw[3],heads[2],True)
        hits=sum(bool(y) and y==f for y,f in zip(truth,refs,strict=True))
        value+=hits*(.75*(actual in group)+.25*len(group&alpha)/len(alpha))
    return value


def with_action(item,q,additions):
    case,_,prep,*extra=item
    return case,q,pointing.attach(prep,q,additions),*extra


def fit(training,heads):
    groups=[]
    for item,rows,queries in training:
        (pub,_,turn),_,prep,*_=item
        _,truth=base.prev.native.target(turn,pub)
        ids=prep[1][2]
        group=partition(pub.key[0])
        groups.extend((group,x,ids.index(y)) for x,y in zip(rows,truth,strict=True))
    def rank_without(excluded):
        return pointing.discourse.fit_ranker([(x,y) for group,x,y in groups if group!=excluded])
    rankers=[rank_without(g) for g in range(3)]
    full_rank=rank_without(None)
    gate_data, staged=[],[]
    for item,rows,queries in training:
        if not queries:
            continue
        (pub,past,turn),_,prep,*_=item
        group=partition(pub.key[0])
        ps=[rankers[group].probabilities(x) for x in rows]
        pairs=pointing.options(queries,ps,prep[1][2])
        _,truth=base.prev.native.target(turn,pub)
        count=Counter(w.link for w,_ in pairs)
        factual={q:base.prev.native.read_log(past,q) for q in {w.address for w,_ in pairs}}
        for w,x in pairs:
            alpha=heads[0][-1].get(w.address[1],((),))
            mass=.75*(w.token in factual[w.address])+.25*sum(w.token in v for v in alpha)/len(alpha)
            y=truth[w.link]
            label=0 if y==w.address[0] else 1 if y and y==w.old else 2
            gate_data.append((group,x,label,mass,1/count[w.link]))
        staged.append((group,item,pairs))
    def calibrate(excluded):
        return pointing.calibration([row[1:] for row in gate_data if row[0]!=excluded])
    gates=[calibrate(g) for g in range(3)]
    full_gate=calibrate(None)
    xs,ys,weights=[],[],[]
    by_kind=Counter()
    for group,item,pairs in staged:
        actions=pointing.actions(pairs,gates[group],True)
        if not actions:
            continue
        incumbent=expected_source(item,heads)
        for q,added in actions.items():
            gain=expected_source(with_action(item,q,added),heads)-incumbent
            xs.append(pointing.address_features(q,item[1],added))
            ys.append(gain)
            weights.append(1/len(actions))
            by_kind.update(kind for _,kind in added)
    if not xs:
        raise ValueError('No out-of-fold addresses reached the source gate')
    vec=DictVectorizer()
    design=vec.fit_transform(xs)
    # Fit residuals on actual gated corrections including changed-read ties
    # and regressions; .30 remains the price for switching addresses.
    residual=np.asarray(ys)-[x['plug_in_gain'] for x in xs]
    read=Ridge(alpha=5.,solver='lsqr').fit(design,residual,sample_weight=weights)
    result={'reference_rows':len(groups),'gate_rows':len(gate_data),'read_examples':len(ys),
            'read_target_positive':sum(y>1e-10 for y in ys),'read_target_negative':sum(y< -1e-10 for y in ys),
            'read_target_tied':sum(abs(y)<=1e-10 for y in ys),'gated_evidence':dict(by_kind)}
    return (full_rank,full_gate,(vec,read)),result


def route(item,rows,queries,policy,mode):
    ranker,gate,(vec,read)=policy
    audit={'nominations':dict(Counter(w.kind for w in queries))}
    if not queries:
        return item,audit
    ps=[ranker.probabilities(x) for x in rows]
    opts=pointing.options(queries,ps,item[2][1][2])
    acts=pointing.actions(opts,gate,mode=='all')
    if not acts:
        return item,audit
    audit['passed_source_gate']=len(acts)
    addresses=list(acts)
    xs=[pointing.address_features(q,item[1],acts[q]) for q in addresses]
    scores=read.predict(vec.transform(xs))+[x['plug_in_gain'] for x in xs]
    eligible=[i for i,(q,v) in enumerate(zip(addresses,scores)) if v>(0. if q==item[1] else .30)]
    if not eligible:
        return item,audit
    i=max(eligible,key=lambda i:(scores[i],addresses[i]==item[1]))
    q=addresses[i]
    audit.update(activated=True,new_address=q!=item[1],kind=[k for _,k in acts[q]])
    return with_action(item,q,acts[q]),audit


def evaluate(item, heads, fitted, *, exhaustive=False, purchased=None):
    (pub,past,turn), q, prep, *_ = item
    compiled=base.engine.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],.30,
                                     trip=True,prepared=prep,address=q)
    embedding=heads[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    clean=base.prev.native.read_log(past,q) if purchased is None else purchased
    alpha=set(heads[0][-1].get(q[1],((),)))
    known={pub.bank[f].get(q[1],()) for f in pub.frames}
    responses=base.engine.decode.letter_groups(alpha,clean,lambda v:v if exhaustive or v in known else compiled[1](v))
    branches=[]
    matrices=[]
    for group in responses:
        report=min(group)
        raw=compiled[2](report)
        menus=[plans.rank.menu(pub,q,report,raw,compiled[4],heads[2],embedding,rules=r) for r in (True,False)]
        matrices.extend(m.features for m in menus)
        branches.append((group,raw,menus))
    p=fitted.predict_proba(np.concatenate(matrices))[:,1]
    gold,truth=base.prev.native.target(turn,pub)
    outcomes=defaultdict(lambda:np.zeros((2,2),dtype=np.int64))
    offset=0
    for group,raw,menus in branches:
        arms=dict(raw[0])
        arms['fixed_plan']=raw[1][True][0]
        for rules,m in zip((True,False),menus,strict=True):
            result,marginal,_=plans.rank.decide(m,p[offset:offset+len(m.plans)])
            offset+=len(m.plans)
            arms['candidate' if rules else 'rules_off_closed']=result
            if rules:
                arms['matched_marginal']=marginal
        for name,out in arms.items():
            outcomes[name]+=base.engine.decode.conditional_points(out,q,group,alpha,clean,gold,truth)
    assert offset==len(p)
    return {'key':pub.key,'address':q,'alphabet':len(alpha),'copy_labels':sum(bool(y) for y in truth),
            'outcomes':{k:v.tolist() for k,v in outcomes.items()},'ablation_prediction_disagreements':{}}


def compare(rows,old,name):
    assert [(list(r['key']),r['copy_labels']) for r in rows]==[(list(r['key']),r['copy_labels']) for r in old]
    v=np.array([[base.scores(r,'candidate'),base.scores(o,'candidate')] for r,o in zip(rows,old,strict=True)])
    clusters=[{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in rows]
    return base.prev.prior.scorer.stats.comparisons(clusters,v,{'metrics':['state','copy_source'],'controls':[name]},FAMILY)


def main():
    args=plans.source.setup.arguments()
    heads,split,stream,state_head=inputs(args)
    training=list(stream('rank_fit'))
    policy,receipt=fit(training,heads)
    models={}
    for mode in ('all','explicit'):
        schedule=[route(*record,policy,mode)[0] for record in training]
        models[mode]=plans.source.previous.refit_trippy(schedule,heads)
    artifact=args.output/'referring-heads.joblib'
    with atomic_binary(artifact) as f:
        joblib.dump((policy,models),f,compress=3)
    atomic_json(args.output/'freeze.json',{'parent':sha(PREVIOUS/'freeze.json'),'head':sha(artifact),
                'runner':sha(__file__),'implementation':sha(pointing.__file__),'fit':receipt,'family':FAMILY,
                'source_floor':.25,'read_floor':.30,'state_floor':.02,'folds':3,'single_read':True})
    print('Frozen',receipt,flush=True)
    del training
    for fold in ('gate_fit','select'):
        old=plans.source.pairs(PREVIOUS,fold+'-rows.json.gz')
        records=list(stream(fold))
        outputs={}
        for mode,matched in models.items():
            h=(matched,*heads[1:])
            restored=[]
            counts,kinds,chosen=Counter(),Counter(),Counter()
            for rec,initial in zip(records,old,strict=True):
                new,audit=route(*rec,policy,mode)
                assert initial['address']==list(rec[0][1])
                row=evaluate(new,h,state_head)
                kinds.update(audit['nominations'])
                counts['with_nomination']+=bool(audit['nominations'])
                counts['with_gate_pass']+=bool(audit.get('passed_source_gate'))
                counts['activated']+=bool(audit.get('activated'))
                counts['changed_address']+=bool(audit.get('new_address'))
                chosen.update(audit.get('kind',()))
                if not audit.get('activated'):
                    for arm in ('candidate','rules_on_independent','fixed_plan','matched_marginal','rules_off_closed'):
                        assert row['outcomes'][arm]==initial['outcomes'][arm]
                row['referral_audit']=audit
                restored.append(row)
            outputs[mode]=restored
            report=base.prev.prior.scorer.score(restored,{'roster':{'test':split['roster'][fold]},
                                                      'family':FAMILY,'bootstrap_draws':500000})
            report.pop('factorial_prediction_change_frames')
            report.update(stage='training_partition_'+fold,against_previous=compare(restored,old,'previous'),
                          referral_audit={**counts,'nominated':dict(kinds),'accepted_kinds':dict(chosen)})
            base.prev.prior.dev.write_records(args.output/(fold+'-'+mode+'-rows.json.gz'),restored)
            atomic_json(args.output/(fold+'-'+mode+'-scores.json'),report)
            print(fold,mode,report['scores_percent']['candidate'],dict(counts),flush=True)
        atomic_json(args.output/(fold+'-relation-ablation.json'),compare(outputs['all'],outputs['explicit'],'explicit_only'))


if __name__=='__main__':
    main()
