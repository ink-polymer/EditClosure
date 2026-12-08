"""Matched evaluation of noisy field tests that can also refute an incumbent."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import gzip
import json

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_focus_route as route
from . import edit_closure_frames_field_test as field


shared,run=route.shared,route.run
engine=run.base.engine
PARENT=route.SOURCE.parent/'edit_closure_frames_focus_route_20261206'
FAMILY=1280


def seed(key):
    return int.from_bytes(sha256(repr(('public-field-test',key)).encode()).digest()[:8],'big')


@dataclass
class Frame:
    original: tuple
    ordering: tuple
    menu: dict


def build(rec,ds,focus,policy,heads,turns,old_model,index):
    item,order,_,_=route.choose(rec,ds,focus,policy,heads,turns,old_model)
    pub=item[0][0]
    return Frame(item,order,field.tests(pub,item[2][1],order[1],index))


def at(frame,q):
    item=frame.original
    if item[1]==q:
        return item
    case,_,prep,*extra=item
    if q not in case[0].menu:
        raise ValueError('Address must be in public index')
    # An alternative address can use its own field test and typed observation
    # channel. Incumbent-specific proposals at the old address never move.
    return case,q,(*prep[:3],[]),*extra


def training_read(frame):
    pub,past,turn=frame.original[0]
    menu=frame.menu
    if not menu:
        return []
    qs=sorted(menu)
    weights=[max((.15+t.x['source_prior'])*(1 if t.kind=='resident_user_value' else 3)
                 for t in menu[q]) for q in qs]
    i=np.random.default_rng(seed(pub.key)).choice(len(qs),p=np.array(weights)/sum(weights))
    q=qs[i]
    response=run.base.prev.native.read_log(past,q)
    truth=run.base.prev.native.target(turn,pub)[1]
    return [(t,truth[t.link]==q[0],t.hit(response),1/len(menu[q])) for t in menu[q]]


def details(frame,channel,vocab):
    pub=frame.original[0][0]
    prior=frame.original[2][1]
    refs=frame.original[2][2][True][1]
    sensors=field.channels(channel,frame.menu,vocab)
    values={q:field.value(q,ss,prior[2],frame.ordering[1],refs,pub) for q,ss in sensors.items()}
    return sensors,values


def amend(pub,q,report,raw,prep,probs,sensors,heads):
    common,paired,post,eligible=raw
    prior=prep[1]
    ids=prior[2]
    locked=prep[2][True][1]
    changed={}
    local=post[3].copy()
    for sensor in sensors:
        i=sensor.test.link
        inc=ids.index(locked[i])
        hit=sensor.test.hit(report)
        factor=sensor.factor(hit)
        p=field.posterior(probs[i],ids.index(q[0]),factor)
        win,delta=field.move(probs[i],p,inc)
        if not delta:
            continue
        # Replace the evidence for this link. Adding to post would count the
        # same paid observation twice when it also matches a legacy cue.
        local[i]=prior[3][i]
        local[i,ids.index(q[0])]+=heads[3].temperature*np.log(factor)
        changed[i]=(engine.Alternative(i,ids[win],locked[i],q,tuple(report),1.,{}),delta)
    if not changed:
        return raw,()
    post=*post[:3],local,post[4]
    common=dict(common)
    for rules,name in ((True,'rules_on_independent'),(False,'rules_off_independent')):
        common[name]=engine.models.decode(pub,post,rules=rules,closed=False)
    if 'trippy_mpnet' in common:
        # TripPy's state gate uses state options only. Its source pointer
        # maximizes the raw local rows returned by this shared channel.
        state=common['trippy_mpnet'][0]
        common['trippy_mpnet']=state,tuple(ids[j] for j in local.argmax(axis=1))
    paired=dict(paired)
    for rules in (True,False):
        fixed=paired[rules][0]
        proposed=engine.binding.restore(pub,post,rules=rules)
        modest=(fixed[0] if engine.switch.pure_switch(pub) and fixed[1]==(0,) else
                engine.witness.hold_snapshot(pub,post,proposed[0],fixed[1],rules))
        paired[rules]=fixed,proposed,modest
    eligible=[(c,g) for c,g in eligible if c.link not in changed]+list(changed.values())
    return (common,paired,post,eligible),tuple(changed)


def groups(compiled,pub,q,clean,alpha,sensors,exhaustive):
    known={pub.bank[f].get(q[1],()) for f in pub.frames}
    def signature(value):
        return (value if value in known else compiled[1](value),tuple(s.test.hit(value) for s in sensors))
    return engine.decode.letter_groups(alpha,clean,(lambda v:v) if exhaustive else signature)


def exact_hits(frame,q,sensors,heads):
    item=at(frame,q)
    (pub,past,turn),_,prep,*_=item
    targets=run.base.prev.native.target(turn,pub)[1]
    locked=prep[2][True][1]
    def count(refs):
        return sum(bool(y) and y==f for y,f in zip(targets,refs,strict=True))
    if not sensors and not prep[-1]:
        return float(count(locked))
    compiled,_=run.plans.compile_inputs(item,heads)
    alpha=set(heads[0][-1].get(q[1],((),)))
    clean=run.base.prev.native.read_log(past,q)
    v=0.
    for group in groups(compiled,pub,q,clean,alpha,sensors,False):
        report=min(group)
        raw,_=amend(pub,q,report,compiled[2](report),prep,frame.ordering[1],sensors,heads)
        refs=locked
        if raw[3]:
            _,refs=run.plans.rank.incumbent(pub,q,report,raw,prep[1],raw[3],heads[2],True)
            refs,_=shared.paired_exchange.exchange(pub,prep[1][2],*frame.ordering,locked,refs,raw[3])
        v+=count(refs)*(.75*(clean in group)+.25*len(alpha & group)/len(alpha))
    return v


def address_x(frame,q,sensors,values):
    old=frame.original[1]
    refs=frame.original[2][2][True][1]
    ss=sensors[q]
    return {'value':values[q],'advantage':values[q]-values.get(old,0.),
            'field':q[1],'same_frame':q[0]==old[0],'same_field':q[1]==old[1],
            'checks_incumbent':any(refs[s.test.link]==q[0] for s in ss),
            'strongest_contrast':max(abs(s.hit_source-s.miss_source) for s in ss),
            'links':len(ss),**{'kind/'+s.test.kind:True for s in ss}}


def fit_selector(frames,channels,heads):
    xs,ys,ws=[],[],[]
    receipt=Counter()
    by_frame=[]
    for frame in frames:
        (pub,_,turn),old,prep,*_=frame.original
        if not frame.menu:
            continue
        sensors,values=details(frame,channels[run.partition(pub.key[0])],heads[0][-1])
        truth=run.base.prev.native.target(turn,pub)[1]
        start=prep[2][True][1]
        eligible={q for q,v in values.items() if v>0 and q!=old}
        # Retain one zero-forecast alternative per turn as a negative control.
        unpredicted=sorted(q for q,v in values.items() if v==0 and q!=old)
        if unpredicted:
            eligible.add(unpredicted[seed(pub.key)%len(unpredicted)])
        if not eligible:
            continue
        anchor=exact_hits(frame,old,sensors.get(old,[]),heads)
        best=0.
        max_upper=0
        for q in sorted(eligible):
            g=exact_hits(frame,q,sensors[q],heads)-anchor
            if abs(g)<1e-10:
                g=0.
            xs.append(address_x(frame,q,sensors,values))
            ys.append(float(g))
            ws.append(1/len(eligible))
            possible=set()
            for s in sensors[q]:
                i=s.test.link
                p=frame.ordering[1][i]
                ids=prep[1][2]
                for hit in (False,True):
                    posterior=field.posterior(p,ids.index(q[0]),s.factor(hit))
                    win,delta=field.move(p,posterior,ids.index(start[i]))
                    if delta and truth[i] and ids[win]==truth[i] and truth[i]!=start[i]:
                        possible.add(i)
            max_upper=max(max_upper,len(possible))
            best=max(best,g)
        receipt['frames']+=1
        receipt['covered_errors_single_best_address']+=max_upper
        receipt['dialogue_frame_with_potential']+=bool(max_upper)
        by_frame.append((pub.key,best,max_upper))
    vec=DictVectorizer()
    model=Ridge(alpha=4.,solver='lsqr').fit(vec.fit_transform(xs),np.asarray(ys)-[x['advantage'] for x in xs],
                                            sample_weight=ws)
    counts={'label_rows':len(ys),'positive':sum(v>0 for v in ys),'negative':sum(v<0 for v in ys),
            'unchanged':sum(v==0 for v in ys),'oracle_net_hits':sum(v for _,v,_ in by_frame),
            'positive_dialogues':len({k[0] for k,v,_ in by_frame if v>1e-10}),
            'over_floor_frames':sum(v>.30 for _,v,_ in by_frame),
            'pre_state_gate_potential_dialogues':len({k[0] for k,_,u in by_frame if u}),**dict(receipt)}
    return (vec,model),counts


def pick(frame,channel,selector,vocab):
    old=frame.original[1]
    sensors,values=details(frame,channel,vocab)
    qs=sorted(q for q,v in values.items() if q!=old and v>0)
    if not qs:
        return old,sensors.get(old,[]),False,0.
    vec,reg=selector
    xs=[address_x(frame,q,sensors,values) for q in qs]
    scores=reg.predict(vec.transform(xs))+[x['advantage'] for x in xs]
    i=int(scores.argmax())
    q=qs[i] if scores[i]>.30 else old
    return q,sensors.get(q,[]),True,float(scores[i])


def evaluate(frame,q,sensors,heads,rank,clean,exhaustive=False):
    item=at(frame,q)
    (pub,_,turn),_,prep,*_=item
    if not sensors:
        row=shared.measure(item,frame.ordering,heads,rank,clean,exhaustive)
        return row,False
    compiled=engine.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],.30,
                                trip=True,prepared=prep,address=q)
    embedding=heads[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    alpha=set(heads[0][-1].get(q[1],((),)))
    branches=[]
    matrices=[]
    for group in groups(compiled,pub,q,clean,alpha,sensors,exhaustive):
        response=min(group)
        raw,changed=amend(pub,q,response,compiled[2](response),prep,frame.ordering[1],sensors,heads)
        menus=[run.plans.rank.menu(pub,q,response,raw,prep[1],heads[2],embedding,rules=r) for r in (True,False)]
        branches.append((group,raw,menus,changed))
        matrices.extend(m.features for m in menus)
    p=rank.predict_proba(np.concatenate(matrices))[:,1]
    offset=0
    sums=defaultdict(lambda:np.zeros((2,2),dtype=np.int64))
    gold,truth=run.base.prev.native.target(turn,pub)
    active=False
    for group,raw,menus,changed in branches:
        active|=bool(changed)
        arms=dict(raw[0])
        arms['fixed_plan']=raw[1][True][0]
        for rules,menu in zip((True,False),menus,strict=True):
            pred,marginal,_=run.plans.rank.decide(menu,p[offset:offset+len(menu.plans)])
            offset+=len(menu.plans)
            refs,_=shared.paired_exchange.exchange(pub,prep[1][2],*frame.ordering,prep[2][rules][1],pred[1],raw[3])
            arms['candidate' if rules else 'rules_off_closed']=pred[0],refs
            if rules:
                arms['matched_marginal']=marginal[0],refs
        for k,out in arms.items():
            sums[k]+=engine.decode.conditional_points(out,q,group,alpha,clean,gold,truth)
    assert offset==len(p)
    return {'key':pub.key,'address':q,'alphabet':len(alpha),'copy_labels':sum(bool(y) for y in truth),
            'outcomes':{k:v.tolist() for k,v in sums.items()},'ablation_prediction_disagreements':{}},active


def main():
    args=run.plans.source.setup.arguments()
    heads,split,stream,rank=run.inputs(args)
    corpus,_,_,_=run.base.prev.inputs(args)
    pf=shared.PARENT/'referring-heads.joblib'
    ff=shared.PARENT/'focus-prior-heads.joblib'
    of=PARENT/'route-and-matched.joblib'
    parent=run.base.prev.read_json(PARENT/'freeze.json')
    upstream=run.base.prev.read_json(route.SOURCE/'freeze.json')
    assert sha(of)==parent['model'] and sha(pf)==upstream['address_policy'] and sha(ff)==upstream['public_prior']
    old_model,_=joblib.load(of)
    policy,_=joblib.load(pf)
    focus=joblib.load(ff)['focus']
    index=field.lexicon(heads[0][-1])
    records=list(shared.stream_records(stream('rank_fit')))
    blocks=[[] for _ in range(3)]
    for rec,ds in records:
        pub,_,turn=rec[0][0]
        ids=rec[0][2][1][2]
        ys=run.base.prev.native.target(turn,pub)[1]
        blocks[run.partition(pub.key[0])].extend((x,ids.index(y)) for x,y in zip(ds['focus'],ys,strict=True))
    held=[run.pointing.discourse.fit_ranker([r for j,b in enumerate(blocks) if j!=g for r in b]) for g in range(3)]
    frames=[]
    samples=[[] for _ in range(3)]
    for rec,ds in records:
        pub=rec[0][0][0]
        g=run.partition(pub.key[0])
        frame=build(rec,ds,held[g],policy,heads,corpus[pub.key[0]]['turns'],old_model,index)
        frames.append(frame)
        samples[g].extend(training_read(frame))
    calibrated=[field.fit_channel([r for j,b in enumerate(samples) if j!=g for r in b]) for g in range(3)]
    full=field.fit_channel([r for b in samples for r in b])
    print('Sampled training responses',list(map(len,samples)),flush=True)
    selector,diagnostic=fit_selector(frames,calibrated,heads)
    print('OOF address gains',diagnostic,flush=True)
    del frames
    schedule=[]
    for rec,ds in records:
        pub=rec[0][0][0]
        frame=build(rec,ds,focus,policy,heads,corpus[pub.key[0]]['turns'],old_model,index)
        q,_,_,_=pick(frame,full,selector,heads[0][-1])
        schedule.append(at(frame,q))
    assert [list(item[0][0].key) for item in schedule]==split['roster']['rank_fit']
    matched=run.plans.source.previous.refit_trippy(schedule,heads)
    h=matched,*heads[1:]
    blob=args.output/'field-and-control.joblib'
    with atomic_binary(blob,replace=False) as f:
        joblib.dump((full,selector,matched),f,compress=3)
    atomic_json(args.output/'freeze.json',{'parent':sha(PARENT/'freeze.json'),'heads':sha(blob),
                'model':sha(field.__file__),'runner':sha(__file__),'diagnostic':diagnostic,
                'crossfit_coverage':'new focus and channel use 3 dialogue folds; upstream fixed',
                'calibration_link_rows':list(map(len,samples)),'train_frames':len(schedule),
                'train_dialogues':len(split['dialogues']['rank_fit']),'source_gate':.25,'read_gate':.30,
                'state_gate':.02,'noise':.25,'read_budget':1,'family':FAMILY})
    del schedule,records
    for fold in ('gate_fit','select'):
        previous=run.plans.source.pairs(PARENT,fold+'-rows.json.gz')
        counts=Counter()
        output=[]
        for i,(rec,ds) in enumerate(shared.stream_records(stream(fold))):
            pub,past,_=rec[0][0]
            frame=build(rec,ds,focus,policy,heads,corpus[pub.key[0]]['turns'],old_model,index)
            q,sensors,possible,margin=pick(frame,full,selector,heads[0][-1])
            old=frame.original[1]
            assert list(pub.key)==previous[i]['key'] and list(old)==previous[i]['address'] and q in pub.menu
            clean=run.base.prev.native.read_log(past,q)
            row,changed=evaluate(frame,q,sensors,h,rank,clean)
            if changed or q!=old or i%113==0:
                alt,flag=evaluate(frame,q,sensors,h,rank,clean,True)
                assert alt['outcomes']==row['outcomes'] and flag==changed
                counts['exhaustive_checks']+=1
            if q==old and not changed:
                assert all(row['outcomes'][k]==previous[i]['outcomes'][k] for k in
                           ('candidate','fixed_plan','rules_on_independent','matched_marginal'))
            row['field_test']={'alternatives':possible,'passed_response_gate':changed,'old':old,'margin':margin}
            counts.update({'linked_frames':int(bool(pub.links)),'with_field_test':int(bool(frame.menu)),
                 'with_test_at_selected_address':int(bool(sensors)),'alternative_with_possible_gain':int(possible),
                 'changed_address':int(q!=old),'possible_active_response':int(changed)})
            output.append(row)
        score=run.base.prev.prior.scorer.score(output,{'roster':{'test':split['roster'][fold]},
                                        'family':FAMILY,'bootstrap_draws':500000})
        score.pop('factorial_prediction_change_frames')
        score['stage']='training_partition_'+fold
        score['field_test']=dict(counts)
        shared.exact_check(output,score)
        clusters=[{'key':[(r['key'][0],)],'endpoints':r['copy_labels']} for r in output]
        ds=np.array([[run.base.scores(r,'candidate'),run.base.scores(p,'candidate')]
                     for r,p in zip(output,previous,strict=True)])
        score['vs_frozen_predecessor']=run.base.prev.prior.scorer.stats.comparisons(clusters,ds,
                                        {'metrics':['state','copy_source'],'controls':['previous']},FAMILY)
        run.base.prev.prior.dev.write_records(args.output/(fold+'-rows.json.gz'),output)
        atomic_json(args.output/(fold+'-scores.json'),score)
        print(fold,score['scores_percent']['candidate'],dict(counts),flush=True)


if __name__=='__main__':
    main()
