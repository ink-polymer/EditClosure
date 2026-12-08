"""One-read comparison using paired attributes of an antecedent quotation and the incumbent."""
from collections import Counter, defaultdict
from fractions import Fraction

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import audit_frames_travel_projection as parent
from . import edit_closure_frames_antecedent_field as model

ex=parent.ex
base=ex.base
read=ex.read
ROOT=ex.ROOT/"antecedent-field"
FAMILY=parent.FAMILY+128
ARMS=(*base.run.ARMS,"same_read_no_gate","acceptance_oracle")
SOURCE_SALT="antecedent-discrimination-source-v1"
ROUTE_SALT="antecedent-discrimination-route-v1"


def build(rec,corpus,priors):
    frame,_,_,local=base.run.study.design.public_record(rec)
    pub,h,y=frame.original[0]
    assert h is y is None
    if not pub.links:
        return {}
    d,t=pub.key
    turns=corpus[d]["turns"][:t]
    last=next((j for j in reversed(range(t)) if turns[j]["author"]=="wizard"),None)
    wizard=None if last is None else turns[last]
    if wizard is not None:
        assert wizard["text"].casefold()==pub.previous_text
    attrs,order=model.displayed(pub,wizard,local[0],last)
    return model.candidates(pub,attrs,order,priors)


def pair_priors(rec,h,shared):
    pub=rec[0].original[0][0]
    menu=base.p.routing.search.FrameMenu(rec,shared[1],shared[0])
    assert menu.pub.key==pub.key
    return model.owner.paired_priors(menu,shared[2][h][0])


def assess(tests,q,key,shared,priors,head):
    arm=base.p.option(q)
    best=None;best_key=None
    alphabet=frozenset(shared[1][5].get(q[1],{()}))
    for index,t in enumerate(tests.get(q,())):
        if head is None:
            continue
        info=shared[0][key,t.i]
        cond=head.conditional(t,info["ids"])
        nu=model.noise(t.witness,alphabet)
        probe,stats=model.evaluate(t,priors[t.i],np.array(info["p"]),info["ids"],cond,nu)
        y=stats["observed_class"]
        target=info["ids"].index(t.target);inc=info["ids"].index(t.incumbent)
        support=float(cond[target,y]-cond[inc,y])
        licensed=probe.delta[y]>.25
        priority=(.75*stats["clean_gain"]+.25*stats["noise_gain"],support,stats["margin"],-index)
        if best_key is None or priority>best_key:
            best_key=priority;best=(t,probe)
            arm.update(stats,i=t.i,target=t.target,index=index,support=support,links=int(licensed),
                       evidence=t.features["reason"],read_target=t.q[0]==t.target)
    return arm,best


def arm_key(a):
    return (-.75*a["clean_gain"]-.25*a["noise_gain"],-a.get("support",0.),-a.get("margin",0.),tuple(a["q"]))


def choices(rec,tests,q,h,shared,source):
    if not tests:
        return [base.p.option(q)]
    key=rec[0].original[0][0].key
    ps=pair_priors(rec,h,shared)
    arms={a:assess(tests,a,key,shared,ps,source[h])[0] for a in sorted(set(tests)|{q})}
    others=[arm for addr,arm in arms.items() if addr!=q]
    return [arms[q]]+([min(others,key=arm_key)] if others else [])


def execute(rec,row,arm,tests,h,shared,source):
    q=tuple(arm["q"]); key=tuple(row["key"]);assets=shared[1]
    menu=base.p.routing.search.FrameMenu(rec,assets,shared[0])
    opt,legacy,_,_=base.prep.prev.channel.base.owner.evaluate_at(menu,q,shared[2][h],shared[-1][h])
    initial=base.run.route.run_action(rec,row,opt,legacy,assets)
    raw=initial["counts"]
    result={a:np.array(raw.get(a,raw["candidate"]),copy=True) for a in ARMS}
    # The actual field and official outcomes enter only after the decision is committed.
    value,gold=base.p.old.single_cell(rec,q)
    start=sum(bool(y) and y==shared[0][key,i]["start"] for i,y in enumerate(gold[1]))
    stats=Counter()
    if "target" in arm:
        i=arm["i"]
        t=tests[q][arm["index"]]
        assert arm["target"]==t.target and t.i==i
        evaluated,best=assess(tests,q,key,shared,model.owner.paired_priors(menu,shared[2][h][0]),source[h])
        assert evaluated["index"]==arm["index"] and abs(arm["peak"]-evaluated["peak"])<1e-10
        probe=best[1]
        actual=t.witness.column(value)
        y=arm["observed_class"]
        truth=gold[1][i]
        stats.update(tested=1,correct_target=int(t.target==truth),already_correct=int(t.incumbent==truth),
                     actual_witness=int(actual==y),actual_witness_correct=int(actual==y and t.target==truth),
                     actual_witness_wrong=int(actual==y and t.target!=truth),
                     licensed_possible=int(probe.delta[y]>.25))
        if probe.delta[y]>.25:
            decode=base.p.job.verifier.direct_decoder(rec,q,assets)
            alphabet=assets[5].get(q[1],{()})
            for v in sorted(alphabet|{value}):
                if t.witness.column(v)!=y or (i in legacy and legacy[i].delta[legacy[i].field.column(v)]>.25):
                    continue
                before=decode(v,legacy);after=decode(v,{**legacy,i:probe})
                a,b=before["candidate"],after["candidate"]
                ok=(a[1][i]==t.incumbent and b[1][i]==t.target and
                    all(z==w for j,(z,w) in enumerate(zip(a[1],b[1],strict=True)) if i!=j))
                def hits(plan):
                    return np.array(base.run.prev.audit.count(plan,q,v,gold)[0])
                def add(name,diff):
                    result[name]+=np.outer([v==value,v in alphabet],diff)
                change=hits(b)-hits(a) if ok else np.zeros(2,int)
                add("candidate",change);add("acceptance_oracle",np.maximum(change,0))
                add("rules_on_independent",hits(after["rules_on_independent"])-hits(before["rules_on_independent"]))
                trip=before["trippy_mpnet"];pointers=list(trip[1]);pointers[i]=t.target
                add("trippy_mpnet",hits((trip[0],pointers))-hits(trip))
                if v==value:
                    stats.update(factual_pass=1,factual_corrected=int(change[1]>0),factual_harmed=int(change[1]<0))
    return dict(q=q,n=initial["n"],counts={a:v.tolist() for a,v in result.items()},start=start,flags=stats)


def source_fit(records,tests,parents):
    schedule=[];samples=defaultdict(list);logs=[]
    for rec,menu,row in zip(records,tests,parents,strict=True):
        opts=sorted(menu) or [tuple(row["q"])]
        j=base.run.engine.random_index(tuple(row["key"]),SOURCE_SALT,len(opts))
        q=opts[j]
        schedule.append(dict(key=row["key"],q=q,n=len(opts)))
        if not menu:
            continue
        v,(_,refs)=base.p.old.single_cell(rec,q)
        for t in menu[q]:
            c=t.witness.column(v);r=model.role(t,refs[t.i]);w=1/len(menu[q])
            samples[row["rotation"]].append((model.design(t,r),c,w))
            logs.append(dict(key=row["key"],q=q,i=t.i,role=r,outcome=c,weight=w))
    heads={k:model.Channel.fit(samples[k]) for k in range(3)}
    return heads,schedule,logs


def route_fit(records,parents,tests,schedule,shared,head):
    data=defaultdict(list);rewards=[]
    for rec,row,menu,s in zip(records,parents,tests,schedule,strict=True):
        arms=s["fit"];j=s["j"];k=row["rotation"]
        if len(arms)==1:
            continue
        out=execute(rec,row,arms[j],menu,(k-1)%3,shared,head)
        f,u=out["counts"]["candidate"];v=[Fraction(f[1])-out["start"],Fraction(u[1],out["n"])-out["start"]]
        rewards.append(dict(key=row["key"],j=j,q=out["q"],n=out["n"],counts=[f,u],start=out["start"],rewards=list(map(str,v))))
        for b,value in zip(base.p.job.BRANCHES,v,strict=True):
            data[k,b].append((base.p.job.features(arms,b),(2 if j else -2)*(float(value)-arms[j][b+"_gain"])))
    models={}
    for k in range(3):
        for b in base.p.job.BRANCHES:
            fit=data[(k+2)%3,b]
            if fit:
                x,y=zip(*fit,strict=True);vec=DictVectorizer()
                models[k,b]=vec,Ridge(alpha=3.,solver="lsqr",tol=1e-10).fit(vec.fit_transform(x),y)
    picked=[]
    for s in schedule:
        a=s["eval"];k=s["rotation"];g=[]
        if len(a)==2 and (k,"clean") in models:
            for b in base.p.job.BRANCHES:
                vec,m=models[k,b]
                g.append(float(a[1][b+"_gain"]-a[0][b+"_gain"]+m.predict(vec.transform([base.p.job.features(a,b)]))[0]))
        picked.append(dict(key=s["key"],chosen=int(bool(g) and .75*g[0]+.25*g[1]>.30),gain=g))
    return models,rewards,picked


def main(args):
    parents,shared=base.prep.load(args)
    reference=read(ex.ROOT/"rows.json")
    assert sha(ex.ROOT/"rows.json")==read(ex.ROOT/"scores.json")["rows"]
    records=list(base.run.records_for_fit(args))
    corpus=base.run.data.original(args.archive)
    protocol=dict(model=sha(model.__file__),runner=sha(__file__),inputs=sha(args.inputs),
        previous=sha(ex.ROOT/"adjudicated-scores.json"),scope="626 rank_fit dialogues only; source, router and "
        "evaluation rotate across disjoint dialogue groups. Frozen original MPNet and native starts. Ground the "
        "reference in the last public wizard utterance via explicit writes, named properties, evidenced mention "
        "order, scoped extremes or singular deixis. Only test incompatible affirmative values for a candidate and "
        "incumbent. Field may belong to either; explicitly observing the incumbent's rival quote can invalidate its "
        "binding. Learn a three-outcome factual likelihood conditioned on source role from one allocated address per "
        "source-fitting frame. Exact 25% replacement. Share each paid observation and the newly licensed evidence with "
        "both unlocked baselines. At most one newly licensed replacement per frame; keep the original native and public "
        "priors <=.25, new MAP gap >.25, positive evidence, native .02 state gate and .30 address threshold. "
        "Frozen priors conditioned on prefix only. Alternative prioritizes expected licensed gain, likelihood separation, "
        "and MAP gap. Train the router on randomized selected-arm total net corrections; retain every zero. Also report "
        "a distinct always-read-alternative diagnostic, protection against new licenses, and an oracle that can veto "
        "only the new move. No new or old outer cohort is scored.",family=FAMILY)
    if not (ROOT/"protocol.json").exists():atomic_json(ROOT/"protocol.json",protocol)
    assert read(ROOT/"protocol.json")==protocol
    tests=[build(rec,corpus,shared[0]) for rec in records]
    for r,o in zip(parents,reference,strict=True):
        assert r["key"]==o["key"]
    if not (ROOT/"channels.joblib").exists():
        source,sched,logs=source_fit(records,tests,parents)
        atomic_json(ROOT/"source-allocation.json",sched);atomic_json(ROOT/"source-fit.json",logs)
        with atomic_binary(ROOT/"channels.joblib",replace=False) as f:joblib.dump(source,f,compress=3)
    source=joblib.load(ROOT/"channels.joblib")
    if not (ROOT/"choices.json").exists():
        schedule=[]
        for rec,m,r,old in zip(records,tests,parents,reference,strict=True):
            k=r["rotation"];q=tuple(old["q"])
            fit=choices(rec,m,q,(k-1)%3,shared,source);ev=choices(rec,m,q,(k+1)%3,shared,source)
            j=base.run.engine.random_index(tuple(r["key"]),ROUTE_SALT,len(fit))
            schedule.append(dict(key=r["key"],rotation=k,fit=fit,eval=ev,j=j))
        atomic_json(ROOT/"schedule.json",schedule)
        routers,rewards,picks=route_fit(records,parents,tests,schedule,shared,source)
        atomic_json(ROOT/"route-fit.json",rewards)
        with atomic_binary(ROOT/"routers.joblib",replace=False) as f:joblib.dump(routers,f,compress=3)
        atomic_json(ROOT/"choices.json",dict(rows=picks,receipts={k:sha(ROOT/k) for k in
            ("protocol.json","channels.joblib","source-allocation.json","source-fit.json","schedule.json","route-fit.json","routers.joblib")}))
    frozen=read(ROOT/"choices.json")
    assert all(sha(ROOT/f)==h for f,h in frozen["receipts"].items())
    schedule=read(ROOT/"schedule.json")
    print("Frozen proposals, source likelihoods and route decisions",sum(len(r["eval"])>1 for r in schedule),flush=True)
    if not (ROOT/"rows.json").exists():
        rows=[]
        for rec,r,menu,s,decision in zip(records,parents,tests,schedule,frozen["rows"],strict=True):
            assert r["key"]==s["key"]==decision["key"]
            outs=[execute(rec,r,a,menu,(r["rotation"]+1)%3,shared,source) for a in s["eval"]]
            rows.append(dict(key=r["key"],labels=r["endpoints"],chosen=decision["chosen"],options=outs))
        atomic_json(ROOT/"rows.json",rows)
    rows=read(ROOT/"rows.json");totals={}
    controls=[*ARMS[1:],"previous_policy"]
    for panel in ("primary","forced","original"):
        mm=[];units=[];flags=Counter()
        for r,old in zip(rows,reference,strict=True):
            o=r["options"][r["chosen"] if panel=="primary" else -1 if panel=="forced" else 0]
            mm.append([*[base.run.engine.point(o["counts"][a],o["n"]) for a in ARMS],
                       base.run.engine.point(old["counts"]["candidate"],old["n"])])
            units.append(dict(key=[(r["key"][0],)],endpoints=r["labels"]));flags.update(o["flags"])
        totals[panel]=dict(comparisons=base.run.prev.audit.stats.comparisons(units,np.array(mm,float),
                           dict(metrics=["state","copy_source"],controls=controls),FAMILY),flags=flags)
    atomic_json(ROOT/"scores.json",dict(panels=totals,family=FAMILY,rows=sha(ROOT/"rows.json"),choices=sha(ROOT/"choices.json")))
    print({p:v["flags"] for p,v in totals.items()},flush=True)


if __name__=="__main__":
    main(base.prep.prev.prev.parser().parse_args())
