"""Cross-fit source odds from the language of the request and replay one-read decisions."""
from collections import Counter, defaultdict
from fractions import Fraction

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_quote_union as prev
from . import edit_closure_frames_grounded_request as model

trial,base=prev.trial,prev.base
ROOT=prev.ROOT/"request-odds"
FAMILY=prev.FAMILY+384
ARMS=[*base.run.ARMS,"no_new_gate","unchanged_prior","previous_policy"]
TRAVEL=("or_city","dst_city","budget","str_date","n_adults")


def save(name,value):
    path=ROOT/name
    if path.exists():assert trial.read(path)==value
    else:atomic_json(path,value)


def choices(menu, anchor, pub, shared, score, paired, head):
    ids_by_pos=[shared[0][pub.key,i]["ids"] for i in range(len(pub.links))]
    assert len(paired)==len(score)
    updated=[model.tilt(paired[i],z) for i,z in enumerate(score)]
    actions={}
    for q in sorted(set(menu)|{anchor}):
        group=menu.get(q,[])
        if not group:
            actions[q]=base.p.option(q),None
            continue
        assert len(group)==1
        t=group[0];ids=ids_by_pos[t.i]
        ti,ci=ids.index(t.target),ids.index(t.incumbent)
        ps=paired[t.i];p=updated[t.i];info=shared[0][pub.key,t.i]
        cond=head.conditional(t,ids)
        alpha=frozenset(shared[1][5].get(q[1],{()}));nu=trial.model.noise(t.witness,alpha)
        # Check every original pre-read margin in addition to the new public one.
        probe,stat=trial.model.evaluate(t,p,np.asarray(info["p"]),ids,cond,nu)
        arm=base.p.option(q)
        col=stat["observed_class"]
        support=float(cond[ti,col]-cond[ci,col])
        if ps[ti]-ps[ci]>.25:
            probe.delta[:]=0
            for name in ("peak","clean_gain","noise_gain","clean_licenses","noise_licenses"):stat[name]=0.
        arm.update(stat,i=t.i,target=t.target,support=support,links=int(stat["peak"]>.25),
                   before=float(p[ti]-p[ci]), inherited=float(ps[ti]-ps[ci]),read_target=t.q[0]==t.target)
        actions[q]=(arm,(t,probe))
    others=[q for q in actions if q!=anchor]
    qs=[anchor]+([min(others,key=lambda q:trial.arm_key(actions[q][0]))] if others else [])
    return actions,[actions[q][0] for q in qs]


def snapshot(rec,row,arm,test,h,shared,heads):
    q=tuple(arm["q"])
    native=trial.execute(rec,row,base.p.option(q),{},h,shared,heads)
    counts={a:np.asarray(native["counts"][a]).copy() for a in base.run.ARMS}
    counts["no_new_gate"]=counts["candidate"].copy()
    flags=Counter();info=None
    if test:
        t,b=test;v,gold=base.p.old.single_cell(rec,q);i=t.i;truth=gold[1][i]
        col=arm["observed_class"];factual=(t.witness.column(v)==col)
        flags.update(nominated=1,right=int(t.target==truth),factual_match=int(factual),
                     right_and_matched=int(t.target==truth and factual),licensed=int(arm["peak"]>.25))
        info=dict(target=t.target,truth=truth,i=i,matched=factual,before=arm["before"],
                  inherited=arm["inherited"],post=arm["margin"])
        if arm["peak"]>.25:
            table=base.p.routing.search.FrameMenu(rec,shared[1],shared[0])
            _,legacy,_,_=base.prep.prev.channel.base.owner.evaluate_at(table,q,shared[2][h],shared[-1][h])
            decode=base.p.job.verifier.direct_decoder(rec,q,shared[1])
            alpha=shared[1][5].get(q[1],{()})
            for val in sorted(alpha|{v}):
                if b.field.column(val)!=col or (i in legacy and legacy[i].delta[legacy[i].field.column(val)]>.25):continue
                before=decode(val,legacy);after=decode(val,{**legacy,i:b})
                cand=before["candidate"];alt=after["candidate"]
                ok=(cand[1][i]==t.incumbent and alt[1][i]==t.target and
                    all(x==y for j,(x,y) in enumerate(zip(cand[1],alt[1],strict=True)) if i!=j))
                ptr=list(before["trippy_mpnet"][1]);ptr[i]=t.target
                revised={"rules_on_independent":after["rules_on_independent"],
                         "trippy_mpnet":(before["trippy_mpnet"][0],ptr)}
                if ok:revised["candidate"]=alt
                for a,plan in revised.items():
                    def hit(z):return np.asarray(base.run.prev.audit.count(z,q,val,gold)[0])
                    delta=hit(plan)-hit(before[a]);counts[a]+=np.outer([val==v,val in alpha],delta)
                    if a=="candidate" and val==v:
                        flags.update(corrected=int(delta[1]>0),harmed=int(delta[1]<0))
    return dict(q=q,n=native["n"],start=native["start"],counts={k:v.tolist() for k,v in counts.items()},
                flags=flags,nomination=info)


def train_router(records,parents,fit,schedules,shared,heads):
    samples=defaultdict(list);rewards=[]
    for rec,row,acts,s in zip(records,parents,fit,schedules,strict=True):
        arms=s["fit"];j=s["j"];k=row["rotation"]
        if len(arms)==1:continue
        arm=arms[j];o=snapshot(rec,row,arm,acts[tuple(arm["q"])][1],(k-1)%3,shared,heads)
        f,u=o["counts"]["candidate"]
        reward=(Fraction(f[1])-o["start"],Fraction(u[1],o["n"])-o["start"])
        rewards.append(dict(key=row["key"],j=j,q=o["q"],rewards=list(map(str,reward))))
        for b,g in zip(base.p.job.BRANCHES,reward,strict=True):
            samples[k,b].append((base.p.job.features(arms,b),(2 if j else -2)*(float(g)-arm[b+"_gain"])))
    routers={}
    for (k,b),pairs in samples.items():
        x,y=zip(*pairs);vec=DictVectorizer()
        routers[k,b]=vec,Ridge(alpha=3.,solver="lsqr",tol=1e-10).fit(vec.fit_transform(x),y)
    picks=[]
    for s in schedules:
        a=s["eval"];g=[];k=s["rotation"]
        if len(a)==2:
            for b in base.p.job.BRANCHES:
                vec,head=routers[(k+2)%3,b]
                g.append(float(a[1][b+"_gain"]-a[0][b+"_gain"]+head.predict(vec.transform([base.p.job.features(a,b)]))[0]))
        picks.append(dict(key=s["key"],chosen=int(bool(g) and .75*g[0]+.25*g[1]>.30),gains=g))
    return routers,rewards,picks


def prepare(args):
    parents,shared=base.prep.load(args)
    records=list(base.run.records_for_fit(args));corpus=base.run.data.original(args.archive)
    old=trial.read(prev.ROOT/"rows.json")
    assert sha(prev.ROOT/"rows.json")==trial.read(prev.ROOT/"scores.json")["rows"]
    assert sha(prev.ROOT/"heads.joblib")==trial.read(prev.ROOT/"choices.json")["receipts"]["heads.joblib"]
    heads,ranks=joblib.load(prev.ROOT/"heads.joblib")
    menus=[];design=[];ys=[];groups=defaultdict(set)
    for rec,p,r in zip(records,parents,old,strict=True):
        masked=base.run.study.design.public_record(rec)
        pub,a,b=masked[0].original[0];assert a is b is None
        assert p["key"]==r["key"]==list(pub.key);groups[p["rotation"]].add(pub.key[0])
        menus.append(prev.union(prev.past.model.from_record(masked,corpus,shared[0]),
                                prev.past.previous.model.candidates(masked,corpus,shared[0])))
        design.append(model.utterance_rows(pub,masked[3][0],shared[0]))
        ys.append(base.run.prev.base.run.base.prev.native.target(rec[0].original[0][2],pub)[1])
    assert len(set.union(*groups.values()))==sum(map(len,groups.values()))==626
    return parents,shared,records,old,heads,ranks,menus,design,ys


def main(args):
    save("protocol.json",dict(code=sha(__file__),model=sha(model.__file__),parent=sha(prev.ROOT/"scores.json"),
        survey=sha(prev.ROOT/"margin-audit.json"),data=sha(args.inputs),family=FAMILY,
        design="Three disjoint dialogue roles inside rank_fit. Learn a conditional source prior by contrasting the "
        "same public request with every historical referent, distinguishing accepted, rejected, directional, "
        "approximate entity matches, quantities, competing explanations and argument agreement. Reuse frozen "
        "MPNet and frozen union nomination and read-likelihood models. Prior is common to all addresses. "
        "Require original raw, paired, and new pre-read margins <=0.25, positive likelihood evidence, post MAP "
        "and >0.25 margin; state and routing thresholds 0.02/0.30. Fit routing on realized correction relative "
        "to fixed start with randomized single read; score 25% uniform replacement exactly. Use same paid "
        "field and newly licensed signals for the independent and same-start TripPy controls."))
    parents,shared,records,old,heads,ranks,menus,design,ys=prepare(args)
    if not (ROOT/"request-heads.joblib").exists():
        samples=defaultdict(list)
        for r,x,y in zip(parents,design,ys,strict=True):
            for i,(xi,yi) in enumerate(zip(x,y,strict=True)):
                info=shared[0][tuple(r["key"]),i]
                samples[r["rotation"]].append(model.TrainingReference(info["ids"],xi,np.array(info["p"]),info["ids"].index(yi)))
        fitted={k:model.learner.fit(rows) for k,rows in samples.items()}
        with atomic_binary(ROOT/"request-heads.joblib",replace=False) as stream:joblib.dump(fitted,stream,compress=3)
    fitted=joblib.load(ROOT/"request-heads.joblib")
    schedule=[];priors=[];fit=[];ev=[];evmenus=[]
    for rec,r,ancestor,m,x,truth in zip(records,parents,old,menus,design,ys,strict=True):
        pub=rec[0].original[0][0];k=r["rotation"];q=tuple(ancestor["options"][ancestor["chosen"]]["q"])
        opts=[]
        for h,mode in (((k-1)%3,"fit"),((k+1)%3,"eval")):
            paired=trial.pair_priors(rec,h,shared) if pub.links else []
            ranked=prev.rank_menu(m,shared[0],pub.key,ranks[h])
            vec,w=fitted[h]
            z=[vec.transform(rows)@w for rows in x]
            acts,arms=choices(ranked,q,pub,shared,z,paired,heads[h]);opts.append(arms)
            if mode=="fit":fit.append(acts)
            else:
                ev.append(acts);evmenus.append(ranked)
                for i,y in enumerate(truth):
                    info=shared[0][pub.key,i];pp=paired[i];new=model.tilt(pp,z[i])
                    priors.append(dict(key=r["key"],i=i,truth=int(y),start=info["start"],ids=info["ids"],
                                      old=pp.tolist(),updated=new.tolist()))
        schedule.append(dict(key=r["key"],rotation=k,fit=opts[0],eval=opts[1],
                             j=base.run.engine.random_index(pub.key,trial.ROUTE_SALT,len(opts[0]))))
    save("schedule.json",schedule)
    if not (ROOT/"choices.json").exists():
        routers,rewards,picks=train_router(records,parents,fit,schedule,shared,heads)
        save("rewards.json",rewards)
        with atomic_binary(ROOT/"routers.joblib") as stream:joblib.dump(routers,stream,compress=3)
        save("choices.json",dict(rows=picks,receipts={n:sha(ROOT/n) for n in
                 ("schedule.json","protocol.json","request-heads.joblib","rewards.json","routers.joblib")}))
    lock=trial.read(ROOT/"choices.json")
    assert all(sha(ROOT/n)==v for n,v in lock["receipts"].items())
    save("public-priors.json",priors)
    print("Frozen routes",sum(r["chosen"] for r in lock["rows"]),flush=True)
    if not (ROOT/"rows.json").exists():
        rows=[]
        for rec,p,s,acts,m,d in zip(records,parents,schedule,ev,evmenus,lock["rows"],strict=True):
            h=(p["rotation"]+1)%3;options=[]
            assert p["key"]==s["key"]==d["key"]
            for arm in s["eval"]:
                q=tuple(arm["q"]);out=snapshot(rec,p,arm,acts[q][1],h,shared,heads)
                if q in m:
                    orig,_=trial.assess(m,q,tuple(p["key"]),shared,trial.pair_priors(rec,h,shared),heads[h])
                    ablation=trial.execute(rec,p,orig,m,h,shared,heads)
                    out["counts"]["unchanged_prior"]=ablation["counts"]["candidate"]
                else:out["counts"]["unchanged_prior"]=out["counts"]["candidate"]
                options.append(out)
            rows.append(dict(key=p["key"],labels=p["endpoints"],chosen=d["chosen"],options=options))
        save("rows.json",rows)
    rows=trial.read(ROOT/"rows.json")
    olds={tuple(r["key"]):r["options"][r["chosen"]] for r in old};panels={}
    for name,choose in (("primary",lambda r:r["chosen"]),("forced",lambda r:-1),("original",lambda r:0)):
        def score(r,arm):
            if arm=="previous_policy":return prev.past.paired.point(olds[tuple(r["key"])], "candidate")
            return prev.past.paired.point(r["options"][choose(r)],arm)
        panels[name]=prev.past.paired.paired(rows,ARMS,score,FAMILY)
    save("scores.json",dict(panels=panels,family=FAMILY,rows=sha(ROOT/"rows.json"),choices=sha(ROOT/"choices.json"),
                             priors=sha(ROOT/"public-priors.json")))
    print(panels["primary"]["copy_source"]["comparisons"]["trippy_mpnet"],flush=True)


if __name__=="__main__":
    main(base.prep.prev.prev.parser().parse_args())
