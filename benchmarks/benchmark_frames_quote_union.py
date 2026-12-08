"""Rank proposals from two public offer menus by the source gain when their single witness fires."""
from collections import Counter, defaultdict
from dataclasses import replace

import joblib
import numpy as np
from scipy.special import softmax

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_episode_witness as past

trial, base = past.trial, past.base
ROOT = past.ROOT / "combined"
FAMILY = past.FAMILY + 512
ARMS = [*trial.ARMS, "native_independent", "native_trippy", "previous_policy"]


def save(name, value):
    path=ROOT/name
    if path.exists():
        assert trial.read(path)==value
    else:
        atomic_json(path,value)


def union(earlier, last):
    union_menu=defaultdict(list)
    for q in sorted(set(earlier)|set(last)):
        for menu,peer,origin in ((earlier,last,"earlier"),(last,earlier,"last")):
            names={(t.i,t.target) for t in peer.get(q,())}
            for t in menu.get(q,()):
                union_menu[q].append(replace(t,features={**t.features,"origin":origin,
                                                         "both_menus":(t.i,t.target) in names}))
    return union_menu


def features(t, info, confirmed):
    ids=info["ids"]
    weights=np.asarray(info["p"])
    ti,oi=ids.index(t.target),ids.index(t.incumbent)
    x={**t.features, "confirmed":confirmed, "incumbent_prior":float(weights[oi]),
       "alternative_prior":float(weights[ti]),"log_odds":float(np.log(max(weights[ti],1e-12)/max(weights[oi],1e-12))),
       "prior_rank":int(np.count_nonzero(weights>weights[ti]))}
    return {**x,**{str(confirmed)+"_"+k:v for k,v in x.items()}}


def heads_for(records,menus,parents,shared):
    read_heads,allocation,log=trial.source_fit(records,menus,parents)
    examples=defaultdict(list)
    for rec,m,r,a in zip(records,menus,parents,allocation,strict=True):
        if not m:continue
        q=tuple(a["q"])
        actual,(_,truth)=base.p.old.single_cell(rec,q)
        alpha=frozenset(shared[1][5].get(q[1],{()}))
        for t in m[q]:
            y=("target","incumbent","other").index(trial.model.role(t,truth[t.i]))
            pos=1 if t.target==q[0] else 2
            hit=.75*(t.witness.column(actual)==pos)+.25*trial.model.noise(t.witness,alpha)[pos]
            for confirmed,mass in ((True,hit),(False,1-hit)):
                if mass>0:
                    examples[r["rotation"]].append((features(t,shared[0][tuple(r["key"]),t.i],confirmed),y,mass/len(m[q])))
    rank_heads={k:trial.model.Channel.fit(v) for k,v in examples.items()}
    return read_heads,rank_heads,allocation,log


def rank_menu(menu,priors,key,head):
    by_address={}
    for q,items in menu.items():
        x=[features(t,priors[key,t.i],True) for t in items]
        role=softmax(head.vec.transform(x)@head.weights,axis=1)
        # Role "other" earns zero whichever of the two identities is predicted.
        best=int(np.argmax(role[:,0]-role[:,1]))
        by_address[q]=[items[best]]
    return by_address


def native_controls(rec,r,a,menu,h,shared,heads):
    out=trial.execute(rec,r,a,menu,h,shared,heads)
    original=trial.execute(rec,r,base.p.option(tuple(a["q"])),{},h,shared,heads) if a["peak"]>.25 else out
    for extra,n in (("native_independent","rules_on_independent"),("native_trippy","trippy_mpnet")):
        out["counts"][extra]=original["counts"][n]
    return out


def main(args):
    parents,shared=base.prep.load(args)
    corpus=base.run.data.original(args.archive)
    records=list(base.run.records_for_fit(args))
    ancestor=trial.read(past.ROOT/"rows.json")
    assert sha(past.ROOT/"rows.json")==trial.read(past.ROOT/"scores.json")["rows"]
    save("protocol.json",dict(model=sha(__file__),source=sha(args.inputs),
        parent_scores=sha(past.ROOT/"scores.json"),parent_ceiling=sha(past.ROOT/"coverage-ceiling.json"),
        generators=[sha(past.model.__file__),sha(past.previous.model.__file__)], family=FAMILY,
        design="Union of unbound last clauses and older two-attribute offers. Randomize one training field "
        "per frame. Train a three-way source-role head using the factual and uniform expected frequency "
        "of both confirming and nonconfirming returns of that same field. At each address keep one proposal "
        "by predicted target-minus-incumbent probability GIVEN a confirming return. Train a separate "
        "conditional observation head and a randomized total-net-correction route head. Use the original "
        "prior margin, MAP margin >.25, .30 address and .02 state thresholds. Rotate both source heads, "
        "routing and scoring on nonoverlapping training dialogues. Keep original frozen MPNet, common address "
        "and response, 25% replacement, native controls and controls with the same offered evidence. "
        "Ablate supervised nomination at the same selected address, and report forced alternatives."))
    menus=[]
    for rec,p,row in zip(records,parents,ancestor,strict=True):
        sanitized=base.run.study.design.public_record(rec)
        key=sanitized[0].original[0][0].key
        assert list(key)==p["key"]==row["key"]
        menus.append(union(past.model.from_record(sanitized,corpus,shared[0]),
                           past.previous.model.candidates(sanitized,corpus,shared[0])))
    if not (ROOT/"heads.joblib").exists():
        head,rank,alloc,log=heads_for(records,menus,parents,shared)
        save("allocations.json",alloc);save("source-fit.json",log)
        with atomic_binary(ROOT/"heads.joblib",replace=False) as f:joblib.dump((head,rank),f,compress=3)
    head,rank=joblib.load(ROOT/"heads.joblib")
    fit_menus=[];eval_menus=[]
    for p,m in zip(parents,menus,strict=True):
        key=tuple(p["key"]);k=p["rotation"]
        fit_menus.append(rank_menu(m,shared[0],key,rank[(k-1)%3]))
        eval_menus.append(rank_menu(m,shared[0],key,rank[(k+1)%3]))
    if not (ROOT/"choices.json").exists():
        schedule=[]
        for rec,p,a,fm,em in zip(records,parents,ancestor,fit_menus,eval_menus,strict=True):
            key=tuple(p["key"]);q=tuple(a["options"][a["chosen"]]["q"]);k=p["rotation"]
            fit=trial.choices(rec,fm,q,(k-1)%3,shared,head);ev=trial.choices(rec,em,q,(k+1)%3,shared,head)
            schedule.append(dict(key=p["key"],rotation=k,fit=fit,eval=ev,
                                 j=base.run.engine.random_index(key,trial.ROUTE_SALT,len(fit))))
        save("schedule.json",schedule)
        routers,rewards,decision=trial.route_fit(records,parents,fit_menus,schedule,shared,head)
        save("rewards.json",rewards)
        with atomic_binary(ROOT/"routers.joblib") as f:joblib.dump(routers,f,compress=3)
        save("choices.json",dict(rows=decision,receipts={n:sha(ROOT/n) for n in
             ("protocol.json","allocations.json","source-fit.json","heads.joblib","schedule.json","rewards.json","routers.joblib")}))
    lock=trial.read(ROOT/"choices.json");schedule=trial.read(ROOT/"schedule.json")
    assert all(sha(ROOT/f)==v for f,v in lock["receipts"].items())
    print("Frozen",sum(len(s["eval"])>1 for s in schedule),"alternatives",flush=True)
    if not (ROOT/"rows.json").exists():
        rows=[]
        for rec,p,s,em,m,choice in zip(records,parents,schedule,eval_menus,menus,lock["rows"],strict=True):
            assert choice["key"]==s["key"]==p["key"]
            h=(p["rotation"]+1)%3;k=tuple(p["key"])
            outs=[]
            for a in s["eval"]:
                q=tuple(a["q"]);o=native_controls(rec,p,a,em,h,shared,head)
                if len(m.get(q,()))>1:
                    priors=trial.pair_priors(rec,h,shared)
                    no_rank,_=trial.assess(m,q,k,shared,priors,head[h])
                    ablated=trial.execute(rec,p,no_rank,m,h,shared,head)
                else:
                    ablated=o
                o["counts"]["no_supervised_nomination"]=ablated["counts"]["candidate"]
                if a.get("target"):
                    t=em[q][0];o["nomination"]=dict(i=t.i,target=t.target,origin=t.features["origin"],
                                                      both=t.features["both_menus"])
                outs.append(o)
            rows.append(dict(key=p["key"],labels=p["endpoints"],chosen=choice["chosen"],options=outs))
        save("rows.json",rows)
    rows=trial.read(ROOT/"rows.json")
    old={tuple(r["key"]):r["options"][r["chosen"]] for r in ancestor}
    panels={}
    for name,choose in (("primary",lambda r:r["chosen"]),("forced",lambda r:-1),("original",lambda r:0)):
        def point(r,arm):
            if arm=="previous_policy":return past.paired.point(old[tuple(r["key"])],"candidate")
            return past.paired.point(r["options"][choose(r)],arm)
        methods=[*ARMS,"no_supervised_nomination"]
        panels[name]=past.paired.paired(rows,methods,point,FAMILY)
    save("scores.json",dict(family=FAMILY,panels=panels,rows=sha(ROOT/"rows.json"),choices=sha(ROOT/"choices.json")))
    print(panels["primary"]["copy_source"],flush=True)


if __name__=="__main__":
    main(base.prep.prev.prev.parser().parse_args())
