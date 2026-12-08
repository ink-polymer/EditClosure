"""Separate public source ranking from the incremental effect of one fixed historical read."""
from collections import Counter, defaultdict
from fractions import Fraction

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_frames_offer_constraints as base
from . import edit_closure_frames_public_reference_prior as model


ROOT = base.ROOT / "shared-preread-prior"
MODES = ("semantic","role_only","inherited")
ARMS = ("candidate","fixed_plan","rules_on_independent","trippy_mpnet","source_off",
        "role_only","inherited","previous_policy")
PUBLIC = ("semantic","role_only","inherited","start")
FAMILY = base.FAMILY + 128
read = base.run.prev.read


def fit(args, parents, shared):
    groups = defaultdict(list)
    units = defaultdict(set)
    for rec,row in zip(base.run.records_for_fit(args),parents,strict=True):
        fold = row["rotation"]
        ctx = base.context(rec,fold,shared)
        units[fold].add(ctx.pub.key[0])
        if not ctx.specs:
            continue
        # Official target used only for fitting the supervised source head.
        pub,_,turn = rec[0].original[0]
        _,refs = base.run.prev.base.run.base.prev.native.target(turn,pub)
        group = [(model.reference(ctx,i),g) for i,g in enumerate(refs)]
        groups[fold].append((pub.embedding,group))
    assert sum(map(len,units.values()))==len(set.union(*units.values()))==626
    heads = {k:model.PublicHead.fit(group) for k,group in groups.items()}
    with atomic_binary(ROOT/"public-models.joblib",replace=False) as f:
        joblib.dump(heads,f,compress=3)
    atomic_json(ROOT/"model-freeze.json",dict(models=sha(ROOT/"public-models.joblib"),
                training={k:dict(dialogues=sorted(units[k]),frames=len(v),
                                 references=sum(len(refs) for _,refs in v)) for k,v in groups.items()},
                protocol=sha(ROOT/"protocol.json")))


def verify_parent():
    root = base.ROOT
    scores, schedule, choices, rows = [read(root/f) for f in ("scores.json","schedule.json","choices.json","rows.json")]
    assert scores["rows"]==sha(root/"rows.json") and scores["choices"]==sha(root/"choices.json")
    assert all(sha(root/f)==v for f,v in choices["receipts"].items())
    logs = {tuple(r["key"]):r for r in read(root/"route-training.json")}
    routers = joblib.load(root/"routers.joblib")
    sums = defaultdict(lambda:[Fraction(),Fraction()])
    stats, fit = Counter(), defaultdict(list)
    for r,s,c,old in zip(rows,schedule,choices["choices"],read(base.prev.ROOT/"rows.json"),strict=True):
        key=tuple(r["key"]);k=s["rotation"];arms=s["fit"];j=s["j"]
        assert r["key"]==s["key"]==c["key"]==old["key"]
        assert j==base.run.engine.random_index(key,"published-constraints-one-address",len(arms))
        assert (key in logs)==(len(arms)>1)
        if key in logs:
            logged=logs[key]
            assert logged["j"]==j and logged["q"]==arms[j]["q"]
            real,uniform=logged["counts"]
            rewards=[Fraction(real[1])-logged["start"],Fraction(uniform[1],logged["n"])-logged["start"]]
            assert rewards==list(map(Fraction,logged["rewards"]))
            for branch,v in zip(base.p.job.BRANCHES,rewards,strict=True):
                fit[k,branch].append((base.p.job.features(arms,branch),(2 if j else -2)*(float(v)-arms[j][branch+"_gain"])))
        gains=[]
        if len(s["eval"])>1 and (k,"clean") in routers:
            for b in base.p.job.BRANCHES:
                vec,head=routers[k,b]
                a=s["eval"]
                gains.append(a[1][b+"_gain"]-a[0][b+"_gain"]+head.predict(vec.transform([base.p.job.features(a,b)]))[0])
        np.testing.assert_allclose(c["gains"],gains)
        assert c["chosen"]==r["chosen"]==int(bool(gains) and 3*gains[0]+gains[1]>1.2)
        stats["paired_fit"]+=len(arms)>1
        stats["had_alternative"]+=len(s["eval"])>1
        stats["chose_alternative"]+=c["chosen"]
        for panel,idx in (("primary",c["chosen"]),("forced",len(s["eval"])-1),("original_address",0)):
            o=r["options"][idx]
            assert o["q"]==s["eval"][idx]["q"]
            for a in [*base.ARMS,"previous_policy"]:
                at=old["options"][old["chosen"]] if a=="previous_policy" else o
                f,u=at["counts"]["candidate" if a=="previous_policy" else a]
                for m in range(2):
                    sums[panel,a][m]+=(3*f[m]+Fraction(u[m],at["n"]))/4
            for name,v in o["audit"].items():
                stats[panel+"_"+name]+=v
    for (k,b),(vec,head) in routers.items():
        inputs,targets=zip(*fit[(k+2)%3,b],strict=True)
        x=vec.transform(inputs).toarray(); y=np.array(targets); centered=x-x.mean(axis=0)
        w=np.linalg.solve(centered.T@centered+3*np.eye(x.shape[1]),centered.T@(y-y.mean()))
        np.testing.assert_allclose(w,head.coef_,atol=1e-7)
        np.testing.assert_allclose(y.mean()-x.mean(axis=0)@w,head.intercept_,atol=1e-7)
    for panel,tables in scores["panels"].items():
        for i,metric in enumerate(("state","copy_source")):
            result=tables[metric];factor=Fraction(100,result["denominator"])
            candidate=sums[panel,"candidate"][i]
            assert abs(float(candidate*factor)-result["candidate_pct"])<1e-8
            for a,comparison in result["comparisons"].items():
                assert abs(float((candidate-sums[panel,a][i])*factor)-comparison["delta_pp"])<1e-8
    return rows,dict(stats)


def public_scores(refs, priors, truth):
    audit = []
    for i,(ref,gold) in enumerate(zip(refs,truth,strict=True)):
        g=ref.ids.index(gold)
        a=dict(i=i,truth=int(gold),start=ref.ids[ref.start],prediction={},truth_probability={},gold_margin={})
        for mode in MODES:
            prior=priors[mode][i]
            a["prediction"][mode]=ref.ids[int(np.argmax(prior))]
            a["truth_probability"][mode]=float(prior[g])
            a["gold_margin"][mode]=float(prior[g]-prior[ref.start])
        a["prediction"]["start"]=a["start"]
        audit.append(a)
    return audit


def native_scores(rec, row, ctx, q, fold, shared, probes, real, gold, past):
    assets=shared[1]
    opt,legacy,_,_=base.prep.prev.channel.base.owner.evaluate_at(ctx.menu,q,shared[2][fold],shared[-1][fold])
    raw=base.run.route.run_action(rec,row,opt,legacy,assets)
    counts={a:np.array(raw["counts"].get(a,raw["counts"]["candidate"])) for a in ARMS}
    assert raw["n"]==past["n"] and counts["candidate"].tolist()==past["counts"]["source_off"]
    counts["previous_policy"]=np.array(past["counts"]["candidate"])
    stats=Counter()
    if any(probes.values()):
        decode=base.p.job.verifier.direct_decoder(rec,q,assets)
        alphabet=assets[5].get(q[1],{()})
        assert len(alphabet)==raw["n"]
        for value in sorted(alphabet|{real}):
            active={}
            for mode,options in probes.items():
                for i,probe in options.items():
                    j=probe.field.column(value)
                    if probe.delta[j]>.25 and not(i in legacy and legacy[i].delta[legacy[i].field.column(value)]>.25):
                        assert mode not in active
                        active[mode]=(i,probe,j)
            if not active:
                continue
            start=decode(value,legacy)
            def hit(plan):
                return np.asarray(base.run.prev.audit.count(plan,q,value,gold)[0])
            def add(name,new,old):
                delta=hit(new)-hit(old)
                counts[name]+=np.outer([value==real,value in alphabet],delta)
                return delta
            for mode,(i,probe,j) in active.items():
                after=decode(value,{**legacy,i:probe})
                old,new=start["candidate"],after["candidate"]
                legal=(old[1][i]==shared[0][ctx.pub.key,i]["start"] and new[1][i]==probe.predicted[j] and
                       all(x==y for t,(x,y) in enumerate(zip(old[1],new[1],strict=True)) if t!=i))
                arm="candidate" if mode=="semantic" else mode
                delta=add(arm,new if legal else old,old)
                if value==real:
                    stats[mode+"_factual_licensed"]+=1
                    stats[mode+"_factual_moved"]+=int(legal and new[1][i]!=old[1][i])
                    stats[mode+"_factual_corrected"]+=int(delta[1]>0)
                    stats[mode+"_factual_harmed"]+=int(delta[1]<0)
                if mode=="semantic":
                    # The original equal-read controls get the very same purchased
                    # evidence. The locked plan retains its original binding.
                    add("rules_on_independent",after["rules_on_independent"],start["rules_on_independent"])
                    trip=start["trippy_mpnet"]
                    pointers=list(trip[1]);pointers[i]=int(probe.predicted[j])
                    add("trippy_mpnet",(trip[0],pointers),trip)
    return {a:c.tolist() for a,c in counts.items()},dict(stats)


def score(rows):
    units=[dict(key=[(r["key"][0],)],endpoints=r["labels"]) for r in rows]
    rule=lambda names:dict(metrics=["state","copy_source"],controls=list(names[1:]))
    primary=np.array([[base.run.engine.point(r["counts"][a],r["n"]) for a in ARMS] for r in rows],dtype=float)
    pm=np.array([[[0,sum(bool(z["truth"]) and z["prediction"][a]==z["truth"] for z in r["public"])]
                  for a in PUBLIC] for r in rows],float)
    paired=base.run.prev.audit.stats.comparisons
    totals=Counter()
    for r in rows:
        totals.update(r["audit"])
        for z in r["public"]:
            if not z["truth"]:
                continue
            for mode in MODES:
                pred=z["prediction"][mode]
                inc=z["start"]
                totals[mode+"_public_fixed"]+=int(pred==z["truth"]!=inc)
                totals[mode+"_public_broke"]+=int(pred!=z["truth"]==inc)
                totals[mode+"_public_nll"]-=np.log(z["truth_probability"][mode])
    return dict(primary=paired(units,primary,rule(ARMS),FAMILY),
                preread=paired(units,pm,rule(PUBLIC),FAMILY)["copy_source"],diagnosis=dict(totals))


def main(args):
    prior_rows,parent_audit=verify_parent()
    parents,shared=base.prep.load(args)
    protocol=dict(code=sha(__file__),model=sha(model.__file__),inputs=sha(args.inputs),
                  parent=sha(base.ROOT/"scores.json"),address_lock=sha(base.ROOT/"choices.json"),
                  weights=sha(base.ROOT/"weights.joblib"),family=FAMILY,
                  design="One fixed previously chosen primary address per rank_fit frame. "
                  "Fit reference-specific role features plus 16 frozen-MPNet coordinates on a single dialogue "
                  "rotation, with role-only and inherited controls. Conserve this public prior for every read "
                  "by matching the clean source and field margins. Preserve previous priors, old world-average "
                  "and new preread <=.25, posterior >.25, native .02 state guard, one response. "
                  "Freeze before evaluation. Separate public MAP from licensed changes in the actual decoder. "
                  "Keep same starting state for all methods and share the source evidence with strong controls.")
    if not (ROOT/"protocol.json").exists():
        atomic_json(ROOT/"protocol.json",protocol)
    assert read(ROOT/"protocol.json")==protocol
    if not (ROOT/"public-models.joblib").exists():
        fit(args,parents,shared)
    freeze=read(ROOT/"model-freeze.json")
    assert freeze["protocol"]==sha(ROOT/"protocol.json") and freeze["models"]==sha(ROOT/"public-models.joblib")
    heads=joblib.load(ROOT/"public-models.joblib")
    weights=joblib.load(base.ROOT/"weights.joblib")
    print("Fitted and frozen", {k:(len(v['dialogues']),v['references']) for k,v in freeze['training'].items()},flush=True)
    if not (ROOT/"rows.json").exists():
        rows=[]
        roles={int(k):set(v["dialogues"]) for k,v in freeze["training"].items()}
        for rec,row,old in zip(base.run.records_for_fit(args),parents,prior_rows,strict=True):
            k=row["rotation"];h=(k+1)%3
            ctx=base.context(rec,h,shared)
            assert row["key"]==old["key"]==list(ctx.pub.key) and ctx.pub.key[0] not in roles[h]
            past=old["options"][old["chosen"]];q=tuple(past["q"])
            refs=[model.reference(ctx,i) for i in range(len(ctx.specs))]
            # No true response or target is passed to reference(), predict(), or select().
            priors={mode:[heads[h].predict(ref,ctx.pub.embedding,mode) for ref in refs] for mode in MODES}
            probes={mode:model.select(ctx,q,shared[2][h][2],weights[h,"candidate"],priors[mode]) for mode in MODES}
            real,gold=base.p.old.single_cell(rec,q)
            audit=public_scores(refs,priors,gold[1])
            counts,diag=native_scores(rec,row,ctx,q,h,shared,probes,real,gold,past)
            rows.append(dict(key=old["key"],q=q,labels=old["labels"],n=past["n"],public=audit,counts=counts,audit=diag))
        atomic_json(ROOT/"rows.json",rows)
    rows=read(ROOT/"rows.json")
    assert len(rows)==4129 and sum(r["labels"] for r in rows)==1868
    result=score(rows)
    atomic_json(ROOT/"scores.json",dict(**result,family=FAMILY,parent_verification=parent_audit,
                                        rows=sha(ROOT/"rows.json"),freeze=sha(ROOT/"model-freeze.json")))
    print("Finished",result["primary"]["copy_source"],result["diagnosis"],flush=True)


if __name__=="__main__":
    main(base.prep.prev.prev.parser().parse_args())
