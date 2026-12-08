"""Reconstruct frozen dialogue contrasts and locate the bottleneck for source corrections."""
from collections import Counter, defaultdict
from fractions import Fraction
import copy

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_frames_public_reference_prior as ex


def paired(rows, arms, get, family):
    vals=[];units=[];sums=defaultdict(lambda:[Fraction(),Fraction()])
    for r in rows:
        scores=[]
        for a in arms:
            vals0=get(r,a);scores.append(vals0)
            for i,p in enumerate(vals0):
                assert 0<=p<=(1 if i==0 else r["labels"])
                sums[a][i]+=p
        vals.append(scores)
        units.append(dict(key=[(r["key"][0],)],endpoints=r["labels"]))
    tables=ex.base.run.prev.audit.stats.comparisons(units,np.asarray(vals,float),
              dict(metrics=["state","copy_source"],controls=list(arms[1:])),family)
    for i,name in enumerate(("state","copy_source")):
        tbl=tables[name]
        assert abs(float(100*sums[arms[0]][i]/tbl["denominator"])-tbl["candidate_pct"])<1e-8
        for k,c in tbl["comparisons"].items():
            diff=100*(sums[arms[0]][i]-sums[k][i])/tbl["denominator"]
            assert abs(float(diff)-c["delta_pp"])<1e-8
    return tables


def point(out, name):
    f,u=out["counts"][name]
    return [Fraction(3*out["n"]*a+b,4*out["n"]) for a,b in zip(f,u,strict=True)]


def diag_record(ctx,head,q,ref,g,real,i,h,shared,weights):
    ids=ref.ids;start=ref.start
    priors={name:head.predict(ref,ctx.pub.embedding,name) for name in ex.MODES}
    row=dict(key=list(ctx.pub.key),i=i,q=list(q),truth=ids[g],start=ids[start],
             described=q[1] in ctx.specs[i].fields,priors={},read={})
    for mode,prior in priors.items():
        row["priors"][mode]=dict(map=ids[prior.argmax()],gold=float(prior[g]),incumbent=float(prior[start]),
                                  gold_rank=int(1+sum(prior>prior[g])))
    if not row["described"]:
        return row
    field,mass=ctx.field(q,shared[2][h][2]);col=field.column(real)
    x,touched=ex.base.model.features(ctx,q,field,i,ids,start)
    world,before,old_post=ex.base.model.table(ctx.priors[i],x,mass,field.noise,weights[h,"candidate"])
    row.update(touched=bool(touched[g] or touched[start]),real_mass=float(mass[col]),noise_mass=float(field.noise[col]))
    for mode,pi in priors.items():
        cond,post=ex.model.observation_law(world,mass,field.noise,pi)
        # Independent evaluation of the mixture row on the observed class.
        den=.75*mass[col]+.25*field.noise[col]
        if den>0:
            np.testing.assert_allclose(post[col],(.75*mass[col]*cond[col]+.25*field.noise[col]*pi)/den)
        gap=float(post[col,g]-post[col,start]); before_gap=float(pi[g]-pi[start])
        orig=ctx.menu.priors[ctx.pub.key,i]["p"]
        guards=max(orig[g]-orig[start],ctx.priors[i][g]-ctx.priors[i][start],before[g]-before[start],before_gap)<=.25
        row["read"][mode]=dict(post_map=ids[post[col].argmax()],margin=gap,preread_guard=bool(guards),
                  any_association=ex.base.prev.prev.literal.can_correct(pi,pi,g,start,mass[col],field.noise[col]),
                  gold_map=bool(post[col].argmax()==g),strict_margin=gap>.25,
                  increases_odds=bool(cond[col,g]*pi[start]>cond[col,start]*pi[g]+1e-14))
    return row


def verify(args):
    root=ex.ROOT
    read=ex.read
    output=read(root/"scores.json");rows=read(root/"rows.json")
    assert output["rows"]==sha(root/"rows.json") and output["freeze"]==sha(root/"model-freeze.json")
    assert output["family"]==ex.FAMILY
    proto=read(root/"protocol.json")
    assert proto["code"]==sha(ex.__file__) and proto["model"]==sha(ex.model.__file__)
    original=root.with_name(root.name+"-unscored")
    # Float conversion occurred after policies and predictions were on disk.
    if original.exists():
        assert sha(original/"rows.json")==output["rows"] and sha(original/"public-models.joblib")==sha(root/"public-models.joblib")
    primary=paired(rows,ex.ARMS,point,ex.FAMILY)
    def public(r,a):
        return [0,sum(z["truth"]!=0 and z["truth"]==z["prediction"][a] for z in r["public"])]
    public_panel=paired(rows,ex.PUBLIC,public,ex.FAMILY)["copy_source"]
    assert primary==output["primary"]
    if public_panel!=output["preread"]:
        # Historical raw scores used the earlier packed-polynomial memory cap.
        # Accept a changed sign only if the independent integer count proves it.
        from .check_frames_preread_tail import nonnegative_count
        old=copy.deepcopy(output["preread"])
        drop=old["comparisons"]["inherited"]
        assert drop["ci_pp"][1]<0 and drop["verdict"]=="loss"
        gains=Counter()
        labeled=set()
        for r in rows:
            if r["labels"]:
                labeled.add(r["key"][0])
            gains[r["key"][0]]+=sum(int(z["prediction"]["semantic"]==z["truth"])-int(z["prediction"]["inherited"]==z["truth"]) for z in r["public"] if z["truth"])
        n=len(gains);empty=(n-len(labeled))**n
        assert (nonnegative_count(Counter(gains.values()))-empty)*40*ex.FAMILY > n**n-empty
        drop["ci_pp"][1]=0.;drop["verdict"]="inconclusive"
        assert old==public_panel
    # Recompute each contrast using the original rows and past policy's own address.
    parents,sums=ex.verify_parent();base=ex.base
    previous=read(base.prev.ROOT/"rows.json")
    old={tuple(r["key"]):r["options"][r["chosen"]] for r in previous}
    scores=read(base.ROOT/"scores.json")
    for pn in scores["panels"]:
        def panel(r,a):
            if a=="previous_policy":
                return point(old[tuple(r["key"])],"candidate")
            index={"original_address":0,"primary":r["chosen"],"forced":len(r["options"])-1}[pn]
            return point(r["options"][index],a)
        assert paired(parents,[*base.ARMS,"previous_policy"],panel,base.FAMILY)==scores["panels"][pn]
    audit_file=base.ROOT/"verification.json"
    if not audit_file.exists():
        atomic_json(audit_file,dict(code=sha(__file__),scores=sha(base.ROOT/"scores.json"),diagnosis=sums,
                    recomputed="All three point and interval tables; randomized route assignments, rewards and ridge fits"))
    parents2,shared=base.prep.load(args)
    base_w=joblib.load(base.prev.prev.ROOT/"models.joblib")
    head=joblib.load(root/"public-models.joblib"); weights=joblib.load(base.ROOT/"weights.joblib")
    details=[];counts=Counter();barriers=Counter()
    for rec,r,stored in zip(base.run.records_for_fit(args),parents2,rows,strict=True):
        assert r["key"]==stored["key"]
        q=tuple(stored["q"]);o=old[tuple(r["key"])];oldq=tuple(o["q"]);k=(r["rotation"]+1)%3
        counts["same_address"]+=q==oldq
        # Reproduce the original single-address opportunity under its own frozen policy.
        # Store whether that historical action was also the new primary choice.
        real,(_,truth)=base.p.old.single_cell(rec,oldq)
        if not any(g and g!=shared[0][tuple(r["key"]),i]["start"] for i,g in enumerate(truth)):
            continue
        for d,fine,clean,_,prior,public,_ in base.prev.cases(rec,oldq,k,shared,base_w):
            t=d.test;g=t.ids.index(truth[t.i]);v=fine.field.column(real)
            if not(g and g!=t.inc and t.mask[g] and max(prior[g]-prior[t.inc],public[g]-public[t.inc])<=.25):
                continue
            if not base.prev.prev.literal.can_correct(prior,prior,g,t.inc,clean[v].sum(),fine.noise[v]):
                continue
            ctx=base.context(rec,k,shared);ref=ex.model.reference(ctx,t.i)
            assert list(ref.ids)==list(t.ids) and ref.start==t.inc
            z=diag_record(ctx,head[k],oldq,ref,g,real,t.i,k,shared,weights)
            z["also_primary"] = q==oldq
            counts["reachable_at_same_address"] += q==oldq
            details.append(z);counts["previously_reachable"]+=1
            for mode,pi in z["priors"].items():
                counts[mode+"_public_top"]+=pi["map"]==z["truth"]
                test=z["read"].get(mode)
                if not test:
                    reason="no_descriptor_for_address"
                elif not z["touched"]:
                    reason="no_source_touched"
                elif not test["preread_guard"]:
                    reason="already_above_preread_threshold"
                elif not test["any_association"]:
                    reason="margin_impossible_at_fixed_marginals"
                elif not test["gold_map"]:
                    reason="learned_likelihood_ranks_other_source"
                elif not test["strict_margin"]:
                    reason="gold_wins_but_below_threshold"
                elif not test["increases_odds"]:
                    reason="no_response_likelihood_increase"
                else:
                    reason="passes_reference_gate"
                barriers[mode+"_"+reason]+=1
    assert len(details)==20
    receipt=dict(scores=sha(root/"scores.json"),code=sha(__file__),
                original_receipts_match=original.exists(),paired_intervals_reproduced=True,
                denominator={"frames":len(rows),"sources":sum(z["labels"] for z in rows)},
                previously_reachable=counts,first_failure=barriers,details=details)
    if (root/"verification.json").exists():
        saved=read(root/"verification.json")
        for key in ("scores","denominator","previously_reachable","first_failure","details"):
            assert saved[key]==receipt[key],key
    else:
        atomic_json(root/"verification.json",receipt)
    print(counts,barriers,flush=True)


if __name__=="__main__":
    verify(ex.base.prep.prev.prev.parser().parse_args())
