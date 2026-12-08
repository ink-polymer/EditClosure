"""Verify the trained source prior, the single paid response, and each travel-five comparison."""
from collections import Counter,defaultdict
from fractions import Fraction

import joblib
import numpy as np

from experiments.io import sha
from . import benchmark_frames_grounded_request as run
from . import audit_frames_antecedent_travel as travel

base,trial=run.base,run.trial


def structural(x):
    names=("unresolved","incumbent","recency","latest","embedding_similarity")
    return {k:v for k,v in x.items() if k.split("/")[-1] in names}


def exhaustive(rec,arm,test,shared,h):
    q=tuple(arm["q"]);assets=shared[1]
    table=base.p.routing.search.FrameMenu(rec,assets,shared[0])
    _,legacy,_,_=base.prep.prev.channel.base.owner.evaluate_at(table,q,shared[2][h],shared[-1][h])
    v,gold=base.p.old.single_cell(rec,q);alpha=assets[5].get(q[1],{()})
    decode=base.p.job.verifier.direct_decoder(rec,q,assets)
    results={a:np.zeros((2,3),int) for a in base.run.ARMS}
    for z in sorted(alpha|{v}):
        plans=decode(z,legacy)
        if test:
            t,b=test;i=t.i;col=b.field.column(z)
            if b.delta[col]>.25 and not (i in legacy and legacy[i].delta[legacy[i].field.column(z)]>.25):
                alt=decode(z,{**legacy,i:b});left,right=plans["candidate"][1],alt["candidate"][1]
                if left[i]==t.incumbent and right[i]==t.target and left[:i]+left[i+1:]==right[:i]+right[i+1:]:
                    plans["candidate"]=alt["candidate"]
                plans["rules_on_independent"]=alt["rules_on_independent"]
                pointer=list(plans["trippy_mpnet"][1]);pointer[i]=t.target
                plans["trippy_mpnet"]=plans["trippy_mpnet"][0],pointer
        for a in results:
            (full,src),state,_=base.run.prev.audit.count(plans[a],q,z,gold)
            five=int(all(state.get(s)==gold[0].get(s) for s in run.TRAVEL))
            results[a]+=np.outer((v==z,z in alpha),(full,src,five))
    return {a:c.tolist() for a,c in results.items()}


def main(args):
    read=trial.read
    score=read(run.ROOT/"scores.json");lock=read(run.ROOT/"choices.json")
    assert score["rows"]==sha(run.ROOT/"rows.json") and score["choices"]==sha(run.ROOT/"choices.json")
    assert all(sha(run.ROOT/n)==v for n,v in lock["receipts"].items())
    assert score["priors"]==sha(run.ROOT/"public-priors.json")
    parents,shared,records,old,head,ranks,menus,design,ys=run.prepare(args)
    rows=read(run.ROOT/"rows.json");sched=read(run.ROOT/"schedule.json")
    stored={(tuple(r["key"]),r["i"]):r for r in read(run.ROOT/"public-priors.json")}
    models=joblib.load(run.ROOT/"request-heads.joblib")
    samples=defaultdict(list)
    for r,x,y in zip(parents,design,ys,strict=True):
        for i,xi in enumerate(x):
            info=shared[0][tuple(r["key"]),i]
            samples[r["rotation"]].append(run.model.TrainingReference(info["ids"],xi,np.asarray(info["p"]),info["ids"].index(y[i])))
    ablated={};resid={}
    for k,examples in samples.items():
        v,w=models[k];deriv=np.array(10*w,copy=True)
        for a in examples:
            xx=v.transform(a.design);probs=run.model.tilt(a.prior,xx@w);probs[a.target]-=1
            deriv+=np.asarray(xx.T@probs).ravel()
        resid[str(k)]=float(np.abs(deriv).max())
        assert resid[str(k)]<.01
        removed=[run.model.TrainingReference(r.ids,[structural(x) for x in r.design],r.prior,r.target) for r in examples]
        ablated[k]=run.model.learner.fit(removed)
    stem={tuple(r["key"]):r for r in read(travel.travel.ROOT/"rows.json")}
    prior_models=joblib.load(travel.previous.ROOT/"public-models.joblib")
    assoc=joblib.load(base.ROOT/"weights.joblib")
    priors=[];five_rows=[];logloss=Counter();flags=Counter();gates=defaultdict(Counter)
    for rec,p,oldr,s,m,x,truth,r in zip(records,parents,old,sched,menus,design,ys,rows,strict=True):
        k=p["rotation"];h=(k+1)%3;key=tuple(p["key"]);pub=rec[0].original[0][0]
        assert pub.key==key==tuple(s["key"])==tuple(r["key"])==tuple(oldr["key"])
        q=tuple(s["eval"][0]["q"])
        before=trial.pair_priors(rec,h,shared) if truth else {}
        vec,w=models[h];v0,w0=ablated[h]
        ranked=run.prev.rank_menu(m,shared[0],key,ranks[h])
        z=[vec.transform(t)@w for t in x]
        actions,arms=run.choices(ranked,q,pub,shared,z,before,head[h])
        for new,oldarm in zip(arms,s["eval"],strict=True):
            assert set(new)==set(oldarm)
            for field,v in new.items():
                if isinstance(v,float):np.testing.assert_allclose(v,oldarm[field],rtol=1e-10,atol=1e-12,err_msg=f"{key} {field}")
                else:assert (list(v) if field=="q" else v)==oldarm[field],(key,field,v,oldarm[field])
        hits=Counter()
        for i,y in enumerate(truth):
            info=shared[0][key,i];oldp=before[i]
            newp=run.model.tilt(oldp,z[i]);each=stored[key,i]
            np.testing.assert_allclose(newp,each["updated"]);np.testing.assert_allclose(oldp,each["old"])
            partial=run.model.tilt(oldp,v0.transform([structural(t) for t in x[i]])@w0)
            if y:
                for name,prob in (("updated",newp),("inherited",oldp),("structure",partial)):
                    hits[name]+=int(info["ids"][int(prob.argmax())]==y)
                    logloss[name]-=float(np.log(prob[info["ids"].index(y)]))
        priors.append(dict(key=p["key"],labels=r["labels"],hits=hits))
        for panel,j in (("primary",r["chosen"]),("forced",len(arms)-1)):
            a=arms[j];o=r["options"][j];addr=tuple(a["q"]);test=actions[addr][1]
            if test and a["peak"]>.25:
                checked=exhaustive(rec,a,test,shared,h)
                for method,v in checked.items():assert [z[:2] for z in v]==o["counts"][method]
            gates[panel].update(o["flags"])
        a=arms[r["chosen"]];q=tuple(a["q"]);o=r["options"][r["chosen"]];st=stem[key]
        old_probes=True
        if q==tuple(st["q"]) and a["peak"]<=.25:
            ctx=base.context(rec,h,shared)
            rr=[travel.previous.model.reference(ctx,i) for i in range(len(ctx.specs))]
            pi=[prior_models[h].predict(ref,ctx.pub.embedding,"semantic") for ref in rr]
            old_probes=travel.previous.model.select(ctx,q,shared[2][h][2],assoc[h,"candidate"],pi)
        if not old_probes:
            out={n:[list(v) for v in zip(st["counts"][n][0],st["counts"][n][-1],st["counts"][n][1],strict=True)]
                 for n in base.run.ARMS}
            flags["identical"]+=1
        else:
            out=exhaustive(rec,a,actions[q][1],shared,h);flags["exhaustive"]+=1
        for n,c in out.items():assert [v[:2] for v in c]==o["counts"][n]
        five_rows.append(dict(key=r["key"],labels=r["labels"],n=o["n"],counts=out))
    family=run.FAMILY+128
    def five(r,n):
        f,u=r["counts"][n]
        return [(3*f[j]+Fraction(u[j],r["n"]))/4 for j in (2,1)]
    five_table=run.prev.past.paired.paired(five_rows,base.run.ARMS,five,family)
    pre=run.prev.past.paired.paired(priors,["updated","inherited","structure"],lambda r,n:[0,r["hits"][n]],family)
    den=sum(r["labels"] for r in rows);assert den==1868
    run.save("audit.json",dict(code=sha(__file__),scores=sha(run.ROOT/"scores.json"),public=pre["copy_source"],
            log_loss={k:v/den for k,v in logloss.items()},gradient=resid,five=five_table["state"],
            projection=flags,gates=dict(gates),family=family,refs=den,frames=len(rows),
            public_hits={a:sum(r["hits"][a] for r in priors) for a in logloss}))
    print(pre["copy_source"],dict(gates),flush=True)


if __name__=="__main__":
    main(base.prep.prev.prev.parser().parse_args())
