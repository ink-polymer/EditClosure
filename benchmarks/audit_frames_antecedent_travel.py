"""Reproduce the unchanged-address rows and directly score any possibly affected travel-five output."""
from collections import Counter
from fractions import Fraction
import joblib
import numpy as np

from experiments.io import atomic_json,sha
from . import benchmark_frames_unbound_quote as unbound
from . import verify_frames_public_reference_prior as statistical

trial=unbound.trial
base=trial.base
previous=trial.ex
travel=trial.parent


def direct(rec,shared,heads,wizard,candidate,h,q):
    table=base.p.routing.search.FrameMenu(rec,shared[1],shared[0])
    opt,legacy,_,_=base.prep.prev.channel.base.owner.evaluate_at(table,q,shared[2][h],shared[-1][h])
    arm,test=trial.assess(wizard,q,table.pub.key,shared,trial.model.owner.paired_priors(table,shared[2][h][0]),heads[h])
    assert candidate.get("target")==arm.get("target") and abs(candidate["peak"]-arm["peak"])<1e-10
    real,gold=base.p.old.single_cell(rec,q)
    alpha=shared[1][5].get(q[1],{()});decode=base.p.job.verifier.direct_decoder(rec,q,shared[1])
    counts={a:np.zeros((2,3),int) for a in base.run.ARMS}
    for v in sorted(alpha|{real}):
        plans=decode(v,legacy)
        if test is not None:
            t,b=test;j=b.field.column(v);i=t.i
            if b.delta[j]>.25 and not (i in legacy and legacy[i].delta[legacy[i].field.column(v)]>.25):
                alternate=decode(v,{**legacy,i:b})
                left=plans["candidate"];right=alternate["candidate"]
                ok=(left[1][i]==t.incumbent and right[1][i]==t.target and
                    all(x==y for jj,(x,y) in enumerate(zip(left[1],right[1],strict=True)) if jj!=i))
                if ok:plans["candidate"]=right
                plans["rules_on_independent"]=alternate["rules_on_independent"]
                old=plans["trippy_mpnet"];refs=list(old[1]);refs[i]=t.target
                plans["trippy_mpnet"]=old[0],refs
        for a,plan in plans.items():
            (full,src),state,_=base.run.prev.audit.count(plan,q,v,gold)
            five=all(state.get(s)==gold[0].get(s) for s in travel.TRAVEL_FIVE)
            counts[a]+=np.outer((v==real,v in alpha),(full,src,int(five)))
    return {a:c.tolist() for a,c in counts.items()}


def run(args):
    roots=(trial.ROOT,unbound.ROOT)
    read=trial.read
    parents,shared=base.prep.load(args)
    old=read(travel.ROOT/"rows.json")
    assert sha(travel.ROOT/"rows.json")==read(travel.ROOT/"scores.json")["rows"]
    ancestor=joblib.load(previous.ROOT/"public-models.joblib")
    association=joblib.load(base.ROOT/"weights.joblib")
    data={root:(read(root/"rows.json"),read(root/"schedule.json"),joblib.load(root/"channels.joblib")) for root in roots}
    accum={root:[] for root in roots};status={root:Counter() for root in roots}
    corpus=base.run.data.original(args.archive)
    for idx,(rec,r,past) in enumerate(zip(base.run.records_for_fit(args),parents,old,strict=True)):
        k=r["rotation"];h=(k+1)%3;ctx=base.context(rec,h,shared);q=tuple(past["q"])
        refs=[previous.model.reference(ctx,i) for i in range(len(ctx.specs))]
        pi=[ancestor[h].predict(ref,ctx.pub.embedding,"semantic") for ref in refs]
        old_probes=previous.model.select(ctx,q,shared[2][h][2],association[h,"candidate"],pi)
        for root in roots:
            rr,ss,heads=data[root];row,s=rr[idx],ss[idx]
            assert row["key"]==r["key"]==past["key"]==s["key"]
            a=s["eval"][row["chosen"]];o=row["options"][row["chosen"]]
            if tuple(o["q"])==q and not old_probes and a["peak"]<=.25:
                counts={}
                for name in base.run.ARMS:
                    oldcounts=past["counts"][name]
                    counts[name]=list(map(list,zip(oldcounts[0],oldcounts[-1],oldcounts[1],strict=True)))
                status[root]["identical_decoding_functions"]+=1
            else:
                tests=(trial.build(rec,corpus,shared[0]) if root==trial.ROOT else unbound.model.candidates(rec,corpus,shared[0]))
                counts=direct(rec,shared,heads,tests,a,h,tuple(o["q"]))
                status[root]["exhaustive_replay"]+=1
            for name,c in counts.items():
                assert [v[:2] for v in c]==o["counts"][name]
            accum[root].append(dict(key=r["key"],labels=row["labels"],n=o["n"],counts=counts))
    for root in roots:
        family=read(root/"scores.json")["family"]+128
        def points(r,a):
            f,u=r["counts"][a]
            return [(3*f[j]+Fraction(u[j],r["n"]))/4 for j in (2,1)]
        summary=statistical.paired(accum[root],base.run.ARMS,points,family)
        atomic_json(root/"travel-five.json",dict(code=sha(__file__),parent=sha(travel.ROOT/"rows.json"),
                    scores=sha(root/"scores.json"),coverage=status[root],family=family,
                    five=summary["state"],source=summary["copy_source"]))
        print(root.name,status[root],summary["state"]["candidate_pct"],flush=True)


if __name__=="__main__":
    run(base.prep.prev.prev.parser().parse_args())
