"""Score the original travel-five diagnostic separately from official full-state exact match."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context

import numpy as np
import joblib

from experiments.io import atomic_json, sha
from . import benchmark_frames_public_reference_prior as ex
from .benchmark_edit_closure_frames_dev import TRAVEL_FIVE

base = ex.base
ARMS = ("candidate","fixed_plan","rules_on_independent","trippy_mpnet")
ROOT = ex.ROOT / "travel-five"
FAMILY = ex.FAMILY + 128
PARTS = ("full","travel_five","other_fields",*sorted(TRAVEL_FIVE))


def panel(item):
    rec,row,stored,exact=item
    shared,heads,weights=worker_assets
    p=base.p
    k=row["rotation"];fold=(k+1)%3
    q=tuple(stored["q"]);ctx=base.context(rec,fold,shared)
    assets=shared[1];h,reader,fitted,native,saved,vocab,_,state,_=assets
    # Public construction and the price of a response are identical to the frozen system.
    refs=[ex.model.reference(ctx,i) for i in range(len(ctx.specs))]
    priors=[heads[fold].predict(ref,ctx.pub.embedding,"semantic") for ref in refs]
    extra=ex.model.select(ctx,q,shared[2][fold][2],weights[fold,"candidate"],priors)
    _,legacy,_,_=base.prep.prev.channel.base.owner.evaluate_at(ctx.menu,q,shared[2][fold],shared[-1][fold])
    real,gold=p.old.single_cell(rec,q)
    alphabet=vocab.get(q[1],{()})
    assert len(alphabet)==stored["n"]
    frame,_,_,local=base.run.study.design.public_record(rec)
    fresh,_=base.run.prev.snapshot.mem.new_frame(frame,q,local,fitted,h)
    (pub,_,_),_,prep,*_=fresh.original
    compiled=base.run.prev.base.ENGINE.compile_one(pub,h[0],h[1],h[3],h[4],h[5],.30,trip=True,prepared=prep,address=q)
    sensors=base.run.prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
    embed=h[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    _,first,_=base.run.prev.old.menu.proposals(frame,q,local,*saved[k][:2],alphabet)
    literals={real,(),pub.current.get(q[1]),pub.mentions.get(q[1]),pub.recent.get(q[1]),
              *(b.get(q[1]) for b in pub.bank.values()),*(o.value for o in prep[1][0].get(q[1],()))}
    gates=[*first,*legacy.values(),*extra.values()]
    groups=defaultdict(set)
    for v in sorted(alphabet|{real}):
        if exact or v in literals or any(b.delta[b.field.column(v)]>.25 for b in gates):
            signature=("literal",v)
        else:
            signature=("other",compiled[1](v),tuple(s.test.hit(v) for s in sensors))
        groups[signature].add(v)
    counts=np.zeros((len(ARMS),len(PARTS)+1,2),dtype=int)
    def plans(v):
        raw,_=base.run.prev.base.exp.amend(pub,q,v,compiled[2](v),prep,fresh.ordering[1],sensors,h)
        for i,b in enumerate(first):
            if b.delta[b.field.column(v)]>.25:
                raw=base.run.prev.base.replace_switch(pub,q,v,prep,raw,b,i,h)
        def apply(probes):
            adjusted=raw
            for i,b in probes.items():
                if b.delta[b.field.column(v)]>.25:
                    adjusted=base.run.prev.base.replace_switch(pub,q,v,prep,adjusted,b,i,h)
            return base.run.prev.identity.binary.decoded(pub,q,v,adjusted,fresh,h,reader,embed,state)
        before=apply(legacy)
        for i,b in extra.items():
            j=b.field.column(v)
            if b.delta[j]<=.25 or (i in legacy and legacy[i].delta[legacy[i].field.column(v)]>.25):
                continue
            after=apply({**legacy,i:b})
            old,new=before["candidate"],after["candidate"]
            if (old[1][i]==shared[0][pub.key,i]["start"] and new[1][i]==b.predicted[j] and
                all(x==y for t,(x,y) in enumerate(zip(old[1],new[1],strict=True)) if t!=i)):
                before["candidate"]=new
            before["rules_on_independent"]=after["rules_on_independent"]
            pointers=list(before["trippy_mpnet"][1]);pointers[i]=int(b.predicted[j])
            before["trippy_mpnet"]=(before["trippy_mpnet"][0],pointers)
            break
        return before
    def filtered(state,metric):
        if metric=="full":
            return state
        if metric=="other_fields":
            return {s:v for s,v in state.items() if s not in TRAVEL_FIVE}
        fields=TRAVEL_FIVE if metric=="travel_five" else (metric,)
        return {s:v for s,v in state.items() if s in fields}

    truth,sources=gold
    targets=[filtered(truth,m) for m in PARTS]
    for responses in groups.values():
        v=min(responses)
        decoded=plans(v)
        for a,arm in enumerate(ARMS):
            slots,source=decoded[arm]
            for t,(metric,target) in enumerate(zip(PARTS,targets,strict=True)):
                plan=(filtered(slots,metric),source)
                factual,uniform=base.run.prev.base.ENGINE.decode.conditional_points(plan,q,responses,alphabet,real,target,sources)
                counts[a,t] += [factual[0],uniform[0]]
                if t==0:
                    counts[a,-1] += [factual[1],uniform[1]]
    out={}
    for a,arm in enumerate(ARMS):
        # The main endpoints must recover the independently frozen, per-frame factual
        # and uniform numerators, even when the representative response is compressed.
        assert counts[a,[0,-1]].T.tolist()==stored["counts"][arm], (pub.key,arm)
        assert np.all(counts[a,0]<=counts[a,1]) and np.all(counts[a,0]<=counts[a,2])
        out[arm]=counts[a].tolist()
    return dict(key=stored["key"],labels=stored["labels"],n=len(alphabet),gold_fields=sorted(truth),
                counts=out,groups=len(groups),q=q)


def init(shared,heads,weights):
    global worker_assets
    worker_assets=shared,heads,weights


def run(args):
    parents,shared=base.prep.load(args)
    rows=ex.read(ex.ROOT/"rows.json")
    assert sha(ex.ROOT/"scores.json")==ex.read(ex.ROOT/"verification.json")["scores"]
    assert sha(ex.ROOT/"rows.json")==ex.read(ex.ROOT/"scores.json")["rows"]
    heads=joblib.load(ex.ROOT/"public-models.joblib");weights=joblib.load(base.ROOT/"weights.joblib")
    exact_keys=set(sorted((tuple(r["key"]) for r in rows), key=lambda key:sha256(repr(key).encode()).digest())[:20])
    protocol=dict(code=sha(__file__),inputs=sha(args.inputs),models=sha(ex.ROOT/"public-models.joblib"),
                  previous=sha(ex.ROOT/"scores.json"),family=FAMILY,metrics=list(PARTS),
                  exhaustive_keys=sorted(exact_keys),design="Same single read, frozen complete state output, "
                  "score both travel-five and its complement by restricting prediction and official target. "
                  "Every frame and arm must also reproduce original two endpoints, factual and uniform separately.")
    protocol["exhaustive_keys"]=[list(k) for k in protocol["exhaustive_keys"]]
    if not (ROOT/"protocol.json").exists():
        atomic_json(ROOT/"protocol.json",protocol)
    assert ex.read(ROOT/"protocol.json")==protocol
    if not (ROOT/"rows.json").exists():
        raw=base.run.records_for_fit(args)
        out=[]
        # Workers receive public frames and the archived one-address records through
        # a fork and process each whole frame to preserve its counterfactual groups.
        with ProcessPoolExecutor(max_workers=4,mp_context=get_context("fork"),initializer=init,
                                 initargs=(shared,heads,weights)) as pool:
            def items():
                for rec,parent,r in zip(raw,parents,rows,strict=True):
                    assert r["key"]==parent["key"]
                    yield (rec,parent,r,False)
                    if tuple(r["key"]) in exact_keys:
                        yield (rec,parent,r,True)
            checked=0
            for item in pool.map(panel,items(),chunksize=12):
                if out and out[-1]["key"]==item["key"]:
                    assert item["counts"]==out[-1]["counts"]
                    checked+=1
                else:
                    out.append(item)
                    if len(out)%500==0:
                        print("Frames scored",len(out),flush=True)
            assert checked==len(exact_keys)==20 and len(out)==4129
        atomic_json(ROOT/"rows.json",out)
    out=ex.read(ROOT/"rows.json")
    from .verify_frames_public_reference_prior import paired
    def metric(r,a,j):
        f,u=r["counts"][a][j]
        sf,su=r["counts"][a][-1]
        from fractions import Fraction
        return [Fraction(3*r["n"]*f+u,4*r["n"]),Fraction(3*r["n"]*sf+su,4*r["n"])]
    summaries={}
    for j,part in enumerate(PARTS):
        scores=paired(out,ARMS,lambda r,a:metric(r,a,j),FAMILY)
        summaries[part]=scores["state"]
        if j==0:
            summaries["copy_source"]=scores["copy_source"]
    # Disjoint types partition errors on the expected terminal state.
    totals={k:v["candidate_pct"] for k,v in summaries.items()}
    both=totals["full"];five=totals["travel_five"];other=totals["other_fields"]
    errors=dict(only_outside_five=five-both,only_within_five=other-both,
                both_inside_and_outside=100-five-other+both)
    atomic_json(ROOT/"scores.json",dict(panels=summaries,error_share_of_all_frames_pct=errors,rows=sha(ROOT/"rows.json"),
                family=FAMILY,checked=20,groups=sum(r["groups"] for r in out),
                field_count_histogram=dict(Counter(len(r["gold_fields"]) for r in out))))
    print(summaries["travel_five"],errors,flush=True)


if __name__=="__main__":
    run(base.prep.prev.prev.parser().parse_args())
