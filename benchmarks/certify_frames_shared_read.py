"""Bound paired source gains when both systems can use the very same witnessed identity."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import floor, ceil

import numpy as np

from experiments.io import sha
from . import benchmark_frames_grounded_request as run
from . import certify_frames_literal_ceiling as exact

base,trial=run.base,run.trial


def credit(true, binding, original, control, target):
    """Additional correct-count advantage at this position, beyond the native paired difference."""
    if not true:
        return (0,0,0)
    c,b,t=int(binding==true),int(control==true),int(target==true)
    # A legal new candidate must originate at the registered binding. The reference
    # consumes the shared nominated source. Other positions retain their native values.
    allowed=binding==original
    repair=int(allowed and t and not c)
    shared=repair-int(not b and t) if t and allowed else 0
    # The historical adapter can apply a false nomination to the control even
    # when the full decoder vetoes it. Give a label oracle that freedom as well.
    asymmetric=repair+b-t
    return repair,max(0,shared),max(0,asymmetric)


def centroid_bound(o,labels,noise_mass):
    f,u=o["counts"]["candidate"];n=o["n"]
    return (3*min(labels,f[1]+1)+min(Fraction(n*labels),u[1]+n*noise_mass)/n)/4


def interval(units, values, family):
    vals=np.asarray([[[0.,float(d)],[0.,0.]] for d in values])
    table=base.run.prev.audit.stats.comparisons(units,vals,
        dict(metrics=["state","copy_source"],controls=["zero"]),family)
    return table["copy_source"]["comparisons"]["zero"]


def certify(units, values, family):
    diff=defaultdict(Fraction);den=Counter()
    for r,x in zip(units,values,strict=True):
        d=r["key"][0][0];diff[d]+=x;den[d]+=r["endpoints"]
    lo,hi=Fraction(),Fraction(1);q=Fraction(1,40*family)
    for scale in (4,8,16,32,64):
        lo=max(lo,exact.tail_bound(list(diff.values()),list(den.values()),scale,True))
        if lo>q:break
        hi=min(hi,exact.tail_bound(list(diff.values()),list(den.values()),scale,False))
        if hi<q:break
    return dict(lower=floor(lo*10**12)/10**12,upper=ceil(hi*10**12)/10**12,
                excludes_positive_lower=lo>q, permits_oracle_positive_lower=hi<q)


def main(args):
    read=trial.read
    parents,shared,records,old,heads,_,menus,_,truth=run.prepare(args)
    rows=read(run.ROOT/"rows.json");schedules=read(run.ROOT/"schedule.json")
    assert sha(run.ROOT/"rows.json")==read(run.ROOT/"scores.json")["rows"]
    modes=["candidate_only","shared_correct","asymmetric","noise_limited_menu"]
    family=run.FAMILY+256
    result=defaultdict(list);details=[];units=[];footprint=Counter()
    for rec,p,m,ys,r,prev,s in zip(records,parents,menus,truth,rows,old,schedules,strict=True):
        key=tuple(r["key"]);assert key==rec[0].original[0][0].key and list(key)==s["key"]==prev["key"]
        units.append(dict(key=[(key[0],)],endpoints=r["labels"]))
        # Score each frozen policy at its one registered address singularly. The oracle
        # comparison over addresses is intentionally separate from either real policy.
        qs={tuple(a["q"]) for a in s["eval"]}; q_primary=tuple(r["options"][r["chosen"]]["q"])
        q_forced=tuple(s["eval"][-1]["q"]);h=(p["rotation"]+1)%3
        bounds={}
        for q in qs:
            tests=m.get(q,[])
            if not tests:
                o=next(o for o in r["options"] if tuple(o["q"])==q)
                assert o["nomination"] is None
                b=run.prev.past.paired.point(o,"candidate")[1]-run.prev.past.paired.point(o,"trippy_mpnet")[1]
                bounds[q]=[b,b,b]
                continue
            native=trial.execute(rec,p,base.p.option(q),{},h,shared,heads)
            b=run.prev.past.paired.point(native,"candidate")[1]-run.prev.past.paired.point(native,"trippy_mpnet")[1]
            table=base.p.routing.search.FrameMenu(rec,shared[1],shared[0])
            _,leg,_,_=base.prep.prev.channel.base.owner.evaluate_at(table,q,shared[2][h],shared[-1][h])
            decode=base.p.job.verifier.direct_decoder(rec,q,shared[1])
            real,(_,refs)=base.p.old.single_cell(rec,q);assert refs==ys
            alpha=shared[1][5].get(q[1],{()});n=len(alpha);assert n==native["n"]
            add=[Fraction(),Fraction(),Fraction()]
            for v in sorted(alpha|{real}):
                live=[t for t in tests if t.witness.column(v)==(1 if t.target==q[0] else 2)
                      and not (t.i in leg and leg[t.i].delta[leg[t.i].field.column(v)]>.25)]
                if not live:continue
                plans=decode(v,leg);candidate=plans["candidate"][1];control=plans["trippy_mpnet"][1]
                mass=(3*int(v==real)+Fraction(v in alpha,n))/4
                values=[credit(ys[t.i],candidate[t.i],t.incumbent,control[t.i],t.target) for t in live]
                for j,vs in enumerate(zip(*values,strict=True)):
                    add[j]+=mass*max(vs)
            bounds[q]=[b+x for x in add]
            observed=next(o for o in r["options"] if tuple(o["q"])==q)
            delta=run.prev.past.paired.point(observed,"candidate")[1]-run.prev.past.paired.point(observed,"trippy_mpnet")[1]
            assert delta<=bounds[q][2]
        for j,mode in enumerate(modes[:3]):
            for panel,v in (("primary",bounds[q_primary][j]),("forced",bounds[q_forced][j]),
                            ("best_registered",max(z[j] for z in bounds.values()))):
                result[panel,mode].append(v)
        # For a second, more permissive intervention grant a true witness anywhere
        # in the full menu, holding all native outputs fixed. Even its clean branch
        # gets credit without seeing any factual value. Only noise is constrained.
        cur=prev["options"][prev["chosen"]]
        base_val=run.prev.past.paired.point(cur,"candidate")[1]
        cover=False;best=Fraction()
        for q,ts in m.items():
            correct=[t for t in ts if ys[t.i]==t.target]
            if not correct:continue
            cover=True;alpha=shared[1][5].get(q[1],{()})
            matches=sum(any(t.witness.column(v)==(1 if t.target==q[0] else 2) for t in correct) for v in alpha)
            best=max(best,Fraction(matches,len(alpha)))
        val=centroid_bound(cur,r["labels"],best) if cover else base_val
        footprint["covered_frames"]+=cover
        for a in base.run.ARMS[1:]:
            result[a,"noise_limited_menu"].append(val-run.prev.past.paired.point(cur,a)[1])
        if len(qs)>1 or cover:
            details.append(dict(key=list(key),q=[dict(address=q,deltas=list(map(str,bounds[q]))) for q in sorted(qs)],
                                covered=cover,uniform_upper=str(best)))
    panels={}
    for (panel,mode),ds in result.items():
        tab=interval(units,ds,family)
        panels.setdefault(panel,{})[mode]=dict(delta_pp=tab["delta_pp"],ci_pp=tab["ci_pp"],**certify(units,ds,family))
    run.save("shared-ceiling.json",dict(code=sha(__file__),scores=sha(run.ROOT/"scores.json"),family=family,
        panels=panels,footprint=footprint,details=details,
        scope="Frozen train-fold roster. Given a registered address, allow response-specific oracle nomination "
        "from all witnessed source candidates and ignore posterior margins. Candidate-only credits a true "
        "repair to the system alone; shared-correct also gives it to TripPy; asymmetric allows a knowingly "
        "wrong TripPy-only update after a candidate veto, bounding the historical implementation too. "
        "Best-registered may choose the more favorable of the two pre-registered single-read addresses per "
        "frame for this upper bound. These are not deployable scores. Noise-limited grants a true witness "
        "anywhere in the unranked public menu on every clean return, with all native outputs fixed; it "
        "does not bound every alternative address's native decoder or a different source model."))
    print({k:{j:(round(v["delta_pp"],3),v["excludes_positive_lower"]) for j,v in s.items()} for k,s in panels.items()},flush=True)


if __name__=="__main__":
    main(base.prep.prev.prev.parser().parse_args())
