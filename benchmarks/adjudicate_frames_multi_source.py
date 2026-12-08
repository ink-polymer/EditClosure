"""Adjudicate sparse Monte Carlo endpoints and enclose the true bootstrap percentiles."""
from collections import Counter,defaultdict
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from math import floor,ceil

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from experiments.io import sha
from . import certify_frames_multi_source_room as prior

run=prior.run;trial=run.trial


def tilt_parameter(values):
    a=np.asarray(values,float)
    if min(a)>=0 and max(a)==0:return 0.
    def objective(t):return logsumexp(-t*a)-np.log(len(a))
    return float(minimize_scalar(objective,bounds=(0,32),method="bounded").x)


def certify_cut(differences,denoms,cut,direction,alpha):
    # The lower-tail event is sum(direction * (100*D - cut*N)) <= 0.
    # Scale into success-count units for numerical conditioning.
    x=[direction*(d-cut*n/100) for d,n in zip(differences,denoms,strict=True)]
    n=len(x)
    t=Fraction(round(1e5*tilt_parameter(x)),100000)
    support=Counter(x);invalid=Fraction(denoms.count(0),n)**n
    with localcontext() as ctx:
        ctx.prec=48;ctx.rounding=ROUND_CEILING
        total=Decimal(0)
        for v,count in support.items():
            e=-t*v
            exponent=Decimal(e.numerator)/Decimal(e.denominator)
            # Decimal exp is correctly rounded to nearest. Advance one ULP before
            # accumulating upward so the rational moment bounds the real moment.
            total+=exponent.exp().next_plus()*count
        m=Fraction(total/Decimal(n))
    return m**n < alpha*(1-invalid)


def outer_endpoint(ds,ns,side,alpha):
    def ok(tick):
        return certify_cut(ds,ns,Fraction(tick,100),side,alpha)
    # Ticks are 0.01 percentage point. Conservative reporting on the outside.
    lo,hi=-10000,10000
    if side==1:
        assert ok(lo)
        while hi-lo>1:
            mid=(hi+lo)//2
            if ok(mid):lo=mid
            else:hi=mid
        return lo/100
    assert ok(hi)
    while hi-lo>1:
        mid=(hi+lo)//2
        if ok(mid):hi=mid
        else:lo=mid
    return hi/100


def main():
    read=trial.read;raw=read(run.ROOT/"multi-source-ceiling.json")
    scope=read(run.ROOT/"multi-source-room.json");rows=read(run.prev.ROOT/"rows.json")
    assert raw["room"]==sha(run.ROOT/"multi-source-room.json") and raw["native"]==sha(run.prev.ROOT/"rows.json")
    by={tuple(r["key"]):r["candidates"] for r in scope["details"]};den=Counter();diff=defaultdict(lambda:defaultdict(Fraction))
    for r in rows:
        key=tuple(r["key"]);d=key[0];den[d]+=r["labels"]
        o=r["options"][r["chosen"]];f,u=o["counts"]["candidate"]
        v=prior.cap(f[1],u[1],o["n"],r["labels"],by.get(key,[]))
        for a in raw["comparisons"]:diff[a][d]+=v-run.prev.past.paired.point(o,a)[1]
    corrected={}
    alpha=Fraction(1,40*raw["family"])
    for a,res in raw["comparisons"].items():
        dd=[diff[a][d] for d in den];nn=list(den.values())
        left=outer_endpoint(dd,nn,1,alpha);right=outer_endpoint(dd,nn,-1,alpha)
        assert certify_cut(dd,nn,Fraction(str(left)),1,alpha) and certify_cut(dd,nn,Fraction(str(right)),-1,alpha)
        assert left<=res["delta_pp"]<=right
        verdict=("inconclusive" if res["excludes_positive_lower"] and res["delta_pp"]>=0 else
                 "win" if res["permits_oracle_positive_lower"] else "undetermined")
        corrected[a]=dict(delta_pp=res["delta_pp"],bootstrap_outer_pp=[left,right],verdict=verdict,
                          raw_simulated_pp=res["ci_pp"],raw_simulated_verdict=res["verdict"],
                          nonpositive_tail_bracket=[res["lower"],res["upper"]])
    run.save("multi-source-adjudicated.json",dict(code=sha(__file__),raw=sha(run.ROOT/"multi-source-ceiling.json"),
        family=raw["family"],quantile=str(alpha),comparisons=corrected,
        scope="The score contrasts are optimistic oracle ceilings. Raw 500,000-draw endpoints are retained. "
        "Classify the sign using certified probability bounds on the exact conditional dialogue bootstrap, "
        "and enclose its percentile interval with outward-rounded Chernoff bounds on the signed numerator "
        "minus the proposed cutoff times the denominator. This is distributional bootstrap arithmetic on "
        "this roster, not a guarantee about independent test populations."))
    print(corrected,flush=True)


if __name__=="__main__":main()
