"""Exact upper-tail probability for the paired source MAP diagnostic."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json

from experiments.io import atomic_json, sha
from . import benchmark_frames_public_reference_prior as exp


def nonnegative_count(counts):
    n = sum(counts.values())
    best = max(counts)
    dist = {0: 1}
    for draw in range(1,n+1):
        cutoff = -(n-draw)*best
        nxt = {}
        for g, multiplicity in counts.items():
            for v,a in dist.items():
                t = v+g
                if t>=cutoff:
                    nxt[t]=nxt.get(t,0)+a*multiplicity
        dist=nxt
    return sum(dist.values())


def main():
    rows = exp.read(exp.ROOT/"rows.json")
    scores = exp.read(exp.ROOT/"scores.json")
    assert sha(exp.ROOT/"rows.json")==scores["rows"]
    gains,denoms=Counter(),Counter()
    for r in rows:
        key=r["key"][0]
        denoms[key]+=r["labels"]
        gains[key]+=sum(int(z["truth"]==z["prediction"]["semantic"])-int(z["truth"]==z["prediction"]["inherited"])
                        for z in r["public"] if z["truth"])
    n=len(denoms)
    hist=Counter(gains.values())
    num=nonnegative_count(hist)
    zero=sum(v==0 for v in denoms.values())**n
    p=Fraction(num-zero,n**n-zero)
    regime=Fraction(1,40*exp.FAMILY)
    atomic_json(exp.ROOT/"public-map-tail.json",dict(rows=scores["rows"],code=sha(__file__),histogram=hist,
                conditional_probability_nonnegative=float(p),upper_tail_budget=float(regime),
                true_upper_percentile_strictly_negative=p<regime,
                numerator=str(p.numerator),denominator=str(p.denominator)))
    print(n, hist, float(p),float(regime))


if __name__=="__main__":
    main()
