"""An exact conditional-moment witness for the dialogue-bootstrap source ceiling."""
from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
from math import comb,lgamma,log
from pathlib import Path

import numpy as np
from experiments.io import atomic_json,sha
from . import verify_frames_two_address_ceiling as previous


def witness(values, labeled, tail):
    n=len(values)
    zero_denom=Fraction(n-labeled,n)**n
    pos=sorted(set(v for v in values if v>0),reverse=True)
    neg=sorted(set(v for v in values if v<0))
    for cap in pos:
        for cut in neg:
            lower=[v for v in values if v<=cut]
            other=[v for v in values if cut<v<=cap]
            if not other:
                continue
            nl,nr=len(lower),len(other)
            x,y=np.array(lower,dtype=float),np.array(other,dtype=float)
            mx,my=x.mean(),y.mean()
            vx,vy=x.var(),y.var()
            for k in range(1,min(n,nl+45)+1):
                mu=k*mx+(n-k)*my
                if mu>=0:
                    continue
                var=k*vx+(n-k)*vy
                logprob=lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)+k*log(nl/n)+(n-k)*log(nr/n)
                if logprob+log(mu*mu/(mu*mu+var))<log(float(tail))-1e-7:
                    continue
                def moments(a):
                    m=sum(a)/len(a)
                    return m,sum((t-m)**2 for t in a)/len(a)
                m0,v0=moments(lower);m1,v1=moments(other)
                mean=k*m0+(n-k)*m1
                variance=k*v0+(n-k)*v1
                assert mean<0
                event=Fraction(comb(n,k)*nl**k*nr**(n-k),n**n)
                bound=event*(mean**2/(mean**2+variance))-zero_denom
                if bound>tail:
                    return dict(certified=True,nonpositive_tail_lower=float(bound),positive_cap=str(cap),
                                negative_cut=str(cut),strong_negative_dialogues=nl,remaining_dialogues=nr,
                                strong_negative_draws=k,event_probability=float(event),conditional_mean=float(mean),
                                conditional_variance=float(variance))
    return dict(certified=False)


def main():
    p=ArgumentParser(description=__doc__)
    for arg in ('archive','cache','weights','inputs'):
        p.add_argument('--'+arg,required=True,type=Path)
    args=p.parse_args()
    root=previous.root
    ceiling=previous.read(root/'ceiling.json')
    outcomes=previous.read(root/'outcomes.json')
    assert ceiling['inputs']==sha(root/'outcomes.json')
    heads,_,_,_,_=previous.policy.audit.training.inputs(args)
    vocab=heads[0][-1]
    units=[defaultdict(Fraction) for _ in range(3)]
    for r in outcomes:
        d=r['key'][0]
        nums=[]
        for name,q in [('anchors','anchor'),('challengers','challenger')]:
            n=4*len(set(vocab.get(r['decision'][q][1],((),))))
            vv=[n*p[1] for p in r[name]]
            assert all(abs(x-round(x))<1e-8 for x in vv)
            nums.append([Fraction(round(x),n) for x in vv])
        for j,g in enumerate(units):
            g[d]+=max(v[0]-v[j+1] for v in nums)
    records={}
    for arm,u in zip(previous.policy.audit.ARMS[1:],units,strict=True):
        v=list(u.values())
        assert len(v)==ceiling['dialogues']
        truth=ceiling['oracle'][arm]['copy_source']['delta_pp']
        assert abs(float(100*sum(v)/sum(r['endpoints'] for r in outcomes))-truth)<1e-10
        records[arm]=witness(v,ceiling['with_source_labels'],Fraction(1,40*ceiling['family']))
    atomic_json(root/'source-tail-proof.json',dict(runner=sha(__file__),source=sha(root/'ceiling.json'),
        threshold=ceiling['confidence_tail'],proof='Condition on exactly k strongly negative dialogue draws and no large positive draws. The two subgroups are drawn independently with replacement within group. Cantelli with the exact conditional mean and variance bounds the nonpositive probability. Subtract the full probability of a zero score denominator. All certificate comparisons use rational arithmetic.',witnesses=records))
    print(records,flush=True)


if __name__=='__main__':
    main()
