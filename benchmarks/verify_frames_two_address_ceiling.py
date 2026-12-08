"""Certify what any choice between the two scored pre-read addresses could achieve."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil,comb,lgamma,log
import json
from pathlib import Path

import numpy as np
from experiments.io import atomic_json,sha
from . import fit_frames_certified_zero_route as policy

root=policy.ROOT
read=lambda path:json.loads(path.read_text())


def tail_witness(values,labeled,tail):
    n=len(values)
    zeros=sum(v==0 for v in values)
    pos=sorted(v for v in values if v>0)
    neg=sorted(-v for v in values if v<0)
    denominator=n**n
    unlabeled=(n-labeled)**n
    def lower(num):
        return max(Fraction(0),Fraction(num-unlabeled,denominator))
    uniform=(n-len(pos))**n
    if lower(uniform)>tail:
        return dict(event='no positive dialogue sampled',p_nonpositive_lower=float(lower(uniform)),
                    n_positive=len(pos),n_negative=len(neg),certified=True)
    if not neg:
        return dict(event='no witness',certified=False)
    # Find one explicit multinomial event. Only the final integer arithmetic
    # certifies it. Search scores may vary without affecting validity.
    for a in sorted(set(pos),reverse=True):
        small=sum(v<=a for v in pos)
        if (1-(len(pos)-small)/n)**n < float(tail):
            continue
        for b in sorted(set(neg),reverse=True):
            strong=sum(v>=b for v in neg)
            other=zeros+len(neg)-strong
            for h in range(min(small+1,32)):
                j=max(ceil(h*a/b),round((n-h)*strong/(other+strong)))
                rem=n-h-j
                if rem<0 or (other==0 and rem):
                    continue
                logmass=lgamma(n+1)-lgamma(h+1)-lgamma(j+1)-lgamma(rem+1)-n*log(n)
                logmass+=h*log(small)+j*log(strong)+(rem*log(other) if rem else 0.)
                if logmass < log(float(tail))-1e-7:
                    continue
                numerator=comb(n,h)*comb(n-h,j)*small**h*strong**j*other**rem
                bound=lower(numerator)
                if bound>tail:
                    assert h*a-j*b<=0
                    return dict(event='no large positive draws and specified counts for three remaining groups',
                                positive_upper=str(a),negative_magnitude_lower=str(b),small_positive_categories=small,
                                strong_negative_categories=strong,other_categories=other,small_draws=h,
                                strong_negative_draws=j,other_draws=rem,n_positive=len(pos),n_negative=len(neg),
                                p_nonpositive_lower=float(bound),certified=True)
    return dict(event='no witness found',certified=False,n_positive=len(pos),n_negative=len(neg))


def main():
    p=ArgumentParser(description=__doc__)
    for key in ('archive','cache','weights','inputs'):
        p.add_argument('--'+key,required=True,type=Path)
    args=p.parse_args()
    lock=read(root/'protocol.json')
    atomic_json(root/'ceiling-protocol.json',dict(runner=sha(__file__),policy=sha(root/'protocol.json'),
        envelope='For each frame and each matched control maximize the paired expected score difference over anchor and predeclared challenger, before noise. Treat ground-truth choice as an upper bound. All addresses and both policies see the same frozen gate and input.',
        witness='Use integer counts of equiprobable cluster draws to lower-bound probability of a nonpositive source difference with a nonzero scoring denominator. A witness above the adjusted lower tail rules out a strictly positive lower percentile for every address rule choosing from these same two options on this roster.',
        family=lock['family'],seed_check='Check all 6 predetermined fits against stored decisions and scores.'))
    hs,_,_,_,_=policy.audit.training.inputs(args)
    vocab=hs[0][-1]
    outcomes=read(root/'outcomes.json'); sc=read(root/'scores.json')
    assert sc['outcomes']==sha(root/'outcomes.json') and sc['training']==sha(root/'training.json')
    previous=read(policy.old.ROOT/'scores.json')
    logged=read(root/'training.json')
    for r in logged:
        possible=r['possible']; potential=[Fraction(r['audit_gain_anchor']),Fraction(r['audit_gain_challenger'])]
        assert all(f or z==0 for f,z in zip(possible,potential,strict=True))
        for s,t in enumerate(r['assigned']):
            assert policy.assignment(r['key'],s,possible)==t and Fraction(r['observed'][s])==potential[int(t)]
            if not all(possible):
                assert (potential[int(t)] if t else -potential[int(t)])==potential[1]-potential[0]
    units=[]; ceilings=[]; raw=[[] for _ in policy.SEEDS]; baskets=[defaultdict(Fraction) for _ in range(3)]
    acts=Counter(); label_ids=set()
    for r in outcomes:
        d=r['key'][0]; labels=r['endpoints']; decision=r['decision']
        if labels:
            label_ids.add(d)
        units.append(dict(key=[(d,)],endpoints=labels))
        pairs=[]
        for name,key in (('anchors','anchor'),('challengers','challenger')):
            n=len(set(vocab.get(decision[key][1],((),))))
            v=np.asarray(r[name]); numer=np.rint(4*n*v)
            np.testing.assert_allclose(4*n*v,numer,atol=1e-9,rtol=0)
            pairs.append([[Fraction(int(i),4*n) for i in row] for row in numer])
        line=[[Fraction(0),Fraction(0)]]
        for j in range(3):
            maximum=[max(p[0][m]-p[j+1][m] for p in pairs) for m in range(2)]
            baskets[j][d]+=maximum[1]
            line.append([-x for x in maximum])
        ceilings.append(line)
        for s,f in enumerate(decision['forecasts']):
            chosen=pairs[int(f>.30)]; prev=pairs[int(decision['old_forecast']>.30)]
            raw[s].append([*chosen,pairs[0][0],prev[0]])
            acts[s]+=int(f>.30)
    control=[*policy.audit.ARMS[1:],'at_anchor','randomized_router']
    def recalc(table,names):
        return policy.audit.stats.comparisons(units,np.asarray(table,dtype=float),
                        dict(metrics=['state','copy_source'],controls=names),lock['family'])
    for s,table in enumerate(raw):
        result=recalc(table,control)
        for met in result:
            for key,v in result[met]['comparisons'].items():
                saved=sc['reports'][s][met]['comparisons'][key]
                assert saved['verdict']==v['verdict']
                np.testing.assert_allclose([saved['delta_pp'],*saved['ci_pp']],[v['delta_pp'],*v['ci_pp']],atol=1e-9)
    q=Fraction(1,40*lock['family'])
    cube=recalc(ceilings,control[:3])
    oracle={a:{m:{k:cube[m]['comparisons'][a][k] for k in ('delta_pp','ci_pp')} for m in cube} for a in control[:3]}
    for j,a in enumerate(control[:3]):
        v=list(baskets[j].values())
        oracle[a]['source_tail']=tail_witness(v,len(label_ids),q)
    atomic_json(root/'ceiling.json',dict(inputs=sc['outcomes'],prior=previous['models'],family=lock['family'],
        confidence_tail=float(q),dialogues=len(baskets[0]),with_source_labels=len(label_ids),swaps=acts,
        training_strata=Counter('both' if all(r['possible']) else 'anchor' if r['possible'][0] else 'challenger' if r['possible'][1] else 'neither' for r in logged),
        oracle=oracle))
    print('Completed numerical verification and source tail bounds',flush=True)


if __name__=='__main__':
    main()
