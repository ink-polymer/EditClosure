"""Compare source training objectives, preserving receipts and cumulative paired uncertainty."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
from experiments.io import atomic_json,sha
from . import benchmark_frames_reply_posterior as posterior

engine=posterior.engine
prev=engine.prev
FAMILY=posterior.FAMILY+128


def main():
    root=posterior.ROOT
    fit=prev.read(root/'fit-lock.json')
    assert fit['reads']==sha(posterior.BASE/'channel-reads.json')
    roots=[root,posterior.BASE]
    rows=[]
    for p in roots:
        verified=prev.read(p/'verification.json')
        assert sha(p/'scores.json')==verified['scores']
        assert sha(p/'rows.json')==prev.read(p/'scores.json')['rows']
        rows.append(prev.read(p/'rows.json'))
    previous=prev.read(prev.old.ROOT/'rows.json')
    scores=[];units=[];by_dialogue=defaultdict(Counter);at_anchor=0
    controls=[*engine.ARMS[1:],'report_objective','previous_full']
    for r,g,old in zip(*rows,previous,strict=True):
        assert r['key']==g['key']==old['key'] and r['labels']==g['labels']==old['endpoints']
        a,b=r['chosen'],g['chosen'];n=a['n']
        vals=[engine.point(a['counts'][arm],n) for arm in engine.ARMS]
        vals.extend([engine.point(b['counts']['candidate'],b['n']),engine.point(r['old_anchor'],r['old_n'])])
        d=r['key'][0]
        units.append(dict(key=[(d,)],endpoints=r['labels']))
        scores.append(vals)
        for arm,val in zip(controls,vals[1:],strict=True):
            by_dialogue[d][arm]+=vals[0][1]-val[1]
        by_dialogue[d]['denominator']+=r['labels']
        at_anchor+=int(a['q']==b['q']==old['q'])
    stats=prev.audit.stats.comparisons(units,np.asarray(scores,dtype=float),
             dict(metrics=['state','copy_source'],controls=controls),FAMILY)
    n=len(by_dialogue);unlabeled=sum(v['denominator']==0 for v in by_dialogue.values())
    denom=n**n-unlabeled**n
    def lower_nonpositive(positive):
        return Fraction(max(0,(n-positive)**n-unlabeled**n),denom)
    minimum=next(m for m in range(n+1) if lower_nonpositive(m)<=Fraction(1,40*FAMILY))
    support={}
    for arm in controls:
        pos=sum(v[arm]>0 for v in by_dialogue.values());neg=sum(v[arm]<0 for v in by_dialogue.values())
        support[arm]=dict(positive=pos,negative=neg,tie=n-pos-neg,
                          prob_no_positive_given_nonzero_denom=float(lower_nonpositive(pos)))
    losses=fit['likelihood'].values()
    total=sum(j['held_frames'] for j in losses)
    nll={m:sum(j['held_frames']*j[m] for j in losses)/total for m in ('held_new_nll','held_old_nll')}
    assert all(j['held_frames']>0 for j in losses)
    atomic_json(root/'joint-comparison.json',dict(scorer=sha(__file__),results=stats,family=FAMILY,
          dialogue_signs=support,min_positive_clusters_necessary=minimum,identical_anchor_for_both=at_anchor,
          held_nll=nll,held_channel_frames=total,scope='Policies compared on identical inputs and one read per arm. Each trained objective has its own frozen policy. The report-objective and previous-full controls use their own registered choices. Three matched controls receive the candidate address and share updates as originally specified.'))
    print('Checked matched objectives',nll,minimum,flush=True)


if __name__=='__main__':
    main()
