"""Retrospective one-address upper bounds for the frozen reply decoder on all its cue fields."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_json,sha
from . import benchmark_frames_plan_value as study
from . import certify_frames_source_ceiling as ceiling

engine,prev=study.engine,study.prev
ROOT=study.ROOT/'all-addresses'
FAMILY=study.FAMILY+128
CONTROLS=engine.ARMS[1:]


def compact(panel):
    return dict(q=panel['q'],n=panel['n'],counts={a:panel['counts'][a] for a in engine.ARMS})


def collect(args,roster):
    assets=(*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),joblib.load(study.PARENT/'heads.joblib'))
    native=prev.read(study.ROOT/'rows.json');original=prev.read(prev.old.ROOT/'rows.json')
    protocol=dict(code=sha(__file__),roster_scores=sha(study.ROOT/'scores.json'),frozen=sha(study.PARENT/'heads.joblib'),
                  scope='All eligible public reply cue/preceding offer addresses plus the registered fallback on each training-fold frame. Retrospective, after locking proposals, model, and selector. Compare each candidate with controls executing on its exact address, and with the own-anchor decoder. Maximize each per-frame contrast over addresses, before channel noise, with full (oracle-only) outcome information. No supervision or fitting in this experiment. For actual policies score only their committed address.',
                  family=FAMILY,draws=500000)
    p=ROOT/'protocol.json'
    if not p.exists():atomic_json(p,protocol)
    assert prev.read(p)==protocol
    for fold in range(3):
        part=ROOT/f'fold-{fold}.json'
        if part.exists():continue
        results=[]
        for rec,row,r,key in zip(prev.audit.records(args.inputs),native,original,roster,strict=True):
            assert row['key']==r['key']==key
            if r['rotation']!=fold:continue
            pool=study.model.questions(rec[0],rec[3])
            qs=list(dict.fromkeys([tuple(r['q']),*pool]))
            saved={tuple(a['q']):compact(a) for a in row['options']}
            assert set(saved)<=set(qs)
            options=[]
            for q in qs:
                # Full end-to-end path for every new address, including the
                # matched controls and all replacement branches.
                a=saved.get(q)
                if a is None:a=compact(study.replay(rec,r,q,(fold+1)%3,assets))
                options.append(a)
            results.append(dict(key=key,labels=row['labels'],actions=options))
        atomic_json(part,results); print('Finished counterfactual fold',fold,flush=True)


def score(roster):
    by_key={}
    for k in range(3):
        for r in prev.read(ROOT/f'fold-{k}.json'):
            assert tuple(r['key']) not in by_key
            by_key[tuple(r['key'])]=r
    assert set(by_key)==set(map(tuple,roster))
    rows=[by_key[tuple(key)] for key in roster]; units=[]; en=[];counts=Counter()
    clusters=defaultdict(Counter); traces=prev.read(study.PARENT/'correction-trace.json')['results']
    target={tuple(t['key']):t['i'] for t in traces}
    gate_rows={tuple(r['key']):r for r in prev.read(study.PARENT/'rows.json')}
    details=[];coverage=Counter()
    for r in rows:
        key=tuple(r['key']);d=key[0];acts=r['actions']
        assert len({tuple(a['q']) for a in acts})==len(acts)
        units.append(dict(key=[(d,)],endpoints=r['labels']))
        clusters[d]['labels']+=r['labels']
        counts.update(frames=1,interventions=len(acts),multiple=int(len(acts)>1))
        values=[]
        for a in acts:
            pts={b:engine.point(a['counts'][b],a['n']) for b in engine.ARMS}
            values.append(pts)
        gains=[[v['candidate'][i]-v[b][i] for i in range(2)] for v in values for b in ()]
        bound=[]
        for b in (*CONTROLS,'own_anchor'):
            good=[]
            for v in values:
                ref=values[0]['candidate'] if b=='own_anchor' else v[b]
                good.append([x-y for x,y in zip(v['candidate'],ref,strict=True)])
            best=[max(a[i] for a in good) for i in range(2)]
            bound.append([-float(x) for x in best]);clusters[d][b]+=best[1]
            if len(acts)>1:
                coverage[b+'_some_positive']+=int(best[1]>0)
                coverage[b+'_some_better_than_anchor']+=int(best[1]>good[0][1])
        en.append([[0.,0.],*bound])
        if key in target:
            alt=gate_rows[key]['forced']['q'];a=next(a for a in acts if a['q']==alt)
            after={b:engine.point(a['counts'][b],a['n'])[1] for b in engine.ARMS}
            before={b:engine.point(acts[0]['counts'][b],acts[0]['n'])[1] for b in engine.ARMS}
            details.append(dict(key=key,i=target[key],read=alt,anchor=acts[0]['q'],labels=r['labels'],
                                terminal={b:float(v) for b,v in after.items()},
                                address_gains={b:float(v-before[b]) for b,v in after.items()},
                                against_controls={b:float(after['candidate']-after[b]) for b in CONTROLS}))
    names=[*CONTROLS,'own_anchor']
    reports=prev.audit.stats.comparisons(units,np.asarray(en,dtype=float),dict(metrics=['state','copy_source'],controls=names),FAMILY)
    bounds={}
    for b in names:
        vals=[c[b] for c in clusters.values()]
        limit=ceiling.witness(vals,sum(bool(c['labels']) for c in clusters.values()),Fraction(1,40*FAMILY))
        bounds[b]=dict(delta_pp=reports['copy_source']['comparisons'][b]['delta_pp'],
                       ci_pp=reports['copy_source']['comparisons'][b]['ci_pp'],tail=limit)
    atomic_json(ROOT/'scores.json',dict(protocol=sha(ROOT/'protocol.json'),
        parts=[sha(ROOT/f'fold-{k}.json') for k in range(3)],counts=counts,coverage=coverage,upper_bounds=bounds,
        four_case_credit=details,source_and_state_upper=reports))


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args();roster=engine.run.ranking.check_inputs(args)
    collect(args,roster);score(roster)


if __name__=='__main__':
    main()
