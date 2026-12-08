"""Materialize both registered single-read interventions for end-to-end credit assignment."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_json,sha
from . import benchmark_frames_fork_menu as menu
from . import verify_frames_two_address_ceiling as ceiling

prev, fit, ranking = menu.prev, menu.fit, menu.ranking
ROOT = menu.ROOT/'interventions'
FAMILY = menu.FAMILY+128


def expected(ab,n):
    return tuple(Fraction(3*n*f+u,4*n) for f,u in zip(*ab,strict=True))


def main():
    p=ArgumentParser(description=__doc__)
    for arg in ('inputs','archive','weights','cache'):
        p.add_argument('--'+arg,type=Path,required=True)
    args=p.parse_args();roster=ranking.check_inputs(args)
    locked=prev.read(menu.ROOT/'rows.json')
    assert sha(menu.ROOT/'rows.json')==prev.read(menu.ROOT/'scores.json')['rows']
    assert not any(r['q']!=r['anchor'] for r in locked)
    atomic_json(ROOT/'protocol.json',dict(lock=sha(menu.ROOT/'rows.json'),runner=sha(__file__),
        design='Materialize each prospectively fixed complete policy separately with one read, exhaustively averaging replacement responses. Reconstruct the furthest possible source gains for any two-address selector on these proposals; the envelope uses labels for retrospective diagnosis only. Quantify the end-to-end effect of the seven factual forced proposals. All rows are development only.',
        comparisons=['anchor','fixed_plan','rules_on_independent','trippy_mpnet','same_address_before'],
        family=FAMILY,draws=500000))
    h,_,reader,_,fitted=prev.audit.training.inputs(args)
    state=joblib.load(prev.base.old.PARENT/'snapshot-head.joblib')
    native=joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    legacy=joblib.load(prev.old.ROOT/'models.joblib')
    heads=joblib.load(fit.ROOT/'heads.joblib')
    public={(tuple(r['key']),r['i']):{k:r[k] for k in ('p','start')} for r in prev.read(ranking.ROOT/'public-priors.json')}
    v={s:set(a) for s,a in h[0][-1].items()}
    arms=['candidate','anchor','fixed_plan','rules_on_independent','trippy_mpnet','same_address_before']
    rows=[];values=[];units=[];aggregate=Counter();cluster={}
    for rec,old,key in zip(prev.audit.records(args.inputs),locked,roster,strict=True):
        frame,_,_,local=rec;pub=frame.original[0][0]
        assert list(pub.key)==key==old['key']
        candidate=old['alternative'];diag={}
        q=tuple(candidate or old['anchor']);n=old['alphabet']
        if candidate:
            query=fit.model.questions(frame,local)[q]
            k=prev.base.run.partition(pub.key[0]);alpha=v.get(q[1],{()});n=len(alpha)
            options,utility=fit.options(rec,query,public,heads[k],alpha)
            np.testing.assert_allclose(old['alternative_expected'],utility,atol=1e-12)
            sens=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
            baseline=prev.old.result_for(rec,q,{q:sens},h,fitted,reader,state,*legacy[k][:2],v)['counts']['full']
            counts,diag=fit.add_branch(rec,q,options,baseline,h,fitted,reader,state,sens,legacy[k],alpha)
            before=baseline['candidate']
        else:
            counts=old['counts']
            before=old['previous_at_anchor']
        src={a:expected(counts[a],n) for a in ranking.ARMS}
        src['anchor']=expected(old['counts']['candidate'],old['alphabet'])
        src['same_address_before']=expected(before,n)
        delta=src['candidate'][1]-src['anchor'][1]
        aggregate.update({f'gate_{a}':b for a,b in diag.items()})
        aggregate.update(gain=int(delta>0),loss=int(delta<0),zero=int(delta==0))
        data=cluster.setdefault(pub.key[0],{'labels':0,'max_control':{a:Fraction(0) for a in ranking.ARMS[1:]}})
        data['labels']+=old['endpoints']
        for a in ranking.ARMS[1:]:
            # A matched control follows whichever address the candidate chooses.
            orig=src['anchor'][1]-expected(old['counts'][a],old['alphabet'])[1]
            alt=src['candidate'][1]-src[a][1]
            data['max_control'][a]+=max(orig,alt)
        units.append(dict(key=[(key[0],)],endpoints=old['endpoints']))
        values.append([[float(x) for x in src[a]] for a in arms])
        rows.append(dict(key=key,q=q,anchor=old['anchor'],alphabet=n,endpoints=old['endpoints'],
                         counts={a:counts[a] for a in ranking.ARMS},same_address_before=before,
                         expected_difference=[str(v-w) for v,w in zip(src['candidate'],src['anchor'],strict=True)],
                         factual_delta_at_address=[u-w for u,w in zip(counts['candidate'][0],before[0],strict=True)],diag=diag))
        if len(rows)%1000==0:print('Completed',len(rows),'interventions',flush=True)
    atomic_json(ROOT/'rows.json',rows)
    result=prev.audit.stats.comparisons(units,np.array(values),dict(metrics=['state','copy_source'],controls=arms[1:]),FAMILY)
    upper={}
    for a in ranking.ARMS[1:]:
        summands=[v['max_control'][a] for v in cluster.values()]
        upper[a]=dict(point_pp=100*float(sum(summands))/sum(r['endpoints'] for r in rows),
                      witness=ceiling.tail_witness(summands,sum(v['labels']>0 for v in cluster.values()),Fraction(1,40*FAMILY)))
    atomic_json(ROOT/'scores.json',dict(aggregate=aggregate,rows=sha(ROOT/'rows.json'),protocol=sha(ROOT/'protocol.json'),
        full_comparison=result,source_oracle_upper=upper))
    print('Fully scored two interventions',aggregate,flush=True)


if __name__=='__main__':
    main()
