"""Search every legal public descriptor before committing the single read."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_json, sha
from . import benchmark_frames_fork_witness as fit

ranking, prev, model = fit.ranking, fit.prev, fit.model
ROOT = fit.ROOT/'all-addresses'
FAMILY = fit.FAMILY+128


def main():
    cli=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','weights','cache'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    roster=ranking.check_inputs(args)
    source=prev.read(fit.ROOT/'scores.json')
    assert source['model']==sha(fit.ROOT/'heads.joblib')
    prot=dict(runner=sha(__file__),model=source['model'],prior=sha(ranking.ROOT/'public-priors.json'),
              scope='All rank_fit only. Query predictions use only public metadata, frozen dialogue-rotation heads, and registered report alphabets. Search every legal address with a verbal descriptor, keeping the old address on ties. Retain the old address unless maximal predicted source utility exceeds both old descriptor and old legacy utility by more than .30. All primary methods use one common address. A separately committed maximum-score alternative (even if below the route threshold) is an exploratory causal diagnostic of the source margin.',
              family=FAMILY,thresholds=prev.read(fit.ROOT/'protocol.json')['thresholds'],draws=500000)
    atomic_json(ROOT/'protocol.json',prot)
    parents=prev.read(prev.old.ROOT/'rows.json')
    anchors=prev.read(fit.ROOT/'rows.json')
    ref={(tuple(r['key']),r['i']):{k:r[k] for k in ('p','start')} for r in prev.read(ranking.ROOT/'public-priors.json')}
    head=joblib.load(fit.ROOT/'heads.joblib')
    h,_,reader,_,trained=prev.audit.training.inputs(args)
    state=joblib.load(prev.base.old.PARENT/'snapshot-head.joblib')
    native=joblib.load(prev.snapshot.mem.PARENT/'field-and-control.joblib')[0]
    laws=joblib.load(prev.old.ROOT/'models.joblib')
    vocab={s:set(v) for s,v in h[0][-1].items()}
    def alpha(q):return vocab.get(q[1],{()})
    rows=[];summary=Counter();maximum=0.; actual_gains=[]
    for rec, parent, last, key in zip(prev.audit.records(args.inputs),parents,anchors,roster,strict=True):
        frame,_,_,local=rec
        pub,past,turn=frame.original[0];old=tuple(parent['q']);k=parent['rotation']
        assert pub.key==tuple(key)==tuple(last['key'])==tuple(parent['key'])
        # The previously scored witness run never changed its primary address.
        assert tuple(last['q'])==old
        pool=model.questions(frame,local)
        expected={q:fit.options(rec,spec,ref,head[k],alpha(q))[1] for q,spec in pool.items()}
        alt=max((q for q in expected if q!=old),key=lambda q:(expected[q],pool[q].priority),default=None)
        gain=expected.get(alt,0.); protected=expected.get(old,0.)
        if alt and gain>protected+.30:
            _,_,legacy=prev.old.menu.proposals(frame,old,local,*laws[k][:2],alpha(old))
            protected=max(protected,legacy)
        q=alt if alt and gain>protected+.30 else old
        maximum=max(maximum,gain)
        stat=Counter(frames=1,descriptors=len(pool),alternative_available=int(alt is not None),
                     positive_alternative=int(gain>0),switched=int(q!=old))
        observed=None
        if alt:
            proposed,again=fit.options(rec,pool[alt],ref,head[k],alpha(alt))
            assert abs(gain-again)<1e-12
            # Each forced probe uses its chosen address only. It cannot change
            # the already committed primary action.
            forced=prev.base.run.base.prev.native.read_log(past,alt)
            truth=prev.base.run.base.prev.native.target(turn,pub)[1]
            starts=frame.original[2][2][True][1]
            diag=fit.impact(proposed,forced,truth,starts)
            stat.update({'forced_'+name:v for name,v in diag.items()})
            observed=pool[alt].column(forced)
        if q==old:
            n=last['alphabet']; counts=last['counts'].copy()
        else:
            sens=prev.base.exp.field.channels(native,{q:frame.menu.get(q,())},h[0][-1]).get(q,())
            baseline=prev.old.result_for(rec,q,{q:sens},h,trained,reader,state,*laws[k][:2],vocab)['counts']['full']
            counts,_=fit.add_branch(rec,q,proposed,baseline,h,trained,reader,state,sens,laws[k],alpha(q))
            n=len(alpha(q))
            for name,a in [('native_independent','rules_on_independent'),('native_trippy','trippy_mpnet')]:
                counts[name]=baseline[a]
        row=dict(key=key,q=q,anchor=old,alternative=alt,alternative_expected=gain,protected=protected,
                 alternate_observed_bit=observed,counts=counts,alphabet=n,endpoints=parent['endpoints'],
                 previous_at_anchor=parent['counts']['candidate'],anchor_n=parent['alphabet'],diagnostics=stat)
        rows.append(row);summary.update(stat)
        if alt:
            actual_gains.append(gain-protected)
    atomic_json(ROOT/'rows.json',rows)
    arms=[*ranking.ARMS,'native_independent','native_trippy','previous_candidate']
    units=[];values=[]
    for r in rows:
        units.append(dict(key=[(r['key'][0],)],endpoints=r['endpoints']))
        block=[]
        for a in arms:
            if a=='previous_candidate':
                v,n=r['previous_at_anchor'],r['anchor_n']
            else:
                v,n=r['counts'][a],r['alphabet']
            clean,u=np.array(v)
            block.append((3*n*clean+u)/(4*n))
        values.append(block)
    results=prev.audit.stats.comparisons(units,np.asarray(values),dict(metrics=['state','copy_source'],controls=arms[1:]),FAMILY)
    atomic_json(ROOT/'scores.json',dict(protocol=sha(ROOT/'protocol.json'),rows=sha(ROOT/'rows.json'),counts=summary,
        max_predicted=maximum,max_gain_over_anchor=max(actual_gains, default=0.),results=results))
    print('Searched public addresses',summary,maximum,flush=True)


if __name__=='__main__':
    main()
