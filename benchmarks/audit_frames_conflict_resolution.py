"""Can a correct actual conflict ever clear the .25 source margin in this observation bin?"""
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import json

import joblib
import numpy as np

from experiments.io import sha, atomic_json
from . import verify_frames_incumbent_conflict as verify

task,run,base,trial=verify.task,verify.run,verify.base,verify.trial


def best_margin(target, incumbent, noise):
    """Tight supremum when clean bin likelihoods may vary independently by source.

    At the maximizing corner the target always generates the bin, the incumbent
    never does, and every other source takes the end of its interval that moves
    the signed gap away from zero when positive and toward zero when negative.
    """
    t=Fraction(target); c=Fraction(incumbent);nu=Fraction(noise)
    assert 0<t and c>=0 and t+c<=1 and 0<=nu<=1
    lo=nu/4; hi=lo+Fraction(3,4); diff=t*hi-c*lo
    den=t*hi+c*lo+(1-t-c)*(lo if diff>=0 else hi)
    return diff/den


def exact_fraction(v):
    return Fraction.from_float(float(v))


def signature(field, value, pub, q):
    col=field.column(value)
    if col!=2:
        return (col,)
    values=[task.model.normalized(q[1],v) for v in value]
    wanted=[task.model.normalized(q[1],v) for v in field.predicate.tokens]
    wanted=[v for v in wanted if isinstance(v,float)]
    if not wanted:
        wanted=[n for _,k,n in field.predicate.tests if k=='number']
    if wanted and all(isinstance(v,float) for v in values):
        if max(values)<min(wanted):return (2,'lower')
        if min(values)>max(wanted):return (2,'higher')
    # Subdivide by public resident owner, holding report and query fixed. A
    # shared value remains a distinct category even if it is the incumbent's.
    known={f for f in pub.frames if any(task.model.normalized(q[1],v) in values
                        for v in pub.bank.get(f,{}).get(q[1],()))}
    return (2,'resident',q[0] in known,len(known - {q[0]})>0)


def main(args):
    taskroot=task.ROOT; read=trial.read
    scores=read(taskroot/'scores.json'); audit=read(taskroot/'audit.json')
    assert scores['rows']==sha(taskroot/'rows.json') and audit['source']==sha(taskroot/'scores.json')
    records=list(base.run.records_for_fit(args));parents,shared=base.prep.load(args)
    rows=read(taskroot/'rows.json');heads,ranks=joblib.load(taskroot/'heads.joblib')
    fit=joblib.load(run.ROOT/'request-heads.joblib');cases=[];counts=Counter()
    for rec,p,row in zip(records,parents,rows,strict=True):
        if not any(o.get('nomination') and o['nomination']['conflict'] and
                   o['nomination']['target']==o['nomination']['truth'] for o in row['options']):
            continue
        pub=rec[0].original[0][0];key=pub.key; h=(p['rotation']+1)%3
        masked=base.run.study.design.public_record(rec)
        pool=task.model.build(masked,shared[0])
        menus=run.prev.rank_menu(pool,shared[0],key,ranks[h])
        x=run.model.utterance_rows(pub,masked[3][0],shared[0])
        vec,w=fit[h];pair=trial.pair_priors(rec,h,shared)
        for j,o in enumerate(row['options']):
            if not o.get('nomination'):continue
            i=o['nomination']['i'];q=tuple(o['q']);t=menus[q][0]
            value,(_,truth)=base.p.old.single_cell(rec,q)
            if t.target!=truth[i] or t.witness.column(value)!=2:continue
            ids=shared[0][key,i]['ids'];g=ids.index(t.target);c=ids.index(t.incumbent)
            prior=run.model.tilt(pair[i],vec.transform(x[i])@w)
            exact=[exact_fraction(z) for z in prior]; z=sum(exact)
            pt,pc=exact[g]/z,exact[c]/z
            alpha=shared[1][5].get(q[1],{()});n=len(alpha);field=t.witness
            law=heads[h].conditional(t,ids);nu=Fraction(sum(field.column(v)==2 for v in alpha),n)
            prob=.75*law[:,2]+.25*float(nu);post=prior*prob/(prior@prob)
            assert abs(post[g]-post[c]-o['nomination']['post'])<1e-10
            actual_sig=signature(field,value,pub,q)
            scheme={'all_conflicts':nu,'public_subclass':Fraction(sum(signature(field,v,pub,q)==actual_sig for v in alpha),n),
                    'exact_report':Fraction(value in alpha,n)}
            bounds={k:float(best_margin(pt,pc,b)) for k,b in scheme.items()}
            checks={k:v>.25 for k,v in bounds.items()}
            assert bounds['all_conflicts']+1e-10>=post[g]-post[c]
            for k in scheme:
                assert scheme['exact_report']<=scheme[k]<=nu
            cases.append(dict(key=list(key),address=list(q),i=i,primary=j==row['chosen'],forced=j==len(row['options'])-1,
                target_probability=float(pt),incumbent_probability=float(pc),posterior_gap=float(post[g]-post[c]),
                learned_likelihood_ratio=float(prob[g]/prob[c]),necessary_ratio=float(5*pc/(3*pt)),
                uniform_mass={k:str(v) for k,v in scheme.items()},best_gap=bounds,margin_feasible=checks))
    expected=audit['opportunities']
    for k in ('primary','forced'):
        panel=[s for s in cases if s[k]]
        assert len(panel)==expected[k]['chosen_correct_and_factual_conflict']
        counts.update({k+'_feasible_'+n:sum(s['margin_feasible'][n] for s in panel)
                       for n in ('all_conflicts','public_subclass','exact_report')})
    out=dict(code=sha(__file__),parent=sha(taskroot/'audit.json'),counts=dict(counts),cases=cases,
        scope='Rank-fit correctly nominated and factually contradicted references only. The bound retains the '
        'frozen public prior and uniform-25 channel and allows even a perfect clean observation law. It '
        'upper-bounds the target-minus-incumbent margin. It does not assert MAP, distinguishability in real '
        'data or successful training at the refined resolution.')
    path=taskroot/'resolution-bound.json'
    if path.exists():assert read(path)==out
    else:atomic_json(path,out)
    print(dict(counts),cases,flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
