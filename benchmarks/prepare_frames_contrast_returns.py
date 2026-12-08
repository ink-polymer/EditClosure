"""Fit a concrete competing-return channel and nominate two addresses before evaluating them."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json,atomic_binary,sha
from . import edit_closure_frames_contrast_returns as channel

parent=channel.parent
run=parent.run
ROOT=parent.ROOT/'competing-field-values'
FAMILY=parent.FAMILY+128


def parser():
    p=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        p.add_argument('--'+name,type=Path,required=True)
    return p


def load(args):
    priors,assets,parents,heads=parent.routing.inputs(args)
    old=run.prev.read(parent.ROOT/'choices.json')
    assert sha(parent.ROOT/'channels.joblib')==old['receipts']['channels.joblib']
    source=run.prev.read(parent.ROOT/'source-schedule.json')
    assert sha(parent.ROOT/'source-schedule.json')==old['receipts']['source-schedule.json']
    return priors,assets,parents,heads,joblib.load(parent.ROOT/'channels.joblib'),source


def features(rec,priors,assets,qs=None):
    tests=channel.base.public_menus(rec,priors,assets,qs)
    return tests,channel.design_all(rec,tests,assets,priors)


def fit(records,parents,priors,assets,schedule):
    cases=defaultdict(list); branches=defaultdict(list);stats=[Counter() for _ in range(3)]
    for rec,row,log in zip(records,parents,schedule,strict=True):
        assert log['key']==row['key']
        q=tuple(log['q']);k=row['rotation']
        tests,ds=features(rec,priors,assets,[q])
        value,(gold,refs)=parent.old.single_cell(rec,q)
        for t in tests.get(q,[]):
            d=ds[q,t.i]; b=d.field.column(value);j=t.ids.index(refs[t.i]);a=t.predicate.column(gold.get(q[1],()))
            weight=1./len(tests[q])
            cases[k].append((d.public,channel.log_background(d),b,weight))
            stats[k]['tested_references']+=1
            if d.field.other_value and b!=1:
                branches[k].append((channel.conditional_features(d.rows[j],a),b==2,weight))
                stats[k]['other_matched' if b==2 else 'other_missed']+=1
    return {k:channel.fitting(cases[k],branches[k]) for k in range(3)},stats


def nominate(tests,ds,row,menu,paired,original_head,new_head):
    anchor=tuple(row['q']);options={anchor:parent.option(anchor)}
    original=channel.base.estimates(tests,original_head)
    predictions=channel.additional_estimates(ds,new_head)
    eligible=0
    for key,d in ds.items():
        q,i=key;p=paired[i]
        factual,noisy=channel.law(d,p,original[key],predictions[key])
        prior=np.asarray(menu.priors[menu.pub.key,i]['p'])
        _,_,mass=channel.posterior(d,p,prior,factual,noisy)
        if mass['peak']<=.25:continue
        eligible+=1
        a=dict(q=q,i=i,**mass)
        if q not in options or parent.estimated_gain(a)>parent.estimated_gain(options[q]):
            options[q]=a
    other=[q for q in options if q!=anchor]
    if not other:return [options[anchor]],eligible
    best=min(other,key=lambda q:(-parent.estimated_gain(options[q]),q))
    return [options[anchor],options[best]],eligible


def main(args):
    priors,assets,parents,heads,original,schedule=load(args)
    records=list(run.records_for_fit(args))
    protocol=dict(code=sha(__file__),channel=sha(channel.__file__),parent=sha(parent.ROOT/'choices.json'),
        data=sha(args.inputs),source=sha(parent.ROOT/'source-schedule.json'),family=FAMILY,
        reference='626 rank_fit dialogues only. Source, router, evaluation use three separate dialogue rotations. '
        'Same original MPNet, frame supervision, training allocation and one purchased field per arm. '
        'Source, state, routing thresholds .25/.02/.30. 25% uniform replacement. '
        '500000 paired dialogue draws, original tail protections, cumulative correction.',
        channel_model='Keep original terminal predicate. If possible split its negative observation into '
        'an exact match to a second public field value and all remaining values. Pick the second from '
        'its as-of writer, its resident value, the incumbent, then descending prior. Marginal clean field law '
        'uses frozen historical imputer with public witness correction fitted on the same 1-field log. '
        'Learn conditional likelihood of secondary hit when the first predicate misses. Project the positive '
        'joint table to the clean field law and unchanged joint (terminal predicate, source) prior, then add '
        'replacement exactly. No extra historical access for these multiple predicates.',
        route='Choose one reference per address and the best alternative public address by expected licensed '
        'source gain. In route-fit role randomize anchor vs alternate, fit on complete decoder net corrections '
        'including zero and negative values. Primary requires predicted improvement above .30. Forced backup '
        'is diagnostic. Before scoring freeze controller, policies, addresses and all four arm definitions.',
        analysis='Compare full paired controls at the same address, merge the extra observed category at the same '
        'address or remove projection as ablations. Re-evaluate predicted clean return probabilities on the '
        'same previously identified 45 developer error cases regardless of whether the new policy nominates them.')
    if not (ROOT/'protocol.json').exists():atomic_json(ROOT/'protocol.json',protocol)
    assert run.prev.read(ROOT/'protocol.json')==protocol
    if not (ROOT/'returns.joblib').exists():
        fitted,stats=fit(records,parents,priors,assets,schedule)
        with atomic_binary(ROOT/'returns.joblib',replace=False) as f:joblib.dump(fitted,f,compress=3)
        atomic_json(ROOT/'fit-counts.json',stats)
    new=joblib.load(ROOT/'returns.joblib')
    entries=[]
    for rec,row in zip(records,parents,strict=True):
        k=row['rotation'];menu=parent.routing.search.FrameMenu(rec,assets,priors)
        tests,ds=features(rec,priors,assets)
        arms={};coverage={}
        for name,h in [('fit',(k-1)%3),('evaluate',(k+1)%3)]:
            paired=channel.base.owner.paired_priors(menu,heads[h][0])
            arms[name],coverage[name]=nominate(tests,ds,row,menu,paired,original[h],new[h])
        j=run.engine.random_index(menu.pub.key,'competing-field-values-randomized',len(arms['fit']))
        entries.append(dict(key=row['key'],rotation=k,j=j,coverage=coverage,**arms))
    atomic_json(ROOT/'schedule.json',dict(entries=entries,receipts={f:sha(ROOT/f) for f in
                ['protocol.json','fit-counts.json','returns.joblib']}))
    print(ROOT/'schedule.json',flush=True)


if __name__=='__main__':
    main(parser().parse_args())
