"""Learn predictive source associations under fixed terminal and report margins."""
from collections import defaultdict
import joblib
import numpy as np

from experiments.io import atomic_binary,atomic_json,sha
from . import prepare_frames_contrast_returns as prev
from . import edit_closure_frames_association_fit as association

parent,channel,run=prev.parent,prev.channel,prev.run
ROOT=prev.ROOT/'source-supervised'
FAMILY=prev.FAMILY+128


def prepare_inputs(args):
    priors,assets,parents,head,orig,source=prev.load(args)
    assert sha(prev.ROOT/'returns.joblib')==run.prev.read(prev.ROOT/'schedule.json')['receipts']['returns.joblib']
    return priors,assets,parents,head,orig,source,joblib.load(prev.ROOT/'returns.joblib')


def training(records,parents,source,shared):
    priors,assets,heads,original,extra=shared
    examples=defaultdict(list)
    for rec,row,s in zip(records,parents,source,strict=True):
        q=tuple(s['q']);h=row['rotation']
        menu=parent.routing.search.FrameMenu(rec,assets,priors)
        ts,ds=prev.features(rec,priors,assets,[q])
        paired=channel.base.owner.paired_priors(menu,heads[h][0])
        o=channel.base.estimates(ts,original[h]);added=channel.additional_estimates(ds,extra[h])
        v,(_,refs)=parent.old.single_cell(rec,q)
        for key,d in ds.items():
            i=d.test.i;j=d.test.ids.index(refs[i])
            case=association.instance(d,paired[i],o[key],added[key])
            examples[h].append((case,d.field.column(v),j,1./len(ds)))
    fitted={};out={}
    for h in range(3):
        fitted[h],out[h]=association.fit(examples[h])
    return fitted,out


def plans(rec,row,shared,weights):
    priors,assets,heads,original,extra=shared
    menu=parent.routing.search.FrameMenu(rec,assets,priors)
    tests,ds=prev.features(rec,priors,assets)
    groups={}
    anchor=tuple(row['q']);k=row['rotation']
    for role,h in [('fit',(k-1)%3),('evaluate',(k+1)%3)]:
        paired=channel.base.owner.paired_priors(menu,heads[h][0]);arms={anchor:parent.option(anchor)}
        o=channel.base.estimates(tests,original[h]);added=channel.additional_estimates(ds,extra[h])
        for key,d in ds.items():
            q,i=key;p=paired[i];p0=np.asarray(priors[menu.pub.key,i]['p'])
            case=association.instance(d,p,o[key],added[key])
            clean,joint=case.project(weights[h])
            _,_,z=channel.posterior(d,p,p0,clean,joint)
            if z['peak']<=.25:continue
            a=dict(q=q,i=i,**z)
            if q not in arms or parent.estimated_gain(a)>parent.estimated_gain(arms[q]):
                arms[q]=a
        alt=[q for q in arms if q!=anchor]
        best=min(alt,key=lambda q:(-parent.estimated_gain(arms[q]),q)) if alt else None
        groups[role]=[arms[anchor]]+([arms[best]] if best else [])
    j=run.engine.random_index(menu.pub.key,'source-supervised-address-v1',len(groups['fit']))
    return dict(key=row['key'],rotation=k,j=j,**groups)


def main(args):
    priors,assets,parents,heads,original,source,extra=prepare_inputs(args)
    shared=priors,assets,heads,original,extra
    records=list(run.records_for_fit(args))
    protocol=dict(parent=sha(prev.ROOT/'scores.json'),source_log=sha(parent.ROOT/'source-schedule.json'),
        model=sha(association.__file__),prepare=sha(__file__),inputs=sha(args.inputs),family=FAMILY,
        population='Only the original 626 rank-fit dialogues. Cross-fit new coefficients on k+1, route on k+2, '
                   'evaluate on k. Same prior training of inherited components. Reuse exactly the same one '
                   'assigned source-training field, labels, frozen MPNet and responses as previous run.',
        model_description='Hold the calibrated clean report marginal and P(terminal predicate,source) fixed. '
                   'Add a source-specific log odds tilt using public owner/writer/competing-value evidence. '
                   'Fit the probability of the official source after the deployed 25 percent replacement channel '
                   'on all true and possible replacement branches of the assigned field. Shrink to zero with '
                   'regularizer 2 times squared Euclidean norm. Include source-null training labels. '
                   'Three returns, one address. Use the same positive .25 source, .02 state, .30 address thresholds.',
        comparison='Search all legal addresses, choose one reference per address. Train router on net source '
                   'corrections of the new joint decoder observed at one randomized address per frame. Full and '
                   'forced one-read policies, all three controls on shared reads and realized evidence, same-address '
                   'decoder without association retraining, stronger controls with joint-veto and earlier policy '
                   'at its own address. 500000 paired dialogue draws with registered tail protection.')
    if not (ROOT/'protocol.json').exists():atomic_json(ROOT/'protocol.json',protocol)
    assert run.prev.read(ROOT/'protocol.json')==protocol
    if not (ROOT/'associations.joblib').exists():
        weights,optim=training(records,parents,source,shared)
        with atomic_binary(ROOT/'associations.joblib',replace=False) as f:joblib.dump(weights,f,compress=3)
        atomic_json(ROOT/'optimization.json',optim)
    weights=joblib.load(ROOT/'associations.joblib')
    print('Source-supervised fitted model ready.',flush=True)
    schedule=[plans(rec,row,shared,weights) for rec,row in zip(records,parents,strict=True)]
    atomic_json(ROOT/'schedule.json',dict(entries=schedule,receipts={f:sha(ROOT/f) for f in
                ('protocol.json','associations.joblib','optimization.json')}))
    print(ROOT/'schedule.json',flush=True)


if __name__=='__main__':
    main(prev.parser().parse_args())
