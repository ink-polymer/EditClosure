"""Freeze prospective address/anchor menus with response-dependent reference corrections."""
import joblib
import numpy as np
from collections import Counter
from experiments.io import atomic_json,sha
from . import edit_closure_frames_read_dependents as model

prev=model.parent
p,run=prev.parent,prev.run
ROOT=prev.ROOT/'read-dependent-references'
FAMILY=prev.FAMILY+128


def load(args):
    priors,assets,parents,heads,orig,_,extra=prev.prepare_inputs(args)
    lock=run.prev.read(prev.ROOT/'schedule.json')
    assert all(sha(prev.ROOT/f)==s for f,s in lock['receipts'].items())
    older=run.prev.read(p.old.ROOT/'choices.json')
    assert sha(p.old.ROOT/'channels.joblib')==older['receipts']['channels.joblib']
    return parents,(priors,assets,heads,orig,extra,joblib.load(prev.ROOT/'associations.joblib'),
                    joblib.load(p.old.ROOT/'channels.joblib'))


def proposals(menu,tests,ds,h,shared):
    priors,assets,heads,original,extra,weights,_=shared
    marg=model.model.base.owner.paired_priors(menu,heads[h][0])
    pairs=model.links(menu,heads[h][0])
    o=model.model.base.estimates(tests,original[h]);added=model.model.additional_estimates(ds,extra[h])
    for key,d in ds.items():
        q,i=key;p0=np.asarray(priors[menu.pub.key,i]['p']);pi=marg[i]
        clean,noisy=prev.association.instance(d,pi,o[key],added[key]).project(weights[h])
        edge=pairs.get(i)
        peer_info=priors[menu.pub.key,edge[0]] if edge is not None else None
        yield key,model.propagate(d,pi,p0,clean,noisy,edge,peer_info)


def main(args):
    parents,shared=load(args);priors,assets=shared[:2]
    protocol=dict(code=sha(__file__),update_model=sha(model.__file__),parent=sha(prev.ROOT/'scores.json'),
        inputs=sha(args.inputs),family=FAMILY,
        rule='Before purchase select a single address and one emitting reference. A disjoint public pair is '
        'eligible when the two actions match or share a literal clue. Its source joint is the frozen pair head. '
        'Use the same learned 3-bin report and projected latent/source margins as source-supervised. Transfer '
        'one observation along the conditional distribution of the other source given the emitting source. '
        'For a peer move require posterior MAP, both pre-read margins <=.25, gap over incumbent >.25, and '
        'positive clean likelihood contrast with positive contribution through a public owner/versioned writer. '
        'Allow changing either, both or neither coordinate after purchase. Choose the highest joint probability '
        'among native complete plans for permitted source subsets, tie keep. Protect already licensed coordinates '
        'and require other reference identities to remain intact.',
        plan='Rank all legal address/anchor pairs by summed expected licensed net source hits over a single '
        'return. Choose an alternative distinct from the old public address. Randomize one purchased arm per '
        'router-fitting frame and regress factual/uniform net corrections against the old raw start including '
        'zeros. Three dialogue-disjoint roles; frozen MPNet; .30 address/.02 state/.25 source/25% replacement. '
        '500000 paired dialogue bootstrap draws and original tail guards. Score same-read fixed/independent/'
        'TripPy, extra controls with equal joint selection, same native single-reference model at same address, '
        'frozen earlier complete policy. Only 626 rank_fit dialogues, unchanged inherited training.')
    if not (ROOT/'protocol.json').exists():atomic_json(ROOT/'protocol.json',protocol)
    assert run.prev.read(ROOT/'protocol.json')==protocol
    schedules=[];stats=Counter()
    for rec,row in zip(run.records_for_fit(args),parents,strict=True):
        k=row['rotation'];anchor=tuple(row['q'])
        menu=p.routing.search.FrameMenu(rec,assets,priors)
        ts,ds=prev.prev.features(rec,priors,assets)
        groups={}
        for role,h in [('fit',(k-1)%3),('evaluate',(k+1)%3)]:
            arms={anchor:p.option(anchor)}
            for (q,i),update in proposals(menu,ts,ds,h,shared):
                f=update.forecast
                if f['peak']<=.25:continue
                if role=='evaluate' and update.peer is not None and np.any(update.peer.delta>.25):
                    stats['legal_query_anchor_pairs_with_peer_license']+=1
                a=dict(q=q,i=i,**f)
                if q not in arms or p.estimated_gain(a)>p.estimated_gain(arms[q]):
                    arms[q]=a
            alts=[q for q in arms if q!=anchor]
            best=min(alts,key=lambda q:(-p.estimated_gain(arms[q]),q)) if alts else None
            groups[role]=[arms[anchor]]+([arms[best]] if best else [])
        j=run.engine.random_index(menu.pub.key,'shared-field-dependent-reference-fit',len(groups['fit']))
        schedules.append(dict(key=row['key'],rotation=k,j=j,**groups))
    atomic_json(ROOT/'schedule.json',dict(entries=schedules,protocol=sha(ROOT/'protocol.json'),stats=stats))
    print(dict(stats),flush=True)


if __name__=='__main__':
    main(prev.prev.parser().parse_args())
