"""Measure source-prior information from earlier public-only predictions."""

from collections import Counter
import joblib
import numpy as np

from . import paired_exchange
from benchmarks import benchmark_edit_closure_frames_referring as run
from experiments.io import atomic_binary, atomic_json, sha


def focus_rows(stream):
    previous_id=None
    for item, rows, _ in stream:
        (pub,_,turn),_,prep,*_=item
        d,t=pub.key
        if d!=previous_id:
            recent=[]
            previous_id=d
        if recent and recent[-1][0]>=t:
            raise ValueError('Past focus must precede the query')
        ids=prep[1][2]
        blocks=[]
        for i,(l,xs) in enumerate(zip(pub.links,rows,strict=True)):
            block=[]
            for f,x in zip(ids,xs,strict=True):
                h={}
                for k,(step,refs,votes,emitted,frame_set) in enumerate(reversed(recent[-3:])):
                    present=f in pub.frames
                    bank=pub.bank.get(f,{})
                    n=max(1,len(emitted))
                    features={
                        'past_source':present and f in refs, 'past_source_frequency':sum(a==f and a!=0 for a in refs),
                        'same_position':present and len(refs)>i and refs[i]==f,
                        'resident_binding_share':votes[f]/max(1,sum(votes.values())),
                        'state_agreement':sum(bank.get(s)==v for s,v in emitted.items())/n,
                        'was_available':f in frame_set,'born_on_user_turn':present and pub.created[f]==step,
                        'born_after_turn':present and pub.created[f]>step,
                        'age_weighted_reference':(f in refs and present)/max(1,t-step),
                    }
                    h.update({f'{k}/{name}':v for name,v in features.items()})
                    if k==0:
                        h.update({f'{l.action}/{name}':v for name,v in features.items()})
                block.append({**x,**h})
            blocks.append(block)
        fixed,refs=prep[2][True]
        emitted={s:c.value for s,c in fixed.items() if c.value}
        votes=Counter(c.frame for c in fixed.values() if c.frame and c.value)
        # Store only the public pre-read snapshot, never the current official
        # state, a past purchased response, or a prior turn's gold source.
        recent=(recent+[(t,refs,votes,emitted,set(pub.frames))])[-3:]
        if not rows:
            continue
        yield pub,turn,ids,refs,rows,blocks


def main():
    args=run.plans.source.setup.arguments()
    folder=args.output
    heads,split,stream,_=run.inputs(args)
    train={'current':[],'focus':[]}
    for pub,turn,ids,_,rows,blocks in focus_rows(stream('rank_fit')):
        labels=run.base.prev.native.target(turn,pub)[1]
        for name,design in zip(train,(rows,blocks),strict=True):
            train[name].extend((xs,ids.index(y)) for xs,y in zip(design,labels,strict=True))
    models={k:run.pointing.discourse.fit_ranker(g) for k,g in train.items()}
    f=folder/'focus-prior-heads.joblib'
    with atomic_binary(f) as out:
        joblib.dump(models,out,compress=3)
    family=paired_exchange.FAMILY+16
    atomic_json(folder/'focus-prior-freeze.json',{'runner':sha(__file__),'heads':sha(f),
                'fit_references':len(train['focus']),'history':'last three public pre-read predictions',
                'family':family,'evaluation':'offline source-prior diagnostic'})
    results={}
    for fold in ('gate_fit','select'):
        stats=Counter()
        per_frame={}
        for pub,turn,ids,old,rows,blocks in focus_rows(stream(fold)):
            ys=run.base.prev.native.target(turn,pub)[1]
            n=sum(bool(y) for y in ys)
            preds={k:[ids[int(models[k].probabilities(x).argmax())] for x in design]
                   for k,design in zip(train,(rows,blocks),strict=True)}
            hits={k:sum(bool(y) and y==h for y,h in zip(ys,estimated)) for k,estimated in {**preds,'start':old}.items()}
            stats.update(hits)
            stats['labels']+=n
            per_frame[pub.key]=(n,[hits[k] for k in ('focus','current','start')])
        # Keep frames with zero references in the original dialogue resampling
        # scheme. Their contribution to the source numerator is zero.
        keys=split['roster'][fold]
        counted=[per_frame.get(tuple(k),(0,[0,0,0])) for k in keys]
        clusters=[{'key':[(k[0],)],'endpoints':n} for k,(n,_) in zip(keys,counted)]
        values=np.array([[[0.,v] for v in hits] for _,hits in counted])
        contrasts=run.base.prev.prior.scorer.stats.comparisons(clusters,values,
                        {'metrics':['state','copy_source'],'controls':['current','start']},family)['copy_source']
        results[fold]={'counts':dict(stats),'comparisons':contrasts}
        print(fold,stats,flush=True)
    atomic_json(folder/'focus-prior.json',results)


if __name__=='__main__':
    main()
