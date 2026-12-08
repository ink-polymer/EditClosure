"""Use dense venue-slot supervision to score the same closed state candidates."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from experiments.io import atomic_json,sha
from . import benchmark_edit_closure_venue_repair as full
from .edit_closure_open_spans import visible_prefix


ARMS = ('whole','slot','balanced')


def local_targets(before,after,reference):
    """Mean correctness change and harm over edited, response-independent slots."""
    pairs = [(old in target,new in target) for old,new,target in zip(before[:3],after[:3],reference[:3],strict=True)
             if old!=new]
    if not pairs:
        raise ValueError('A repair must change at least one venue')
    left,right = (np.array(values,dtype=bool) for values in zip(*pairs,strict=True))
    return np.array((np.mean(right.astype(float)-left),np.mean(left&~right)))


def prepare(rows,contexts,receipts,extractor,heads):
    text,public,chron = full.text,full.public,full.witness
    for frame,source in rows:
        key,turn = frame.key
        receipt = receipts[frame.key]
        paid = receipt['fields'][receipt['controls']['frozen']]
        prefix = visible_prefix(contexts[key],turn)
        links = public.links(prefix,turn,receipt['fields'],paid)
        active = text.propagation.active_links(prefix,turn,receipt['fields'],links)
        names,design = extractor.features(prefix)
        probs = [h.predict_proba(design)[:,1] for h in heads]
        available = text.candidates(prefix,turn,receipt['fields'],paid,names,probs)
        groups = []
        for row in frame.scenarios:
            if row.field!=paid or paid[1]>=turn:
                raise ValueError('Use the archived legal read address')
            root = public.closed(row,tuple(p[0] for p in row.pools))
            frozen = public.values(row,root,source)
            parents = []
            for p,strict in enumerate((True,False)):
                (_,bound,_),_ = public.propose(row,links,strict)
                (baseline,base,_),_ = text.propagation.propagate(row,bound,active)
                score = public.values(row,baseline,source)
                relevant = tuple({name for _,name in pool if isinstance(name,str)}|
                                 ({name for _,name,_ in available[d][1]} if d<3 else set())
                                 for d,pool in enumerate(row.pools))
                trace = chron.Witnesses(prefix,turn,relevant)
                x,y = [],[]
                for world,proof in text.variants(row,base,available):
                    if not proof:
                        continue
                    value = public.values(row,world,source)
                    if (value[1]!=score[1] or world.plan[3:]!=baseline.plan[3:] or world.answer[3:]!=baseline.answer[3:]):
                        raise ValueError('Venue supervision changed a route endpoint')
                    if any(old!=new and (isinstance(old,tuple) or isinstance(new,tuple))
                           for old,new in zip(baseline.answer[:3],world.answer[:3],strict=True)):
                        raise ValueError('An edited venue must be a static value')
                    x.append(full.features(baseline,world,proof,prefix,available,trace,row,p))
                    direct = value[0]-score[0],full.review.harm(baseline,world,row)
                    local = local_targets(baseline.answer,world.answer,row.reference)
                    y.append((*direct,*(row.weight*local)))
                parents.append((score-frozen,np.asarray(x),np.asarray(y)))
            groups.append((row.weight,frozen,parents))
        yield frame,paid,groups


def tree():
    return HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=30,learning_rate=.07,
                                         l2_regularization=2.,early_stopping=False,random_state=29027)


def restore_direction(balanced,ratio):
    p = np.clip(balanced,0.,1.)
    return p/(p+ratio*(1.-p))


@dataclass(frozen=True)
class BalancedTransition:
    flip: object
    direction: object
    ratio: float

    def scores(self,x):
        p = np.clip(self.flip.predict(x),0.,1.)
        fix = restore_direction(self.direction.predict(x),self.ratio)
        return p*(2.*fix-1.),p*(1.-fix)


def fit_balanced(design,local,sample):
    harm = np.clip(local[:,1],0.,1.)
    repair = np.clip(local[:,0]+harm,0.,1.)
    good,bad = sample@repair,sample@harm
    if not (good>0. and bad>0.):
        raise ValueError('Both directions need nonzero training mass')
    weighted_repair = repair*(good+bad)/(2.*good)
    weighted_harm = harm*(good+bad)/(2.*bad)
    weight = weighted_repair+weighted_harm
    active = weight>0.
    transition = tree().fit(design,repair+harm,sample_weight=sample)
    direction = tree().fit(design[active],weighted_repair[active]/weight[active],sample_weight=sample[active]*weight[active])
    return BalancedTransition(transition,direction,float(bad/good))


def fit(training):
    layers = [(weight,x,y) for _,_,classes in training for weight,_,parents in classes for _,x,y in parents if len(x)]
    design = np.concatenate([x for _,x,_ in layers])
    labels = np.concatenate([y/w for w,_,y in layers])
    sample = np.concatenate([np.full(len(x),w/(2*len(x))) for w,x,_ in layers])
    models = tuple(tree().fit(design,y,sample_weight=sample) for y in labels.T)
    balanced = fit_balanced(design,labels[:,2:],sample)
    target = np.concatenate([y for _,_,y in layers])
    statistics = [[int((target[:,i]>1e-12).sum()),int((target[:,i]<-1e-12).sum())] for i in (0,2)]
    return dict(zip(ARMS,(models[:2],models[2:],balanced),strict=True)),len(design),statistics


def evaluate(dev,models):
    records = []
    for frame,paid,groups in dev:
        parents = np.zeros((2,2))
        changes = {arm:np.zeros((2,len(full.RULES))) for arm in ARMS}
        oracle = np.zeros(2)
        clean = {arm:[None,None] for arm in ARMS}
        for _,_,items in groups:
            for p,(baseline,x,y) in enumerate(items):
                parents[p] += baseline
                if not len(x):
                    continue
                oracle[p] += y[:,0].max(initial=0.)
                for name,heads in models.items():
                    gain,harm = heads.scores(x) if name=='balanced' else tuple(model.predict(x) for model in heads)
                    supplied = y[:,0]>.49
                    if np.any(supplied):
                        clean[name][p] = [float(gain[supplied].max()),bool(supplied[gain.argmax()])]
                    for i,rule in enumerate(full.RULES):
                        choice = full.choose(gain,harm,rule)
                        if choice is not None:
                            changes[name][p,i] += y[choice,0]
        row = {'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'read':paid,
               'original':np.sum([base for _,base,_ in groups],axis=0).tolist(),'parent_changes':parents.tolist(),
               'oracle':oracle.tolist(),'clean_candidate_scores':clean}
        row.update({a:v.tolist() for a,v in changes.items()})
        records.append(row)
    return records


def run(paths):
    base = json.loads(paths.baseline.read_bytes())
    if (base['implementation']!=sha(full.__file__) or base['reference']!=sha(paths.reference)
            or base['venue_model']!=sha(paths.venues)):
        raise ValueError('Use the locked whole-state control and frozen reader')
    text = full.text
    parser,*_ = text.expanded.models(paths.artifact)
    extractor = text.VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    heads = joblib.load(paths.venues)['models']
    saved = joblib.load(paths.reference)['rows']
    old = text.old
    train_raw = {d['dialogue_id']:d for d in old.read_split(paths.data,'train')[0]}
    dev_raw = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    if {x.split(':',1)[1] for x in train_raw}&{x.split(':',1)[1] for x in dev_raw}:
        raise ValueError('Training and development dialogue IDs overlap')
    train = {r['key']:r for r in saved['train']}
    fitted = list(prepare(full.fitting.fitting_rows(paths),train_raw,train,extractor,heads))
    if len(fitted)!=len(train) or {frame.key for frame,*_ in fitted}!=train.keys():
        raise ValueError('The original labeled training frames changed')
    models,n,counts = fit(fitted)
    if n!=base['training_candidates'] or counts[0]!=base['training_gain_loss']:
        raise ValueError('The origin and magnitude of the whole-state labels changed')
    print('matched training frames',len(fitted),'candidate responses',n,'whole/slot positive and negative',counts,flush=True)
    dev = prepare(full.join.compile_rows(paths),dev_raw,{r['key']:r for r in saved['val']},extractor,heads)
    records = evaluate(dev,models)
    archived = {tuple(r['key']):r for r in base['records']}
    if len(records)!=len(archived) or {r['key'] for r in records}!=archived.keys():
        raise ValueError('The matched development frame set changed')
    for r in records:
        old = archived[r['key']]
        if (r['parent_changes']!=old['parent_changes'] or r['original']!=old['original'] or list(r['read'])!=old['read']
                or r['whole']!=old['trees'] or r['oracle']!=old['oracle']):
            raise ValueError(f'The matched whole-state control changed in {r["key"]}')
    atomic_json(paths.output,{'rules':full.RULES,'arms':ARMS,'training_frames':len(fitted),'training_candidates':n,
                              'balance_ratio':models['balanced'].ratio,
                              'counts':counts,'records':records,'implementation':sha(__file__),'baseline':sha(paths.baseline),
                              'reference':sha(paths.reference),'venue_model':sha(paths.venues)})
    print('matched slot loss and whole-state loss on',len(records),'development frames',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
