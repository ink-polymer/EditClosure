"""Fit one public name-support label per frame and venue, then compose closed repairs."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.io import atomic_json,sha
from . import benchmark_edit_closure_venue_repair as repair
from . import benchmark_edit_closure_venue_slot_loss as slot_loss
from .edit_closure_entities import canonical
from .edit_closure_open_spans import visible_prefix


ARMS = ('frozen_score','public_history')
RULES = (*repair.text.RULES,(0.,0.),(0.,.05))
BASE_WIDTH = 7


def design(names,available,prefix,turn,fields,paid):
    """Sort and deduplicate the same static name across all parent and response choices."""
    witness = repair.witness
    # Competing names come from visible text only. A clean but unobserved response
    # in another simulated class cannot influence a scored binding.
    visible_names = [set(probs) for probs,_ in available]
    trace = witness.Witnesses(prefix,turn,(*visible_names,(),()))
    history = {stamp:canonical(text) for stamp,_,text in prefix if stamp<turn}
    domains = [[t for d,t in fields if d==i and t in history] for i in range(3)]
    latest = [max(values,default=-1) for values in domains]
    keys,features = [],[]
    for d,values in enumerate(names):
        probs,_ = available[d]
        for name in sorted(values):
            prob = probs.get(name,0.)
            competitor = max((p for other,p in probs.items() if other!=name),default=0.)
            own = [t for t in domains[d] if witness.contains(history[t],name)]
            age = 1./(1.+turn-max(own)) if own else 0.
            rows = [*(i==d for i in range(3)),prob,prob-competitor,bool(name),np.log1p(len(name.split()))]
            local = [*trace.binding(None,name,d,paid),age,len(own),latest[d] in own,
                     sum(witness.contains(history.get(t,''),name) for t in latest),latest[d]==paid[1] and paid[0]==d]
            keys.append((d,name))
            features.append(rows+local)
    return keys,np.asarray(features,dtype=float)


def prepare(rows,contexts,receipts,extractor,rankers):
    text,public = repair.text,repair.public
    for frame,sources in rows:
        key,turn = frame.key
        saved = receipts[frame.key]
        paid = saved['fields'][saved['controls']['frozen']]
        prefix = visible_prefix(contexts[key],turn)
        pairs = public.links(prefix,turn,saved['fields'],paid)
        active = text.propagation.active_links(prefix,turn,saved['fields'],pairs)
        names,x = extractor.features(prefix)
        available = text.candidates(prefix,turn,saved['fields'],paid,names,[m.predict_proba(x)[:,1] for m in rankers])
        values = [{name for _,name,_ in choices} for _,choices in available]
        cases = []
        for row in frame.scenarios:
            if row.field!=paid or paid[1]>=turn:
                raise ValueError('Use the frozen legal address')
            original = public.closed(row,tuple(pool[0] for pool in row.pools))
            frozen = public.values(row,original,sources)
            arms = []
            for strict in (True,False):
                (_,parent,_),_ = public.propose(row,pairs,strict)
                (baseline,base,_),_ = text.propagation.propagate(row,parent,active)
                base_score = public.values(row,baseline,sources)
                paths = []
                for world,_ in text.variants(row,base,available):
                    score = public.values(row,world,sources)
                    if (score[1]!=base_score[1] or world.plan[3:]!=baseline.plan[3:] or world.answer[3:]!=baseline.answer[3:]):
                        raise ValueError('A public venue update changed an endpoint')
                    edits = []
                    for d,(before,after) in enumerate(zip(baseline.answer[:3],world.answer[:3],strict=True)):
                        if isinstance(after,str):
                            values[d].add(after)
                        if before!=after:
                            if not isinstance(before,str) or not isinstance(after,str):
                                raise ValueError('An edited name must be static')
                            edits.append((d,before,after))
                    paths.append((edits,float(score[0]-base_score[0])))
                arms.append((base_score-frozen,paths))
            cases.append((frozen,arms))
        keys,x = design(values,available,prefix,turn,saved['fields'],paid)
        reference = frame.scenarios[0].reference
        if any(row.reference!=reference for row in frame.scenarios):
            raise ValueError('A response changed a venue label')
        y = np.array([name in reference[d] for d,name in keys],dtype=bool)
        yield frame,paid,cases,keys,x,y


def fit(frames):
    x = np.concatenate([data for *_,data,_ in frames])
    y = np.concatenate([labels for *_,labels in frames])
    sample = np.concatenate([np.full(len(labels),1./len(labels)) for *_,labels in frames])
    models = {}
    for arm,cols in zip(ARMS,(BASE_WIDTH,x.shape[1]),strict=True):
        models[arm] = HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=25,learning_rate=.07,
                                                      l2_regularization=2.,early_stopping=False,random_state=3817)
        models[arm].fit(x[:,:cols],y,sample_weight=sample)
    return models,len(y),int(y.sum())


def select(patches,prob,setting):
    cutoff,margin = setting
    accepted = []
    for index,edits in enumerate(patches):
        gain = [prob[d,after]-prob[d,before] for d,before,after in edits]
        if all(prob[d,after]>=cutoff for d,_,after in edits) and all(g>=margin for g in gain):
            accepted.append((sum(gain),-index))
    return -max(accepted)[1]


def evaluate(frames,models):
    results = []
    for frame,paid,cases,keys,design,_ in frames:
        forecasts = {name:dict(zip(keys,map(float,model.predict_proba(design[:,:model.n_features_in_])[:,1]),strict=True))
                     for name,model in models.items()}
        changes = {name:np.zeros((2,len(RULES))) for name in ARMS}
        parents = np.zeros((2,2))
        oracle = np.zeros(2)
        can_admit = {name:np.zeros(2,dtype=bool) for name in ARMS}
        preferred = {name:np.zeros(2,dtype=bool) for name in ARMS}
        for _,arms in cases:
            for parent,(base,options) in enumerate(arms):
                parents[parent] += base
                patches,targets = zip(*options,strict=True)
                oracle[parent] += max(targets)
                fixes = [edits for edits,gain in options if gain>.49]
                for name,p in forecasts.items():
                    for i,policy in enumerate(RULES):
                        changes[name][parent,i] += targets[select(patches,p,policy)]
                    can_admit[name][parent] |= any(all(p[d,new]>=RULES[0][0] and p[d,new]-p[d,old]>=RULES[0][1]
                                                      for d,old,new in cand) for cand in fixes)
                    preferred[name][parent] |= any(all(p[d,new]>p[d,old] for d,old,new in cand) for cand in fixes)
        row = {'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'read':paid,
               'original':np.sum([score for score,_ in cases],axis=0).tolist(),'parent_changes':parents.tolist(),
               'oracle':oracle.tolist(),'admitted_clean_fix':{name:x.tolist() for name,x in can_admit.items()},
               'preferred_clean_fix':{name:x.tolist() for name,x in preferred.items()}}
        row.update({name:v.tolist() for name,v in changes.items()})
        results.append(row)
    return results


def run(paths):
    previous = json.loads(paths.baseline.read_bytes())
    if (previous['implementation']!=sha(slot_loss.__file__) or previous['reference']!=sha(paths.reference)
            or previous['venue_model']!=sha(paths.venues)):
        raise ValueError('Use the frozen venue scorer and read receipt')
    text = repair.text
    parser,*_ = text.expanded.models(paths.artifact)
    extractor = text.VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    signed = joblib.load(paths.reference)['rows']
    old = text.old
    train = {d['dialogue_id']:d for d in old.read_split(paths.data,'train')[0]}
    dev = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    if {d.split(':',1)[1] for d in train}&{d.split(':',1)[1] for d in dev}:
        raise ValueError('Development and training dialogue sources overlap')
    receipts = {r['key']:r for r in signed['train']}
    fitted = list(prepare(repair.fitting.fitting_rows(paths),train,receipts,extractor,rankers))
    if len(fitted)!=previous['training_frames'] or {frame.key for frame,*_ in fitted}!=receipts.keys():
        raise ValueError('The original supervision changed')
    models,n,positives = fit(fitted)
    print('matched training frames',len(fitted),'unique frame-domain-name labels',n,'positive',positives,flush=True)
    validation = prepare(repair.join.compile_rows(paths),dev,{r['key']:r for r in signed['val']},extractor,rankers)
    records = evaluate(validation,models)
    archive = {tuple(r['key']):r for r in previous['records']}
    if len(records)!=len(archive) or {r['key'] for r in records}!=archive.keys():
        raise ValueError('The matched development roster changed')
    for r in records:
        b = archive[r['key']]
        if (r['original']!=b['original'] or r['oracle']!=b['oracle'] or r['parent_changes']!=b['parent_changes']
                or list(r['read'])!=b['read'] or r['endpoints']!=b['endpoints']):
            raise ValueError(f'The candidate universe or frozen controls changed in {r["key"]}')
    atomic_json(paths.output,{'rules':RULES,'arms':ARMS,'records':records,'training_frames':len(fitted),'training_names':n,
                             'training_positive':positives,'baseline':sha(paths.baseline),'reference':sha(paths.reference),
                             'venue_model':sha(paths.venues),'implementation':sha(__file__)})
    print('completed local name support on',len(records),'development frames',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
