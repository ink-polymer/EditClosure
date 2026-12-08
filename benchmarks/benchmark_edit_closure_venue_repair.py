"""Learn whether a closed public venue replacement fixes the full state."""

import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_json,sha
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_review as review
from . import benchmark_edit_closure_binding_train_witness as fitting
from . import benchmark_edit_closure_binding_witness as witness
from . import benchmark_edit_closure_public_bindings as public
from . import benchmark_edit_closure_venue_text as text
from .edit_closure_open_replan import opening
from .edit_closure_open_spans import visible_prefix


ARMS = ('ridge','trees')
RULES = tuple(product((0.,1.,2.),(0.,.01,.04,.08)))


def features(base,world,proof,prefix,probs,chronology,row,parent):
    changed = 0
    slot_features = []
    for d,(prior,proposal) in enumerate(zip(base.answer[:3],world.answer[:3],strict=True)):
        scores,choices = probs[d]
        p = scores.get(prior,0.)
        answer = world.plan[d],proposal
        revised = prior!=proposal
        changed += revised
        new_score = scores.get(proposal,0.)
        candidate = next((item for item in choices if item[:2]==answer),None) if revised else None
        local_rank = sum(item[2]>new_score for item in choices) if candidate is not None else 0
        certainty = max((x for n,x in scores.items() if n!=proposal),default=0.)
        features = [revised,p,new_score,new_score-p,new_score-certainty,len(choices),local_rank,
                    isinstance(prior,tuple),bool(prior),answer in row.pools[d],
                    1./(1.+prefix[-1][0]-answer[0][1]) if isinstance(answer[0],tuple) else 0.]
        if candidate is not None:
            old = chronology.binding(base.plan[d],prior,d,row.field)
            new = chronology.binding(*answer,d,row.field)
            features += [*new,*np.subtract(new,old)]
        else:
            features += [0.]*34
        slot_features.extend(features)
    return [parent,changed,opening(base) is not None,row.field[0],min((p for p,_ in proof),default=0.),
            *slot_features]


def prepare_rows(rows,contexts,receipts,extractor,heads):
    for frame,source in rows:
        key,turn = frame.key
        receipt = receipts[frame.key]
        paid = receipt['fields'][receipt['controls']['frozen']]
        prefix = visible_prefix(contexts[key],turn)
        links = public.links(prefix,turn,receipt['fields'],paid)
        active = text.propagation.active_links(prefix,turn,receipt['fields'],links)
        names,design = extractor.features(prefix)
        probabilities = [head.predict_proba(design)[:,1] for head in heads]
        available = text.candidates(prefix,turn,receipt['fields'],paid,names,probabilities)
        groups = []
        for row in frame.scenarios:
            if row.field!=paid or paid[1]>=turn:
                raise ValueError('The originally selected legal read must be used')
            original = public.closed(row,tuple(p[0] for p in row.pools))
            frozen = public.values(row,original,source)
            parents = []
            for p,strict in enumerate((True,False)):
                (_,bound,_),_ = public.propose(row,links,strict)
                (baseline,base,_),_ = text.propagation.propagate(row,bound,active)
                score = public.values(row,baseline,source)
                proposals = text.variants(row,base,available)
                # Exclude the current response placeholder from public name evidence.
                relevant = tuple({name for _,name in pool if isinstance(name,str)}|
                                 ({name for _,name,_ in available[d][1]} if d<3 else set())
                                 for d,pool in enumerate(row.pools))
                chronology = witness.Witnesses(prefix,turn,relevant)
                design,targets,legacy = [],[],[]
                for world,proof in proposals:
                    if not proof:
                        continue
                    value = public.values(row,world,source)
                    if (value[1]!=score[1] or world.plan[3:]!=baseline.plan[3:] or world.answer[3:]!=baseline.answer[3:]):
                        raise ValueError('A venue patch changed a route value or source')
                    design.append(features(baseline,world,proof,prefix,available,chronology,row,p))
                    targets.append((value[0]-score[0],review.harm(baseline,world,row)))
                for rule in text.RULES:
                    chosen,_ = text.select(proposals,rule)
                    legacy.append(public.values(row,chosen,source)[0]-score[0])
                parents.append((score-frozen,np.asarray(design),np.asarray(targets),legacy))
            groups.append((row.weight,frozen,parents))
        yield frame,paid,groups


def fit(training):
    layers = [(weight,x,y) for _,_,groups in training for weight,_,parents in groups for _,x,y,_ in parents if len(x)]
    design = np.concatenate([x for _,x,_ in layers])
    labels = np.concatenate([y/w for w,_,y in layers])
    sample = np.concatenate([np.full(len(x),w/(2*len(x))) for w,x,_ in layers])
    ridge = tuple(make_pipeline(StandardScaler(),Ridge(alpha=.20)).fit(design,y,ridge__sample_weight=sample)
                  for y in labels.T)
    tree = tuple(HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=12,min_samples_leaf=30,
                                              learning_rate=.07,l2_regularization=2.,early_stopping=False,
                                              random_state=29027).fit(design,y,sample_weight=sample) for y in labels.T)
    return {'ridge':ridge,'trees':tree},len(design)


def choose(gain,harm,rule):
    risk,threshold = rule
    utility = gain-risk*np.maximum(harm,0.)
    best = int(utility.argmax())
    return best if utility[best]>threshold else None


def evaluate(dev,models):
    result = []
    for frame,paid,groups in dev:
        parents = np.zeros((2,2))
        legacy = np.zeros((2,len(text.RULES)))
        changes = {arm:np.zeros((2,len(RULES))) for arm in ARMS}
        available = np.zeros(2)
        clean_candidates = {arm:[None,None] for arm in ARMS}
        for _,_,entries in groups:
            for p,(baseline,x,y,old) in enumerate(entries):
                parents[p] += baseline
                legacy[p] += old
                if not len(x):
                    continue
                available[p] += y[:,0].max(initial=0.)
                for name,heads in models.items():
                    gain,harm = (h.predict(x) for h in heads)
                    clean = y[:,0]>.49
                    if np.any(clean):
                        clean_candidates[name][p] = [float(gain[clean].max()),float(gain.max()),bool(clean[gain.argmax()])]
                    for i,rule in enumerate(RULES):
                        j = choose(gain,harm,rule)
                        if j is not None:
                            changes[name][p,i] += y[j,0]
        row = {'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'read':paid,
               'original':np.sum([base for _,base,_ in groups],axis=0).tolist(),'parent_changes':parents.tolist(),
               'legacy_increments':legacy.tolist(),'oracle':available.tolist(),'clean_candidate_scores':clean_candidates}
        row.update({name:values.tolist() for name,values in changes.items()})
        result.append(row)
    return result


def run(paths):
    previous = json.loads(paths.baseline.read_bytes())
    if (previous['implementation']!=sha(text.__file__) or previous['reference']!=sha(paths.reference)
            or previous['venue_model']!=sha(paths.venues)):
        raise ValueError('The candidate generator and scorer must match the frozen development archive')
    parser,*_ = text.expanded.models(paths.artifact)
    extractor = text.VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    heads = joblib.load(paths.venues)['models']
    saved = joblib.load(paths.reference)['rows']
    old = text.old
    train_context = {d['dialogue_id']:d for d in old.read_split(paths.data,'train')[0]}
    dev_context = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    if {d.split(':',1)[1] for d in train_context}&{d.split(':',1)[1] for d in dev_context}:
        raise ValueError('Training and development share source dialogues')
    train = list(prepare_rows(fitting.fitting_rows(paths),train_context,{r['key']:r for r in saved['train']},extractor,heads))
    if len(train)!=len(saved['train']) or {frame.key for frame,*_ in train}!={r['key'] for r in saved['train']}:
        raise ValueError('Original supervision changed')
    models,n = fit(train)
    fit_gains = np.concatenate([y[:,0] for _,_,groups in train for _,_,parents in groups
                                for _,x,y,_ in parents if len(x)])
    signs = [int(np.sum(fit_gains>1e-12)),int(np.sum(fit_gains<-1e-12))]
    print('matched training frames',len(train),'labeled candidate responses',n,'gain/loss counts',signs,flush=True)
    dev = prepare_rows(join.compile_rows(paths),dev_context,{r['key']:r for r in saved['val']},extractor,heads)
    records = evaluate(dev,models)
    baseline = {tuple(r['key']):r for r in previous['records']}
    if len(records)!=len(baseline) or {r['key'] for r in records}!=baseline.keys():
        raise ValueError('The development frames must match')
    for row in records:
        base = baseline[row['key']]
        np.testing.assert_array_equal(row['parent_changes'],base['parent_changes'])
        np.testing.assert_allclose(row['legacy_increments'],np.array(base['incremental'])[:,:,0],atol=1e-12,rtol=0.)
        np.testing.assert_allclose(row['oracle'],base['oracle_incremental_exact'],atol=1e-12,rtol=0.)
    atomic_json(paths.output,{'arms':ARMS,'rules':RULES,'records':records,'training_frames':len(train),
                              'training_candidates':n,'training_gain_loss':signs,'baseline':sha(paths.baseline),'reference':sha(paths.reference),
                              'venue_model':sha(paths.venues),'implementation':sha(__file__)})
    print('completed matched learned venue decision on',len(records),'development frames',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    paths = cli.parse_args()
    if paths.output.exists():
        cli.error('Use a fresh output path')
    run(paths)
