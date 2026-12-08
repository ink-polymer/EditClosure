"""Exactly join scored five-slot bindings under one historical read."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_open_update as expanded
from . import benchmark_edit_closure_read_value as old
from . import benchmark_edit_closure_route_decoder as route
from .benchmark_edit_closure_copy_rank import RATE, other_queries
from .benchmark_edit_closure_lineage import SUPPORT
from .benchmark_edit_closure_replan import source_signature
from .benchmark_edit_closure_state_correction import class_success
from .edit_closure_entity_belief import World
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import field_text_hints, predict_spans, visible_prefix
from .edit_closure_open_update import OpenUpdate, query_features
from .edit_closure_recombination import EMPTY, can_assemble, slot_donors
from .edit_closure_state_correction import StateCorrection
from .edit_closure_venue_evidence import VenueEvidence, score


RULES = tuple(product(('protect','learned'),(0.,.2),(.10,.25,.55)))
DEPTH = 6


@dataclass(frozen=True)
class Scenario:
    pools: tuple
    features: tuple
    correct: tuple
    source: tuple
    sources_known: tuple
    field: tuple
    response: str
    alternatives: tuple
    clean: str | None
    alphabet: int
    reference: tuple
    weight: float
    old_coverage: bool
    join_coverage: bool


@dataclass(frozen=True)
class Frame:
    key: tuple
    section: str
    scenarios: tuple
    endpoints: int


def signature(atom):
    return atom[0] if isinstance(atom,tuple) else -1


def binding_pools(frame, update, base, alternatives, field, response, venues, spans):
    """Build options using the visible text, original plans and this one read."""
    donors,_ = slot_donors(update.correction,response)
    case = frame.case
    areas = (*venues,*spans[3:])
    original = tuple(zip(base.plan,base.answer,strict=True))
    staged = [defaultdict(float) for _ in original]
    for w in alternatives:
        for k,option in enumerate(zip(w.plan,w.answer,strict=True)):
            staged[k][option] += 1./max(len(alternatives),1)
    pools,features = [],[]
    permitted = set(case.fields)
    for i,(same,bank,seen,text) in enumerate(zip(original,donors,staged,areas,strict=True)):
        lexical = {span.name:span.probability for span in text}
        names = defaultdict(float)
        for (atom,name),p in bank.items():
            names[name] += p
        assembled = dict.fromkeys([same,*bank,*seen])
        for span in text[:3]:
            assembled.setdefault((span.name,span.name))
            if i>=3:
                for atom,name,_ in route.endpoint_bindings(span,base,case,field,response):
                    assembled.setdefault((atom,name))
            elif i==field[0] and span.name==response:
                assembled.setdefault((field,response))
        # An unchanged frozen prediction can carry an older latent reference. A
        # new binding may only use legal fields in the current history window.
        assembled = [option for option in assembled
                     if option==same or not isinstance(option[0],tuple) or option[0] in permitted]
        def priority(option):
            atom,name = option
            return (max(bank.get(option,0.),lexical.get(name,0.),seen.get(option,0.)),
                    names[name],option==same)
        candidates = [same,*sorted((option for option in assembled if option!=same),key=priority,reverse=True)[:DEPTH-1]]
        latest = frame.rank.turn.log_keys[field[0]][0]==field
        rows = []
        for atom,name in candidates:
            rows.append([*(i==x for x in range(5)), i==field[0], i>=3, update.correction.section,
                         bool(name), name==same[1], atom==same[0], atom==field, name==response, latest,
                         *(signature(atom)==x for x in (-1,0,1,2)),
                         bank.get((atom,name),0.),seen.get((atom,name),0.),names[name],lexical.get(name,0.),
                         bank.get(same,0.),seen.get(same,0.),names[same[1]],lexical.get(same[1],0.),
                         sum(atom==x for x in base.plan) if isinstance(atom,tuple) else 0,
                         (1./(1.+case.turn-atom[1])) if isinstance(atom,tuple) else 0.])
        pools.append(tuple(candidates))
        features.append(np.asarray(rows,dtype=float))
    return tuple(pools),tuple(features)


def preferred(pools, scores, protect):
    """Maximize additive binding scores without a beam, pruning only with exact bounds."""
    choices = []
    for i,(p,q) in enumerate(zip(pools,scores,strict=True)):
        old_source = signature(p[0][0])
        admitted = [j for j,(atom,_) in enumerate(p) if not protect or i<3 or old_source<0 or signature(atom)==old_source]
        choices.append(sorted(admitted,key=lambda a:-q[a]))
    suffix = np.r_[np.cumsum([scores[i][options[0]] for i,options in enumerate(choices)][::-1])[::-1],0.]
    best = float(sum(s[0] for s in scores))
    winner = [0]*len(pools)

    def visit(i, partial, path):
        nonlocal best,winner
        if partial.score+suffix[i]<=best+1e-12:
            return
        if i==len(pools):
            best,winner = partial.score,path
            return
        for j in choices[i]:
            atom,value = pools[i][j]
            found = partial.append(atom,value,float(scores[i][j]))
            if found is not None:
                visit(i+1,found,[*path,j])

    visit(0,EMPTY,[])
    return winner,best-float(sum(s[0] for s in scores))


def state(row, options):
    result = EMPTY
    for pool,i in zip(row.pools,options,strict=True):
        result = result.append(*pool[i],0.)
        if result is None:
            raise ValueError('A selected state violates shared-field consistency')
    return expanded.with_response(World(result.answer,result.assignments,result.plan,1.),row.field,row.response)


def scenario(pools,x,case,field,response,values,clean,weight,alphabet,worlds):
    correct,source = [],[]
    for i,opts in enumerate(pools):
        target = case.reference[i]
        hit = ((RATE*len(set(values).intersection(target))/alphabet)+(1.-RATE)*int(clean in target))/weight
        correct.append(np.asarray([hit if atom==field and name==response else float(name in target) for atom,name in opts]))
        source.append(np.asarray([float(i>=3 and signature(atom)==case.sources[i-3]) for atom,_ in opts]))
    if clean is None:
        baseline = joined = False
    else:
        baseline = any(all(n in target for n,target in zip(materialize(w,field,clean),case.reference,strict=True)) for w in worlds)
        donors = [{(atom,n):1. for atom,n in pool if (clean if atom==field and n==response else n) in target}
                  for pool,target in zip(pools,case.reference,strict=True)]
        _,joined = can_assemble(donors,[{n for _,n in opts} for opts in donors])
    return Scenario(pools,x,tuple(correct),tuple(source),tuple(s>=0 for s in case.sources),field,response,
                    tuple(values),clean,alphabet,case.reference,weight,baseline,baseline or joined)


def record(frame,update,opened,guard,field,inputs,typed,spans,section):
    case = frame.case
    partition = list(route.distribution(update,(*typed,*spans)))
    worlds = []
    open_rows = []
    for response,_,clean,weight in partition:
        forecast = update.alternatives(response)
        candidates = (forecast.base,*forecast.alternatives)
        worlds.append(candidates)
        linked = tuple(expanded.with_response(w,field,response) for w in candidates)
        open_rows.append(expanded.Outcome(weight,np.empty(0),np.empty(0),forecast.features,field,clean,linked))
    trial = expanded.Trial((case.dialogue,case.turn),section,(field,),{},inputs[None,:],[open_rows],(),(),section)
    picks,predictions = route.frozen_forecast(trial,opened,guard)
    _,risk,threshold = guard['winner']['setting']
    outcomes = []
    for original,candidates,option,estimate,(response,values,clean,weight) in zip(
            open_rows,worlds,picks[0],predictions[0],partition,strict=True):
        j = option[0] if estimate is not None and estimate[0]-risk*estimate[1]>threshold else 0
        pools,x = binding_pools(frame,update,candidates[j],candidates,field,response,typed,spans)
        outcomes.append(scenario(pools,x,case,field,response,values,clean,weight,len(update.correction.read.names),original.worlds))
    return Frame(trial.key,section,tuple(outcomes),sum(i>=0 for i in case.sources))


def compile_rows(paths):
    parser,previous,_,base = expanded.models(paths.artifact)
    lexical = joblib.load(paths.reader)['vectorizer']
    venue = joblib.load(paths.venues)
    spans = joblib.load(paths.spans)
    correction = joblib.load(paths.prior)
    opened = joblib.load(paths.open_model)
    guard = joblib.load(paths.guard)
    if venue['receipt']['checkpoint']!=parser['weight_sha'] or venue['receipt']['span_model']!=sha(paths.spans):
        raise ValueError('Binding witnesses must use the frozen MPNet and span model')
    extractor = VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    known = joblib.load(paths.reference)
    if known['identity']['base']!=old.freeze_identity(paths):
        raise ValueError('Use the same frozen decoder and addresses as before')
    archived = {r['key']:r for r in known['rows']['val']}
    for _,section,raw,frames in old.partitions(paths,'val',parser,base,lexical):
        dialogues = {d['dialogue_id']:d for d in raw}
        meta = section=='metadata'
        decoder = base['configuration'][section]['decoder']
        for f in frames:
            case = f.case
            saved = archived.pop((case.dialogue,case.turn))
            prefix = visible_prefix(dialogues[case.dialogue],case.turn)
            predicted = predict_spans(spans,prefix)
            typed = score(extractor,venue['models'],prefix)
            hints = field_text_hints(prefix,case.fields,predicted)
            controls = {m:case.fields.index(q) for m,q in other_queries(f.rank).items()}
            public = [old.complete.features(f,q,parser,previous,decoder,meta) for q in case.fields]
            j = base['select'].choose(public,controls)
            field = case.fields[j]
            if j!=saved['controls']['frozen'] or tuple(case.fields)!=saved['fields']:
                raise ValueError('The fixed selection changed')
            matrix = np.column_stack((query_features(f,case.fields,predicted,hints,meta),public,base['select'].scores(public)))
            update = OpenUpdate(StateCorrection(f,field,parser,previous,decoder,SUPPORT,meta),correction,predicted,hints)
            row = record(f,update,opened,guard,field,matrix[j],typed,predicted,section)
            measured = np.sum([values(s,(0,)*5,case.sources) for s in row.scenarios],axis=0)
            np.testing.assert_allclose(measured,saved['returns'][j,0],rtol=0.,atol=1e-12)
            yield row,case.sources
        print(section,'join receipts',len(frames),flush=True)
    if archived:
        raise ValueError('Omitted development frames')


def fit(rows):
    x,y,source,ws,wr = [],[],[],[],[]
    for frame,_ in rows:
        for r in frame.scenarios:
            for i,(features,value,label) in enumerate(zip(r.features,r.correct,r.source,strict=True)):
                x.extend(features)
                y.extend(value)
                source.extend(label)
                w = r.weight/len(features)
                ws.extend([w]*len(features))
                wr.extend([w if i>=3 and r.sources_known[i-3] else 0.]*len(features))
    rows = np.asarray(x)
    def learner(t,w):
        return HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,min_samples_leaf=35,learning_rate=.075,
                                             l2_regularization=2.,early_stopping=False,random_state=737).fit(rows,t,sample_weight=w)
    return learner(y,ws),learner(source,wr)


def values(row, selected, sources):
    world = state(row,selected)
    exact = class_success(world,row.field,row.reference,row.alternatives,row.clean,row.alphabet)
    correct = sum(a==b and b>=0 for a,b in zip(source_signature(world),sources,strict=True))
    return exact,row.weight*correct


def develop(rows):
    groups = [r.key[0].split(':',1)[-1] for r,_ in rows]
    results = [None]*len(rows)
    for fold,(train,test) in enumerate(GroupKFold(n_splits=5).split(rows,groups=groups),1):
        value,copy = fit([rows[i] for i in train])
        visits = [s for i in test for s in rows[i][0].scenarios]
        matrix = np.concatenate([x for r in visits for x in r.features])
        predictions = np.c_[np.log(np.clip(value.predict(matrix),.01,.99)),np.clip(copy.predict(matrix),0.,1.)]
        offset = 0
        for i in test:
            frame,source = rows[i]
            reference = np.zeros(2)
            policy = np.zeros((len(RULES),2))
            old_cover = new_cover = False
            for r in frame.scenarios:
                sizes = [len(p) for p in r.pools]
                end = offset+sum(sizes)
                forecasts = np.split(predictions[offset:end],np.cumsum(sizes)[:-1])
                offset = end
                base = (0,)*5
                reference += values(r,base,source)
                for k,(mode,cost,threshold) in enumerate(RULES):
                    totals = [a[:,0]+(cost*a[:,1] if j>=3 else 0.) for j,a in enumerate(forecasts)]
                    index,gain = preferred(r.pools,totals,mode=='protect')
                    policy[k] += values(r,index if gain>threshold else base,source)
                old_cover |= r.old_coverage
                new_cover |= r.join_coverage
            results[i] = {'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'original':reference.tolist(),
                          'candidates':policy.tolist(),'covered':(old_cover,new_cover)}
        if offset!=len(matrix):
            raise ValueError('Candidate prediction rows were not consumed exactly once')
        print('binding join fold',fold,'development frames',len(test),flush=True)
    return results


def run(paths):
    rows = list(compile_rows(paths))
    records = develop(rows)
    summary = []
    for i,rule in enumerate(RULES):
        gains = {}
        for name in ('ordinary','metadata'):
            part = [r for r in records if r['section']==name]
            delta = np.asarray([np.asarray(r['candidates'][i])-r['original'] for r in part])
            gains[name] = {'exact':float(delta[:,0].mean()),'copy':float(delta[:,1].sum()/sum(r['endpoints'] for r in part))}
        summary.append({'rule':rule,'gains':gains,'min_gain':min(x for g in gains.values() for x in g.values())})
    best = max(summary,key=lambda r:(r['min_gain'],sum(g['exact'] for g in r['gains'].values())))
    coverage = {name:np.asarray([r['covered'] for r in records if r['section']==name]).sum(axis=0).tolist()
                for name in ('ordinary','metadata')}
    print('binding coverage',coverage,'best grouped rule',best,flush=True)
    atomic_json(paths.output,{'records':records,'rules':summary,'best':best,'coverage':coverage,
                              'base':old.freeze_identity(paths),'reference':sha(paths.reference),'source':sha(__file__)})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues','reference','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh development output')
    run(args)
