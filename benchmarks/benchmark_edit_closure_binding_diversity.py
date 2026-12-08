"""Deduplicate one-read five-slot candidates by outcome and COPY source before review."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_review as review
from .edit_closure_open_replan import materialize
from .edit_closure_recombination import EMPTY


ARMS = ('semantic','diverse')
COUNT = 5
SEARCH_COUNT = 24


def key(plan, answer, field, response):
    """Preserve dependence on the same read, alongside endpoint source classes."""
    rendered = tuple(None if atom==field and name==response else name
                     for atom,name in zip(plan,answer,strict=True))
    return (*rendered,*(join.signature(a) for a in plan[3:]))


def identity(row, indices):
    plan,answer = zip(*(p[i] for p,i in zip(row.pools,indices,strict=True)),strict=True)
    return key(plan,answer,row.field,row.response)


def distinct(row, local, count):
    """Keep the highest-scoring legal representative for each retained outcome."""
    orders = [sorted(range(len(s)),key=lambda i:-s[i]) for s in local]
    suffix = np.r_[np.cumsum([s[o[0]] for s,o in zip(local,orders,strict=True)][::-1])[::-1],0.]
    anchor = identity(row,(0,)*len(row.pools))
    winners = {}

    def visit(i, partial, indices):
        if len(winners)==count:
            least = min(winners.values())[0]
            if partial.score+suffix[i]<=least+1e-12:
                return
        if i==len(row.pools):
            outcome = key(partial.plan,partial.answer,row.field,row.response)
            if outcome==anchor:
                return
            if outcome in winners:
                if partial.score>winners[outcome][0]+1e-12:
                    winners[outcome] = partial.score,indices
            else:
                if len(winners)==count:
                    del winners[min(winners,key=winners.__getitem__)]
                winners[outcome] = partial.score,indices
            return
        for j in orders[i]:
            next_state = partial.append(*row.pools[i][j],float(local[i][j]))
            if next_state is not None:
                visit(i+1,next_state,(*indices,j))

    visit(0,EMPTY,())
    return sorted(winners.values(),reverse=True)


def diverse(row,candidates):
    """Spend the same five review places on different value and source changes."""
    if not candidates:
        return []
    score,paths = zip(*candidates,strict=True)
    anchor = identity(row,(0,)*len(row.pools))
    outlines = [frozenset((i,name) for i,(old,name) in enumerate(zip(anchor,identity(row,j),strict=True))
                          if old!=name) for j in paths]
    top = [0]
    remaining = list(range(1,len(paths)))
    while remaining and len(top)<COUNT:
        def priority(a):
            duplicate = max(len(outlines[a]&outlines[b])/len(outlines[a]|outlines[b]) for b in top)
            return score[a]-.45*duplicate
        i = max(remaining,key=priority)
        top.append(i)
        remaining.remove(i)
    return [paths[i] for i in top]


def choices(frame,row,profile,paths,source):
    original = (0,)*5
    before = np.asarray(join.values(row,original,source))
    reference = join.state(row,original)
    base = np.asarray([a[0] for a in profile])
    features, observed, cleaned = [],[],[]
    for path in paths:
        world = join.state(row,path)
        new = np.asarray([a[i] for a,i in zip(profile,path,strict=True)])
        actual,copy = np.asarray(join.values(row,path,source))-before
        values = np.asarray([x[i] for x,i in zip(row.features,path,strict=True)])
        delta = np.asarray([x[i]-x[0] for x,i in zip(row.features,path,strict=True)])
        features.append(np.r_[frame.section=='metadata',new.ravel(),base.ravel(),(new-base).ravel(),
                              np.sum(new-base,axis=0),np.max(new-base,axis=0),np.min(new-base,axis=0),
                              sum(t!=0 for t in path),values.ravel(),delta.ravel()])
        observed.append((actual,review.harm(reference,world,row),copy))
        cleaned.append(row.clean is not None and all(v in t for v,t in zip(materialize(world,row.field,row.clean),
                                                                         row.reference,strict=True)))
    return row.weight,before,np.asarray(features),np.asarray(observed),any(cleaned)


def compile_options(rows,models,diagnostics=False):
    matrix = np.concatenate([x for frame,_ in rows for s in frame.scenarios for x in s.features])
    local = np.c_[np.log(np.clip(models[0].predict(matrix),.01,.99)),np.clip(models[1].predict(matrix),0.,1.)]
    offset = 0
    result,diag = {name:[] for name in ARMS},[]
    for frame,source in rows:
        groups = {name:[] for name in ARMS}
        info = None
        for row in frame.scenarios:
            sizes = [len(p) for p in row.pools]
            end = offset+sum(sizes)
            profile = np.split(local[offset:end],np.cumsum(sizes)[:-1])
            offset = end
            scores = [a[:,0]+(.2*a[:,1] if i>=3 else 0.) for i,a in enumerate(profile)]
            candidates = distinct(row,scores,SEARCH_COUNT)
            shortlist = [p for _,p in candidates[:COUNT]]
            alternative = diverse(row,candidates)
            groups['semantic'].append(choices(frame,row,profile,shortlist,source))
            groups['diverse'].append(choices(frame,row,profile,alternative,source))
            if diagnostics and row.clean is not None:
                raw = review.shortlist(row.pools,scores,COUNT)
                anchor = identity(row,(0,)*5)
                keys = {identity(row,idx) for idx in raw}-{anchor}
                info = (len(raw),len(keys),len(shortlist),len(alternative))
        for name in ARMS:
            result[name].append((frame,groups[name]))
        diag.append(info)
    if offset!=len(matrix):
        raise ValueError('A scored binding was reused or lost')
    return result,diag


def evaluate(rows):
    ids = [r.key[0].split(':',1)[-1] for r,_ in rows]
    records = [None]*len(rows)
    for fold,(fit,test) in enumerate(GroupKFold(n_splits=5).split(rows,groups=ids),1):
        train = [rows[i] for i in fit]
        inner = {m:[] for m in ARMS}
        for a,b in GroupKFold(n_splits=3).split(train,groups=[ids[i] for i in fit]):
            bundles,_ = compile_options([train[i] for i in b],join.fit([train[i] for i in a]))
            for m in ARMS:
                inner[m].extend(bundles[m])
        gate = {m:review.fit_verifier(inner[m]) for m in ARMS}
        candidates,diagnostics = compile_options([rows[i] for i in test],join.fit(train),diagnostics=True)
        for k,i in enumerate(test):
            frame = rows[i][0]
            info = {'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'duplicate_counts':diagnostics[k]}
            for m in ARMS:
                _,scenarios = candidates[m][k]
                changes = np.zeros((len(review.RULES),2))
                for _,_,features,y,_ in scenarios:
                    if not len(features):
                        continue
                    gain,harm,copy = (model.predict(features) for model in gate[m])
                    harm = np.maximum(harm,0.)
                    for index,(risk,benefit,threshold) in enumerate(review.RULES):
                        utility = np.where(copy>=-.035,gain-risk*harm+benefit*copy,-np.inf)
                        q = int(utility.argmax())
                        if utility[q]>threshold:
                            changes[index] += y[q,[0,2]]
                info[m] = {'changes':changes.tolist(),'covered':any(s[4] for s in scenarios)}
            records[i] = info
        print('deduplicated nested fold',fold,len(test),'held frames',flush=True)
    return records


def summarize(rows,original,arms=ARMS):
    index = {tuple(r['key']):r for r in original['records']}
    report = {}
    for m in arms:
        rules = []
        added = {}
        for i,setting in enumerate(review.RULES):
            sections = {}
            for section in ('ordinary','metadata'):
                part = [r for r in rows if r['section']==section]
                signal = np.asarray([r[m]['changes'][i] for r in part])
                sections[section] = {'exact':float(signal[:,0].mean()),
                                     'copy':float(signal[:,1].sum()/sum(r['endpoints'] for r in part))}
                added[section] = sum(r[m]['covered'] and not index[r['key']]['coverage'][0] for r in part)
            rules.append({'rule':setting,'deltas':sections,'minimum':min(v for s in sections.values() for v in s.values())})
        best = max(rules,key=lambda r:(r['minimum'],sum(s['exact'] for s in r['deltas'].values())))
        report[m] = {'best':best,'rules':rules,'added_clean_coverage':added}
    return report


def run(args):
    previous = json.loads(args.review.read_bytes())
    if (previous['source']!=sha(review.__file__) or previous['binding_source']!=sha(join.__file__)
            or previous['reference']!=sha(args.reference)):
        raise ValueError('The fixed reader, decoder, binding pool and shortlist baseline must match')
    rows = list(join.compile_rows(args))
    records = evaluate(rows)
    result = summarize(records,previous)
    print('same-size shortlist results',{m:{k:v for k,v in p.items() if k!='rules'} for m,p in result.items()},flush=True)
    atomic_json(args.output,{'arms':result,'records':records,'inputs':{'review':sha(args.review),'reference':sha(args.reference)},
                             'source':sha(__file__)})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model',
                 'venues','reference','review','output'):
        parser.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use an unused destination')
    run(args)
