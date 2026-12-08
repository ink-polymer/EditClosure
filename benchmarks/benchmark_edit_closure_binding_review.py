"""Cross-fit a complete-state verifier for closed binding joins."""

import argparse
import heapq
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_join as join
from .edit_closure_open_replan import materialize, opening
from .edit_closure_recombination import EMPTY


RULES = tuple(product((1.,2.),(0.,.2),(.015,.045,.09)))


def shortlist(pools, local, count=5):
    """Keep the exact K best distinct non-anchor bindings under additive local scores."""
    order = [sorted(range(len(x)),key=lambda t:-x[t]) for x in local]
    upper = np.r_[np.cumsum([x[o[0]] for x,o in zip(local,order,strict=True)][::-1])[::-1],0.]
    pending = []

    def visit(i,partial,path):
        if len(pending)==count and partial.score+upper[i]<=pending[0][0]+1e-12:
            return
        if i==len(pools):
            if any(path):
                entry = partial.score,path
                if len(pending)==count:
                    heapq.heapreplace(pending,entry)
                else:
                    heapq.heappush(pending,entry)
            return
        for j in order[i]:
            option = partial.append(*pools[i][j],float(local[i][j]))
            if option is not None:
                visit(i+1,option,(*path,j))

    visit(0,EMPTY,())
    return [p for _,p in sorted(pending,reverse=True)]


def allowed(world,row):
    """A set of successful response names, or None for a response-independent success."""
    dynamic = opening(world) is not None
    sets = []
    for atom,v,t in zip(world.plan,world.answer,row.reference,strict=True):
        if dynamic and atom==row.field:
            sets.append(set(t))
        elif v not in t:
            return set()
    return set.intersection(*sets) if sets else None


def harm(original,candidate,row):
    a,b = allowed(original,row),allowed(candidate,row)
    if b is None:
        return 0.
    if a is None:
        a = set(row.alternatives)
        if row.clean is not None:
            a.add(row.clean)
    difference = a-b
    return join.RATE*len(difference.intersection(row.alternatives))/row.alphabet+(1.-join.RATE)*int(row.clean in difference)


def proposals(rows,models):
    all_features = np.concatenate([x for frame,_ in rows for r in frame.scenarios for x in r.features])
    local = np.c_[np.log(np.clip(models[0].predict(all_features),.01,.99)),
                  np.clip(models[1].predict(all_features),0.,1.)]
    offset = 0
    all_rows = []
    for frame,source in rows:
        results = []
        for r in frame.scenarios:
            sizes = [len(p) for p in r.pools]
            take = local[offset:offset+sum(sizes)]
            offset += sum(sizes)
            profile = np.split(take,np.cumsum(sizes)[:-1])
            ranked = [a[:,0]+(.2*a[:,1] if i>=3 else 0.) for i,a in enumerate(profile)]
            candidates = shortlist(r.pools,ranked)
            original = (0,)*5
            before = np.asarray(join.values(r,original,source))
            reference = join.state(r,original)
            seen = set()
            features, observed, cleaned = [], [], []
            for path in candidates:
                world = join.state(r,path)
                identity = world.plan,world.answer
                if identity in seen:
                    continue
                seen.add(identity)
                new = np.asarray([a[i] for a,i in zip(profile,path,strict=True)])
                base = np.asarray([a[0] for a in profile])
                actual,copy = np.asarray(join.values(r,path,source))-before
                values = np.asarray([x[i] for x,i in zip(r.features,path,strict=True)])
                delta = np.asarray([x[i]-x[0] for x,i in zip(r.features,path,strict=True)])
                features.append(np.r_[frame.section=='metadata',new.ravel(),base.ravel(),(new-base).ravel(),
                                      np.sum(new-base,axis=0),np.max(new-base,axis=0),np.min(new-base,axis=0),
                                      sum(t!=0 for t in path),values.ravel(),delta.ravel()])
                observed.append((actual,harm(reference,world,r),copy))
                cleaned.append(r.clean is not None and all(v in t for v,t in zip(materialize(world,r.field,r.clean),
                                                                                 r.reference,strict=True)))
            results.append((r.weight,before,np.asarray(features),np.asarray(observed),any(cleaned)))
        all_rows.append((frame,results))
    if offset!=len(all_features):
        raise ValueError('Lost or reused a scored binding')
    return all_rows


def fit_verifier(rows):
    scenarios = [r for _,frame in rows for r in frame if len(r[2])]
    x = np.concatenate([r[2] for r in scenarios])
    y = np.concatenate([r[3]/r[0] for r in scenarios])
    weights = np.concatenate([np.full(len(r[2]),r[0]/len(r[2])) for r in scenarios])
    return [HistGradientBoostingRegressor(max_iter=65,max_leaf_nodes=10,min_samples_leaf=38,learning_rate=.075,
                                          l2_regularization=2.,early_stopping=False,random_state=997)
            .fit(x,reward,sample_weight=weights) for reward in y.T]


def grouped(rows):
    keys = [r.key[0].split(':',1)[-1] for r,_ in rows]
    results = [None]*len(rows)
    for fold,(train,test) in enumerate(GroupKFold(n_splits=5).split(rows,groups=keys),1):
        inner = []
        training = [rows[i] for i in train]
        for fit,hold in GroupKFold(n_splits=3).split(training,groups=[keys[i] for i in train]):
            inner.extend(proposals([training[i] for i in hold],join.fit([training[i] for i in fit])))
        gate = fit_verifier(inner)
        held = proposals([rows[i] for i in test],join.fit(training))
        for i,(frame,scenarios) in zip(test,held,strict=True):
            baseline = np.sum([x[1] for x in scenarios],axis=0)
            changes = np.zeros((len(RULES),2))
            short = False
            for _,_,features,observed,clean in scenarios:
                short |= clean
                if not len(features):
                    continue
                g,h,s = [m.predict(features) for m in gate]
                h = np.maximum(h,0.)
                for k,(risk,benefit,threshold) in enumerate(RULES):
                    score = np.where(s>=-.035,g-risk*h+benefit*s,-np.inf)
                    q = int(score.argmax())
                    if score[q]>threshold:
                        changes[k] += observed[q,[0,2]]
            results[i] = {'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'original':baseline.tolist(),
                          'changes':changes.tolist(),'coverage':(any(r.old_coverage for r in frame.scenarios),short)}
        print('nested state-review fold',fold,len(test),'held frames',flush=True)
    return results


def run(args):
    rows = grouped(list(join.compile_rows(args)))
    summary = []
    for i,r in enumerate(RULES):
        groups = {}
        for section in ('ordinary','metadata'):
            data = [p for p in rows if p['section']==section]
            delta = np.asarray([p['changes'][i] for p in data])
            groups[section] = {'exact':float(delta[:,0].mean()),'copy':float(delta[:,1].sum()/sum(p['endpoints'] for p in data))}
        summary.append({'rule':r,'groups':groups,'minimum':min(v for block in groups.values() for v in block.values())})
    best = max(summary,key=lambda m:(m['minimum'],sum(a['exact'] for a in m['groups'].values())))
    print('best closed-state review rule',best,flush=True)
    atomic_json(args.output,{'summary':summary,'best':best,'records':rows,
                             'binding_source':sha(join.__file__),'source':sha(__file__),'reference':sha(args.reference)})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues','reference','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh development output')
    run(args)
