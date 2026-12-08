"""Ground named route endpoints in visible history before relaxing a value guard."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_diversity as diversity
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_review as review
from . import benchmark_edit_closure_binding_witness as witness
from . import benchmark_edit_closure_evidence_guard as guard
from . import benchmark_edit_closure_flip_verifier as flip
from . import benchmark_edit_closure_read_value as old
from .edit_closure_entities import TAXI,canonical
from .edit_closure_open_spans import visible_prefix
from .edit_closure_route_evidence import REVISION_WORD,ROUTE_WORD
from .edit_closure_route_recovery import ENDPOINT,route_pair


ARMS = ('value_guard','full_name','alias')
CAR = re.compile(r'\b(?:car|cars)\b',re.I)
NEGATION = re.compile(r'\b(?:not|never|avoid|cancel|except)\b',re.I)
GENERIC = frozenset('a an the my our that this hotel house guest guesthouse restaurant place park museum station terminal'
                    ' shopping centre center attraction street road avenue square east west north south'.split())


@lru_cache(maxsize=4096)
def request(prefix,turn):
    latest = None
    for stamp,user,text in prefix:
        if not user or stamp>turn:
            continue
        transport = bool(TAXI.search(text) or ROUTE_WORD.search(text) or CAR.search(text))
        correction = bool(REVISION_WORD.search(text) and ENDPOINT.search(text))
        if not (transport or correction):
            continue
        if NEGATION.search(text):
            latest = None
            continue
        pair = route_pair(text)
        if pair is not None:
            latest = stamp,pair
        elif correction or ENDPOINT.search(text):
            latest = None
    return latest


def matches_alias(short,long):
    salient = set(short.split())-GENERIC
    return short!=long and len(salient)>=2 and witness.contains(long,short)


def link(named,role_text,allow_alias):
    """Find a unique name and field domain, taking exact names before aliases."""
    names = {name for name,_ in named}
    if role_text in names:
        name = role_text
    elif allow_alias:
        candidates = {name for name in names if matches_alias(role_text,name)}
        if len(candidates)!=1:
            return None
        name = next(iter(candidates))
    else:
        return None
    fields = {field for entity,field in named if entity==name}
    return (name,fields) if len({f[0] for f in fields})==1 else None


def claims(row,proof,route,turn):
    if route is None:
        return ((),())
    mark,names = route
    strength = 1./(1.+turn-mark)
    graphs = []
    for use_alias in (False,True):
        licensed = []
        for slot,span in enumerate(names,start=3):
            pool = row.pools[slot]
            grounded = [(name,atom) for (atom,name),features in zip(pool,proof[slot],strict=True)
                        if isinstance(atom,tuple) and name and (features[13] or (atom==row.field and name==row.response))
                        and atom[1]<=mark]
            found = link(grounded,span,use_alias)
            if found is None:
                continue
            name,fields = found
            for i,((atom,val),features) in enumerate(zip(pool,proof[slot],strict=True)):
                if (val==name and atom in fields and strength>max(features[5],features[7])
                        and not features[9]):
                    licensed.append((slot,i))
        graphs.append(tuple(licensed))
    return tuple(graphs)


def admission(row,proof,path,proofs):
    base = tuple(p[0] for p in row.pools)
    older = tuple(x[0] for x in proof)
    tested = []
    for grants in ((),*proofs):
        # A named link certifies only its own endpoint. All other changes see the old guard.
        admitted = tuple(0 if (slot,i) in grants else i for slot,i in enumerate(path))
        after = tuple(p[i] for p,i in zip(row.pools,admitted,strict=True))
        newer = tuple(x[i] for x,i in zip(proof,admitted,strict=True))
        tested.append(guard.admit(base,after,older,newer,row.field,row.response)[0])
    return tuple(tested)


def masks(rows,ranker,tables,routes):
    matrix = np.concatenate([f for frame,_ in rows for s in frame.scenarios for f in s.features])
    local = np.c_[np.log(np.clip(ranker[0].predict(matrix),.01,.99)),np.clip(ranker[1].predict(matrix),0.,1.)]
    offset = 0
    records = []
    for frame,_ in rows:
        groups = []
        for row,proof in zip(frame.scenarios,tables[frame.key],strict=True):
            sizes = [len(p) for p in row.pools]
            end = offset+sum(sizes)
            profile = np.split(local[offset:end],np.cumsum(sizes)[:-1])
            offset = end
            score = [p[:,0]+(.2*p[:,1] if i>=3 else 0.) for i,p in enumerate(profile)]
            paths = [p for _,p in diversity.distinct(row,score,witness.WIDTH)]
            certificate = claims(row,proof,routes[frame.key],frame.key[1])
            groups.append(np.array([admission(row,proof,p,certificate) for p in paths],dtype=bool).reshape(-1,3))
        records.append(groups)
    if offset!=len(matrix):
        raise ValueError('A candidate binding was not scored')
    return records


def evaluate(held,checked,copy,heads):
    first = guard.evaluate(held,[[s[:,:2] for s in t] for t in checked],copy,heads)
    second = guard.evaluate(held,[[s[:,1:] for s in t] for t in checked],copy,heads)
    for a,b in zip(first,second,strict=True):
        assert a['binding_evidence']==b['value_evidence'] and a['opportunity'][2]==b['opportunity'][1]
        for name,entry in zip(ARMS,(a['value_evidence'],a['binding_evidence'],b['binding_evidence']),strict=True):
            a[name] = entry
        a['opportunity'] = (*a['opportunity'][1:],b['opportunity'][2])
        a['admitted_counts'] = (*a['admitted_counts'][1:],b['admitted_counts'][2])
        for name in guard.ARMS:
            del a[name]
    return first


def run(paths):
    base = json.loads(paths.baseline.read_bytes())
    alias = json.loads(paths.alias.read_bytes())
    if (base['implementation']!=sha(guard.__file__) or base['reference']!=sha(paths.reference)
            or alias['inputs']['review']!=sha(paths.review)):
        raise ValueError('Use the archived guard and matched read receipt')
    train,train_features,dev,dev_features,replaced = flip.prepare(paths)
    if len(train)!=base['training_frames'] or json.loads(json.dumps(replaced))!=alias['matched_replacements']:
        raise ValueError('Paired training exposure changed')
    group = [row.key[0] for row,_ in train]
    inner = []
    for i,(a,b) in enumerate(GroupKFold(n_splits=3).split(train,groups=group),1):
        inner.extend(witness.offers([train[j] for j in b],join.fit([train[j] for j in a]),train_features,True))
        print('grouped candidate fold',i,len(b),flush=True)
    copy,heads = review.fit_verifier(inner)[2],flip.fit(inner)
    ranker = join.fit(train)
    contexts = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    routes = {(key,when):request(visible_prefix(contexts[key],when),when) for (key,when) in (f.key for f,_ in dev)}
    held = witness.offers(dev,ranker,dev_features,True)
    records = evaluate(held,masks(dev,ranker,dev_features,routes),copy,heads)
    archived = {tuple(r['key']):r for r in base['records']}
    if len(records)!=len(archived) or {r['key'] for r in records}!=archived.keys():
        raise ValueError('Development frame identities changed')
    for r in records:
        ref = archived[r['key']]
        if (r['value_guard']!=ref['value_evidence'] or r['opportunity'][0]!=ref['opportunity'][1]
                or r['admitted_counts'][0]!=ref['admitted_counts'][1] or list(r['read'])!=ref['read']
                or r['original']!=ref['original']):
            raise ValueError(f'The matched guard changed in {r["key"]}')
        r['route_witness'] = routes[r['key']] is not None
    arms = diversity.summarize(records,json.loads(paths.review.read_bytes()),ARMS)
    print('best named-link rules',{arm:a['best'] for arm,a in arms.items()},flush=True)
    atomic_json(paths.output,{'arms':arms,'records':records,'training_frames':len(train),'replaced_views':len(replaced),
                             'implementation':sha(__file__),'baseline':sha(paths.baseline),'reference':sha(paths.reference)})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','review','baseline','alias','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
