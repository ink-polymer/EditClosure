"""Check the public evidence for each changed slot before committing a closed update."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_diversity as diversity
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_review as review
from . import benchmark_edit_closure_binding_witness as witness
from . import benchmark_edit_closure_flip_verifier as flip


ARMS = ('unrestricted','value_evidence','binding_evidence')


def admit(before,after,old_features,new_features,field,response):
    """Only use bindings and evidence computed from the visible prefix and observed response."""
    value_supported = binding_supported = True
    paid_domain = field[0]
    for slot,(old,new,old_proof,proof) in enumerate(zip(before,after,old_features,new_features,strict=True)):
        if old==new:
            continue
        old_atom,old_name = old
        atom,name = new
        read_binding = new==(field,response)
        changes_value = name!=old_name or read_binding!=(old==(field,response))
        changes_source = slot>=3 and atom!=old_atom
        if not changes_value and not changes_source:
            continue

        text = max(proof[4],proof[6])
        stronger_text = bool(name and text>max(proof[5],proof[7],old_proof[4],old_proof[6]))
        explicit_source = slot>=3 and isinstance(atom,tuple) and proof[10] and proof[12]>0.
        previous_field = before[paid_domain][0]
        inherits_paid = (slot>=3 and isinstance(previous_field,tuple) and old_atom==previous_field
                         and after[paid_domain]==(field,response))
        linked_read = read_binding and (slot==paid_domain or old_atom==field or explicit_source or inherits_paid)
        if changes_value and not (stronger_text or linked_read):
            value_supported = False
        if changes_source and not (explicit_source or linked_read):
            binding_supported = False
    return value_supported,value_supported and binding_supported


def masks(rows,models,tables):
    """Rebuild the fixed shortlist identities without supervision or an additional read."""
    matrix = np.concatenate([x for frame,_ in rows for row in frame.scenarios for x in row.features])
    value = np.log(np.clip(models[0].predict(matrix),.01,.99))
    source = np.clip(models[1].predict(matrix),0.,1.)
    offset = 0
    guarded = []
    for frame,_ in rows:
        groups = []
        for row,features in zip(frame.scenarios,tables[frame.key],strict=True):
            local = []
            for slot,pool in enumerate(row.pools):
                end = offset+len(pool)
                local.append(value[offset:end] + (0.2*source[offset:end] if slot>=3 else 0.))
                offset = end
            paths = [p for _,p in diversity.distinct(row,local,witness.WIDTH)]
            before = tuple(p[0] for p in row.pools)
            old = tuple(x[0] for x in features)
            permissions = []
            for path in paths:
                after = tuple(pool[i] for pool,i in zip(row.pools,path,strict=True))
                new = tuple(x[i] for x,i in zip(features,path,strict=True))
                permissions.append(admit(before,after,old,new,row.field,row.response))
            groups.append(np.asarray(permissions,dtype=bool).reshape(-1,2))
        guarded.append(groups)
    if offset!=len(matrix):
        raise ValueError('One or more candidate bindings were skipped')
    return guarded


def choices(gain,harm,copy,allowed):
    indices = np.flatnonzero(allowed)
    if not len(indices):
        return [None]*len(review.RULES)
    offered = gain[indices],harm[indices],copy[indices]
    selected = [flip.score_rule(*offered,rule) for rule in review.RULES]
    return [indices[i] if i is not None else None for i in selected]


def evaluate(held,permissions,copy_head,transition):
    records = []
    for (frame,options),checks in zip(held,permissions,strict=True):
        changes = {arm:np.zeros((len(review.RULES),2)) for arm in ARMS}
        opportunity = np.zeros((len(ARMS),3))
        admitted_counts = np.zeros(len(ARMS),dtype=int)
        for (_,_,x,y,_),eligible in zip(options,checks,strict=True):
            if len(eligible)!=len(x):
                raise ValueError('The shortlist and its evidence mask have unequal length')
            if not len(x):
                continue
            gain,harm = flip.compose(*(head.predict(x) for head in transition))
            copy = copy_head.predict(x)
            exact,_,source = y.T
            allowed = (np.ones(len(x),dtype=bool),*eligible.T)
            for a,(arm,allowed_mask) in enumerate(zip(ARMS,allowed,strict=True)):
                admitted_counts[a] += int(allowed_mask.sum())
                for i,j in enumerate(choices(gain,harm,copy,allowed_mask)):
                    if j is not None:
                        changes[arm][i] += y[j,[0,2]]
                opportunity[a] += (max(0.,float(exact[allowed_mask].max(initial=0.))),
                                   max(0.,float(source[allowed_mask].max(initial=0.))),
                                   max(0.,float(exact[allowed_mask&(source>=-1e-12)].max(initial=0.))))
        row = {'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'read':frame.scenarios[0].field,
               'original':np.sum([r[1] for r in options],axis=0).tolist(),'covered':any(r[4] for r in options),
               'opportunity':opportunity.tolist(),'admitted_counts':admitted_counts.tolist()}
        for arm in ARMS:
            row[arm] = {'changes':changes[arm].tolist(),'covered':row['covered']}
        records.append(row)
    return records


def run(paths):
    archived = json.loads(paths.baseline.read_bytes())
    alias = json.loads(paths.alias.read_bytes())
    if (archived['implementation']!=sha(flip.__file__) or archived['reference']!=sha(paths.reference)
            or archived['baseline']!=sha(paths.alias) or alias['inputs']['review']!=sha(paths.review)):
        raise ValueError('The frozen shortlist, archive and read receipt must agree')
    fit_rows,fit_features,dev,dev_features,replaced = flip.prepare(paths)
    if len(fit_rows)!=archived['training_frames'] or json.loads(json.dumps(replaced))!=alias['matched_replacements']:
        raise ValueError('The paired training exposure must match')
    inner = []
    groups = [row.key[0] for row,_ in fit_rows]
    for i,(a,b) in enumerate(GroupKFold(n_splits=3).split(fit_rows,groups=groups),1):
        inner.extend(witness.offers([fit_rows[j] for j in b],join.fit([fit_rows[j] for j in a]),fit_features,True))
        print('grouped training fold',i,len(b),flush=True)
    copy_model = review.fit_verifier(inner)[2]
    transition = flip.fit(inner)
    ranker = join.fit(fit_rows)
    held = witness.offers(dev,ranker,dev_features,True)
    records = evaluate(held,masks(dev,ranker,dev_features),copy_model,transition)
    prior = {tuple(r['key']):r for r in archived['records']}
    if len(records)!=len(prior) or {r['key'] for r in records}!=prior.keys():
        raise ValueError('The development frame set changed')
    for r in records:
        before = prior[r['key']]
        if (r['unrestricted']!=before['transition'] or r['opportunity'][0]!=before['opportunity']
                or list(r['read'])!=before['read'] or r['original']!=before['original']):
            raise ValueError(f'The unrestricted model failed to reproduce the archived result in {r["key"]}')
    arms = diversity.summarize(records,json.loads(paths.review.read_bytes()),ARMS)
    print('evidence guard development settings',{name:result['best'] for name,result in arms.items()},flush=True)
    atomic_json(paths.output,{'arms':arms,'records':records,'baseline':sha(paths.baseline),'reference':sha(paths.reference),
                             'implementation':sha(__file__),'training_frames':len(fit_rows),'replaced_views':len(replaced)})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','review','baseline','alias','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
