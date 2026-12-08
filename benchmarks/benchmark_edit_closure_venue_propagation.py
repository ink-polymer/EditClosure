"""Propagate a publicly witnessed route name to its active venue slot."""

import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_witness as witness
from . import benchmark_edit_closure_public_bindings as public
from . import benchmark_edit_closure_read_value as old
from .edit_closure_entities import NULLS,canonical
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import visible_prefix


ARMS = ('same_value','route_value','same_plus_venue','route_plus_venue')


def active_links(prefix,turn,fields,links):
    """Require the latest public field in a domain to support the landmark name."""
    visible = {stamp:canonical(text) for stamp,_,text in prefix if stamp<turn}
    latest = {}
    for d,t in fields:
        if t in visible and t>latest.get(d,-1):
            latest[d] = t
    names = {p[1] for p in links if p is not None}
    supported = []
    for p in links:
        if p is None:
            continue
        (domain,_),name = p
        text = visible.get(latest.get(domain,-1),'')
        if witness.contains(text,name) and not any(witness.contains(text,n) for n in names-{name}):
            supported.append(p)
    return tuple(supported)


def propagate(row,endpoint_bindings,active):
    """Keep each accepted endpoint's lineage and add only compatible venue assignments."""
    base = public.output_function(endpoint_bindings,row)
    proposals = []
    by_domain = {}
    for atom,name in active:
        domain = atom[0]
        if (atom,name) not in endpoint_bindings[3:] or atom==row.field or base[domain] in (None,name):
            continue
        by_domain.setdefault(domain,set()).add((atom,name))
    updates = {domain:next(iter(options)) for domain,options in by_domain.items() if len(options)==1}
    slots = sorted(updates)
    for use in product((False,True),repeat=len(slots)):
        patch = {i:updates[i] for i,keep in zip(slots,use,strict=True) if keep}
        bindings = tuple(patch.get(i,old) for i,old in enumerate(endpoint_bindings))
        expanded = public.closed(row,bindings)
        if expanded is not None:
            proposals.append((expanded,bindings,tuple(patch)))
    return max(proposals,key=lambda p:len(p[2])),proposals


def mistakes(row,world):
    answer = materialize(world,row.field,row.clean)
    wrong = tuple(value not in target for value,target in zip(answer,row.reference,strict=True))
    return (sum(wrong[:3]),sum(wrong[3:]))


def remaining_venues(row,world,prefix,fields,active):
    """Audit public gold-name coverage for still-wrong venue slots on a clean read."""
    answer = materialize(world,row.field,row.clean)
    text = {stamp:canonical(value) for stamp,_,value in prefix}
    reached = {atom[0] for atom,_ in active}
    missing = []
    for slot in range(3):
        target = row.reference[slot]
        if answer[slot] in target:
            continue
        names = target-NULLS
        legal = sorted((t for d,t in fields if d==slot and t in text),reverse=True)
        matches = [t for t in legal if any(witness.contains(text[t],name) for name in names)]
        missing.append({'slot':slot,'active_route_domain':slot in reached,'null_gold':not names,
                        'has_name_in_legal_text':bool(matches),'has_name_in_latest_text':bool(matches and matches[0]==legal[0]),
                        'paid_in_source_domain':slot==row.field[0]})
    return missing


def evaluate(rows,contexts,receipts):
    results = []
    for frame,sources in rows:
        key,turn = frame.key
        receipt = receipts[frame.key]
        paid = receipt['fields'][receipt['controls']['frozen']]
        prefix = visible_prefix(contexts[key],turn)
        links = public.links(prefix,turn,receipt['fields'],paid)
        active = active_links(prefix,turn,receipt['fields'],links)
        base = []
        effects = np.zeros((len(ARMS),2))
        opportunity = np.zeros((len(ARMS),2))
        commits = np.zeros(2)
        clean = None
        venue_errors = None
        for row in frame.scenarios:
            if row.field!=paid or paid[1]>=turn:
                raise ValueError('The paid read address must remain fixed')
            original = public.closed(row,tuple(p[0] for p in row.pools))
            before = public.values(row,original,sources)
            base.append(before)
            choices = [original,None,None,None,None]
            for a,strict in enumerate((True,False)):
                (world,bound,_),endpoint_options = public.propose(row,links,strict)
                (new,_,edits),venue_options = propagate(row,bound,active)
                score = public.values(row,world,sources)
                revised = public.values(row,new,sources)
                if revised[1]!=score[1]:
                    raise ValueError('Venue updates changed an endpoint source')
                effects[a] += score-before
                effects[a+2] += revised-before
                endpoint_oracle = np.asarray([public.values(row,p,sources)-before for p,_,_ in endpoint_options])
                venue_oracle = []
                # The diagnostic includes all propagated versions of every endpoint candidate.
                for _,candidate,_ in endpoint_options:
                    _,joint = propagate(row,candidate,active)
                    venue_oracle.extend(public.values(row,p,sources)-before for p,_,_ in joint)
                opportunity[a] += endpoint_oracle.max(axis=0)
                opportunity[a+2] += np.max(venue_oracle,axis=0)
                commits[a] += row.weight*len(edits)
                choices[a+1],choices[a+3] = world,new
            if row.clean is not None:
                if clean is not None:
                    raise ValueError('More than one class carries the clean read')
                clean = [mistakes(row,w) for w in choices]
                venue_errors = remaining_venues(row,choices[3],prefix,receipt['fields'],active)
        if clean is None:
            raise ValueError('A frame is missing its clean read class')
        results.append({'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'read':paid,
                        'links':links,'active':active,'original':np.sum(base,axis=0).tolist(),
                        'changes':effects.tolist(),'oracle':opportunity.tolist(),'venue_commits':commits.tolist(),
                        'clean_slot_errors':clean,'remaining_venues':venue_errors})
    return results


def run(paths):
    matched = json.loads(paths.baseline.read_bytes())
    if matched['reference']!=sha(paths.reference) or matched['implementation']!=sha(public.__file__):
        raise ValueError('Use the archived public-binding control and its recorded reads')
    receipt = joblib.load(paths.reference)
    known = {r['key']:r for r in receipt['rows']['val']}
    raw = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    records = evaluate(join.compile_rows(paths),raw,known)
    archive = {tuple(r['key']):r for r in matched['records']}
    if len(records)!=len(archive) or {r['key'] for r in records}!=archive.keys():
        raise ValueError('The matched development frames have changed')
    for r in records:
        ref = archive[r['key']]
        if (r['changes'][:2]!=ref['changes'] or r['oracle'][:2]!=ref['oracle'] or r['original']!=ref['original']
                or list(r['read'])!=ref['read'] or r['section']!=ref['section'] or r['endpoints']!=ref['endpoints']):
            raise ValueError(f'The endpoint-only control changed in {r["key"]}')
    atomic_json(paths.output,{'arms':ARMS,'records':records,'baseline':sha(paths.baseline),'reference':sha(paths.reference),
                              'implementation':sha(__file__)})
    print('verified matched endpoint controls for',len(records),'development frames',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
