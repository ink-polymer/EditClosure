"""Build closed route bindings from visible history without reading their stored values."""

import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_witness as witness
from . import benchmark_edit_closure_open_update as expanded
from . import benchmark_edit_closure_read_value as old
from . import benchmark_edit_closure_route_witness as route
from .benchmark_edit_closure_replan import source_signature
from .benchmark_edit_closure_state_correction import class_success
from .edit_closure_entities import canonical
from .edit_closure_entity_belief import World
from .edit_closure_open_spans import visible_prefix
from .edit_closure_recombination import EMPTY


ARMS = ('same_value','route_value')


def links(prefix,turn,fields,paid):
    """Find an exact directed name at a legal historical field timestamp."""
    found = route.request(prefix,turn)
    if found is None:
        return (None,None)
    requested,names = found
    visible = {stamp:canonical(text) for stamp,_,text in prefix if stamp<=requested}
    matches = []
    for name,other in (names,names[::-1]):
        named = [(d,t) for d,t in fields if t<turn and t in visible and witness.contains(visible[t],name)]
        # The other endpoint in the same line makes the field's associated name ambiguous.
        available = [h for h in named if h!=paid and not witness.contains(visible[h[1]],other)]
        if len({h[0] for h in named})==1 and available:
            matches.append((max(available,key=lambda h:h[1]),name))
        else:
            matches.append(None)
    return tuple(matches)


def closed(row,bindings):
    state = EMPTY
    for atom,value in bindings:
        state = state.append(atom,value,0.)
        if state is None:
            return None
    world = World(state.answer,state.assignments,state.plan,1.)
    return expanded.with_response(world,row.field,row.response)


def output_function(bindings,row):
    return tuple(None if (atom,name)==(row.field,row.response) else name for atom,name in bindings)


def propose(row,pairs,keep_values):
    before = tuple(pool[0] for pool in row.pools)
    frozen = output_function(before,row)
    choices = []
    for i,(old,pair) in enumerate(zip(before[3:],pairs,strict=True),3):
        # A visible name cannot override the one actual read for the same address.
        allowed = pair is not None and pair[0]!=row.field and pair!=old
        if allowed and (not keep_values or frozen[i]==pair[1]):
            choices.append((old,pair))
        else:
            choices.append((old,))
    proposals = []
    for endpoints in product(*choices):
        bindings = (*before[:3],*endpoints)
        world = closed(row,bindings)
        if world is None:
            continue
        if keep_values and output_function(bindings,row)!=frozen:
            raise ValueError('Source-only binding changed an output function')
        edits = tuple(i for i,(a,b) in enumerate(zip(before,bindings,strict=True)) if a!=b)
        proposals.append((world,bindings,edits))
    # Stable ordering favors retaining more witnessed edits. Conflicts with a frozen slot preserve it.
    return max(proposals,key=lambda p:len(p[2])),proposals


def values(row,world,sources):
    correct = class_success(world,row.field,row.reference,row.alternatives,row.clean,row.alphabet)
    copy = row.weight*sum(a==b and b>=0 for a,b in zip(source_signature(world),sources,strict=True))
    return np.array((correct,copy))


def evaluate(rows,contexts,receipts):
    results = []
    for frame,sources in rows:
        key,turn = frame.key
        receipt = receipts[frame.key]
        paid = receipt['fields'][receipt['controls']['frozen']]
        prefix = visible_prefix(contexts[key],turn)
        grounding = links(prefix,turn,receipt['fields'],paid)
        totals = []
        outcomes = np.zeros((len(ARMS),2))
        oracle = np.zeros_like(outcomes)
        used = np.zeros_like(outcomes)
        for case in frame.scenarios:
            if case.field!=paid or paid[1]>=turn:
                raise ValueError('A proposal used a different or future read')
            root = tuple(pool[0] for pool in case.pools)
            score = values(case,closed(case,root),sources)
            totals.append(score)
            for a,strict in enumerate((True,False)):
                (world,bindings,edits),candidates = propose(case,grounding,strict)
                delta = np.asarray([values(case,p,sources)-score for p,_,_ in candidates])
                effect = values(case,world,sources)-score
                if strict and (abs(effect[0])>1e-12 or np.any(np.abs(delta[:,0])>1e-12)):
                    raise ValueError('Source-only proposal changed the exact-state reward')
                outcomes[a] += effect
                oracle[a] += delta.max(axis=0)
                used[a] += case.weight*np.array((len(edits),sum(bindings[i] not in case.pools[i] for i in edits)))
        base = np.sum(totals,axis=0)
        np.testing.assert_allclose(base,receipt['returns'][receipt['controls']['frozen'],0],rtol=0.,atol=1e-12)
        results.append({'key':frame.key,'section':frame.section,'read':paid,'original':base.tolist(),
                        'endpoints':frame.endpoints,'links':grounding,'changes':outcomes.tolist(),
                        'oracle':oracle.tolist(),'changes_used':used.tolist()})
    return results


def run(paths):
    previous = json.loads(paths.baseline.read_bytes())
    if previous['reference']!=sha(paths.reference) or previous['implementation']!=sha(route.__file__):
        raise ValueError('Use the audited matched development reference')
    data = joblib.load(paths.reference)
    receipts = {r['key']:r for r in data['rows']['val']}
    contexts = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    records = evaluate(join.compile_rows(paths),contexts,receipts)
    archive = {tuple(r['key']):r for r in previous['records']}
    if len(records)!=len(archive) or {r['key'] for r in records}!=archive.keys():
        raise ValueError('Development controls do not share the same frame set')
    for r in records:
        expected = archive[r['key']]
        if list(r['read'])!=expected['read'] or r['original']!=expected['original'] or r['endpoints']!=expected['endpoints']:
            raise ValueError(f'The frozen baseline changed in {r["key"]}')
    atomic_json(paths.output,{'records':records,'arms':ARMS,'reference':sha(paths.reference),'baseline':sha(paths.baseline),
                              'implementation':sha(__file__)})
    print('completed public binding evaluation on',len(records),'matched development frames',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
