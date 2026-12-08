"""Recover venue names from the latest legal public field without a route dependency."""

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
from . import benchmark_edit_closure_public_bindings as public
from . import benchmark_edit_closure_read_value as old
from . import benchmark_edit_closure_venue_propagation as propagation
from .edit_closure_entities import canonical
from .edit_closure_open_spans import visible_prefix
from .edit_closure_venue_evidence import VenueEvidence


RULES = tuple(product((.45,.65,.80),(.05,.20)))
PARENTS = ('same_plus_venue','route_plus_venue')
LIMIT = 3


def candidates(prefix,turn,fields,paid,names,probabilities):
    """Use the exact spelling in the latest eligible public text in each domain."""
    visible = {stamp:canonical(text) for stamp,_,text in prefix if stamp<turn}
    found = []
    for d,prob in enumerate(probabilities):
        latest = max((t for domain,t in fields if domain==d and t in visible),default=-1)
        field = d,latest
        by_name = dict(zip(names,map(float,prob),strict=True))
        if latest<0 or field==paid:
            found.append((by_name,()))
            continue
        text = visible[latest]
        local = []
        for name,p in by_name.items():
            if not name or not witness.contains(text,name):
                continue
            start = (' '+text+' ').find(' '+name+' ')
            if witness.NEGATED.search(text[max(0,start-45):start]):
                continue
            local.append((field,name,p))
        found.append((by_name,tuple(sorted(local,key=lambda x:(-x[2],x[1]))[:LIMIT])))
    return tuple(found)


def variants(row,base,public_names):
    """Enumerate bounded, closed alternatives for unchanged endpoint plans."""
    previous = public.output_function(base,row)
    pools = []
    for d,(names,available) in enumerate(public_names):
        options = [(base[d],None)]
        if previous[d] is not None:
            for field,name,p in available:
                if name==previous[d] or field==row.field:
                    continue
                competitor = max((s for text,s in names.items() if text!=name),default=0.)
                options.append(((field,name),(p,p-competitor)))
        pools.append(options)
    closed = []
    for choice in product(*pools):
        venues,margins = zip(*choice,strict=True)
        state = public.closed(row,(*venues,*base[3:]))
        if state is not None:
            closed.append((state,tuple(p for p in margins if p is not None)))
    return closed


def select(options,rule):
    confidence,margin = rule
    accepted = [(world,proof) for world,proof in options if all(p>=confidence and gap>=margin for p,gap in proof)]
    return max(accepted,key=lambda v:(len(v[1]),sum(p for p,_ in v[1])))


def evaluate(rows,contexts,receipts,extractor,heads):
    result = []
    for frame,sources in rows:
        key,turn = frame.key
        receipt = receipts[frame.key]
        paid = receipt['fields'][receipt['controls']['frozen']]
        prefix = visible_prefix(contexts[key],turn)
        links = public.links(prefix,turn,receipt['fields'],paid)
        active = propagation.active_links(prefix,turn,receipt['fields'],links)
        names,features = extractor.features(prefix)
        probabilities = [head.predict_proba(features)[:,1] for head in heads]
        available = candidates(prefix,turn,receipt['fields'],paid,names,probabilities)
        original = []
        parents = np.zeros((2,2))
        changes = np.zeros((2,len(RULES),2))
        upper = np.zeros(2)
        commits = np.zeros((2,len(RULES)))
        failure = None
        for row in frame.scenarios:
            if row.field!=paid or paid[1]>=turn:
                raise ValueError('A patch accessed an unexpected read address')
            initial = public.closed(row,tuple(p[0] for p in row.pools))
            reference = public.values(row,initial,sources)
            original.append(reference)
            for p,same in enumerate((True,False)):
                (_,bound,_),_ = public.propose(row,links,same)
                (baseline,base,_),_ = propagation.propagate(row,bound,active)
                expected = public.values(row,baseline,sources)
                parents[p] += expected-reference
                proposals = variants(row,base,available)
                upper[p] += max(public.values(row,world,sources)[0]-expected[0] for world,_ in proposals)
                for i,setting in enumerate(RULES):
                    chosen,proof = select(proposals,setting)
                    observed = public.values(row,chosen,sources)
                    if observed[1]!=expected[1] or chosen.plan[3:]!=baseline.plan[3:] or chosen.answer[3:]!=baseline.answer[3:]:
                        raise ValueError('Independent venue patch changed a route endpoint')
                    changes[p,i] += observed-expected
                    commits[p,i] += row.weight*len(proof)
                if row.clean is not None and p==0:
                    failure = propagation.mistakes(row,baseline)
        result.append({'key':frame.key,'section':frame.section,'endpoints':frame.endpoints,'read':paid,
                       'original':np.sum(original,axis=0).tolist(),'parent_changes':parents.tolist(),
                       'incremental':changes.tolist(),'oracle_incremental_exact':upper.tolist(),
                       'commits':commits.tolist(),'public_choices':[row[1] for row in available],
                       'parent_clean_errors':failure})
    return result


def run(paths):
    base = json.loads(paths.baseline.read_bytes())
    if base['implementation']!=sha(propagation.__file__) or base['reference']!=sha(paths.reference):
        raise ValueError('Use the recorded venue-propagation controls')
    parser,*_ = expanded.models(paths.artifact)
    model = joblib.load(paths.venues)
    if model['receipt']['checkpoint']!=parser['weight_sha'] or model['receipt']['span_model']!=sha(paths.spans):
        raise ValueError('Use the frozen public venue rankers')
    extractor = VenueEvidence(parser['routes']['places'],parser['routes']['vocab'])
    val = {x['key']:x for x in joblib.load(paths.reference)['rows']['val']}
    contexts = {d['dialogue_id']:d for d in (*old.read_split(paths.data,'val')[0],*old.masked_development(paths.data)[0])}
    records = evaluate(join.compile_rows(paths),contexts,val,extractor,model['models'])
    archive = {tuple(r['key']):r for r in base['records']}
    if len(records)!=len(archive) or {r['key'] for r in records}!=archive.keys():
        raise ValueError('The matched frame set has changed')
    for r in records:
        saved = archive[r['key']]
        if (r['parent_changes']!=saved['changes'][2:] or r['original']!=saved['original']
                or list(r['read'])!=saved['read'] or list(r['parent_clean_errors'])!=saved['clean_slot_errors'][3]):
            raise ValueError(f'The existing decisions changed for {r["key"]}')
    atomic_json(paths.output,{'rules':RULES,'parents':PARENTS,'records':records,'baseline':sha(paths.baseline),
                             'reference':sha(paths.reference),'venue_model':sha(paths.venues),'implementation':sha(__file__)})
    print('completed independent venue binding on',len(records),'matched development frames',flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','baseline','output'):
        cli.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
