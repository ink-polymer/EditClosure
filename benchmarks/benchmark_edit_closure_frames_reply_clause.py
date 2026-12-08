"""Freeze clause-based source evidence and fit its router on actual source corrections."""
from collections import Counter,defaultdict
from dataclasses import dataclass

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_direct_evidence as direct
from . import edit_closure_frames_reply_clause as model

base,run,mem,exp=direct.prev,direct.run,direct.mem,direct.exp
PARENT=base.PARENT.parent/'edit_closure_frames_direct_evidence_20261206'
FAMILY=direct.FAMILY+128


def ordinary(pub):
    return [i for i,l in enumerate(pub.links) if l.action not in ('switch_frame','request_compare')]


def public_design(frame,local,turns,imp,h,forms):
    pub=frame.original[0][0]
    positions=ordinary(pub)
    if not positions:
        return {}
    prev=next((t for t in reversed(turns[:pub.key[1]]) if t['author']=='wizard'),None)
    schema={s for _,s in pub.menu}
    packets=model.clauses(prev,schema,h[0][0].alias,forms)
    summary=model.fields(pub,packets,local,imp,h[0][-1])
    ids=list(frame.original[2][1][2])
    locks=frame.original[2][2][True][1]
    return {i:model.design(pub,i,ids,frame.ordering[1][i],locks[i],packets,summary) for i in positions}


@dataclass
class Example:
    pub: object
    past: object
    anchor: tuple
    designs: dict
    labels: tuple
    part: int


def addresses(pub, designs, head, anchor):
    distributions={i:model.probes(d,head) for i,d in designs.items()}
    within={q:{} for q in pub.menu}
    for i,(_,opts) in distributions.items():
        for q,b in opts.items():
            within[q][i]=b
    values={q:sum(b.value for b in bs.values()) for q,bs in within.items()}
    eligible={q:any(b.design['can_change'] for b in bs.values()) for q,bs in within.items()}
    rows={}
    for q,bs in within.items():
        rows[q]={'field':q[1],'value':values[q], 'advantage':values[q]-values[anchor],'anchor_value':values[anchor],
            'can_change':eligible[q],'anchor_can_change':eligible[anchor],'same_field':q[1]==anchor[1],
            'same_offer':q[0]==anchor[0],'history_age':1/(1+pub.key[1]-pub.created[q[0]]),
            'max_distance':max((b.design['distance'] for b in bs.values()),default=0.),
            'tests_incumbent':any(d.start==q[0] for d in designs.values()),'n_links':len(designs),
            **{'act/'+d.action:True for d in designs.values()}}
    return distributions, within,rows


def score_actions(e,within):
    net={}
    for q,bs in within.items():
        value=0.
        if any(b.design['can_change'] for b in bs.values()):
            factual=run.base.prev.native.read_log(e.past,q)
            for i,b in bs.items():
                y=e.labels[i]
                if y:
                    pred=(b.predicted==y).astype(float)
                    value+=.75*pred[b.field.column(factual)]+.25*b.field.noise @ pred-int(e.designs[i].start==y)
        net[q]=float(value)
    return net


def learn(items,corpus,h,imp,forms):
    instances=[]
    groups=[[],[],[]]
    for frame,q,_,local in items('rank_fit'):
        pub,past,turn=frame.original[0]
        ds=public_design(frame,local,corpus[pub.key[0]]['turns'],imp,h,forms)
        if not ds: continue
        truth=run.base.prev.native.target(turn,pub)[1]
        part=run.partition(pub.key[0])
        # A mixed frame shares the single training draw with the switch source head.
        sample=q
        if any(l.action=='switch_frame' for l in pub.links):
            fresh,_=mem.new_frame(frame,q,local,imp,h)
            case=base.prepare(frame,fresh,local,imp,h,exp.field.lexicon(h[0][-1]))
            sample=base.training_address(case)
        fact=run.base.prev.native.read_log(past,sample)
        alphabet=sorted(set(h[0][-1].get(sample[1],((),))))
        noisy=alphabet[exp.seed(('reply-clause',pub.key))%len(alphabet)]
        for i,d in ds.items():
            for obs,v,w in ((None,None,.5),(sample,fact,.375),(sample,noisy,.125)):
                groups[part].append((d,obs,v,truth[i],w/len(ds)))
        instances.append(Example(pub,past,q,ds,truth,part))
    return instances,groups


def support(e,i):
    d=e.designs[i]
    y=e.labels[i]
    if not y: return {}
    start=d.start
    by_frame=defaultdict(set)
    for s,(field,history,_) in d.fields.items():
        for f in history:
            value=run.base.prev.native.read_log(e.past,(f,s))
            for j,pat in enumerate(field.patterns):
                if not pat.isdisjoint(value):
                    by_frame[f].add((j,s))
    real=by_frame[y]-by_frame[start]
    distractors=set().union(*(v-by_frame[start] for f,v in list(by_frame.items()) if f not in (y,start)))
    return {'wrong_start':start!=y,'separated':bool(real),'unique_witness':bool(real-distractors),
            'correct_start_false_witness':start==y and bool(distractors)}


def main():
    args=base.arguments()
    h,split,_,items=mem.environment(args)
    corpus,*_=run.base.prev.inputs(args)
    imp,matched=joblib.load(base.snap.PARENT/'imputer-and-control.joblib')
    forms=joblib.load(run.plans.UPSTREAM/'value-form-heads.joblib')[0]
    h=matched,*h[1:]
    examples,groups=learn(items,corpus,h,imp,forms)
    print('Collected',len(examples),'frames',flush=True)
    rows,records=[],[]
    for k in range(3):
        head=model.fit([r for j,g in enumerate(groups) if j!=k for r in g])
        for e in examples:
            if e.part!=k: continue
            laws,within,x=addresses(e.pub,e.designs,head,e.anchor)
            net=score_actions(e,within)
            # Preserve the existing read schedule when another specialized action shares this frame.
            mixed=len(e.designs)!=len(e.pub.links)
            if not mixed:
                rows.append((k,e.pub.key,e.anchor,x,net))
            details=[]
            for i,d in e.designs.items():
                y=e.labels[i]
                p,opts=laws[i]
                ba=opts.get(e.anchor)
                actual=run.base.prev.native.read_log(e.past,e.anchor) if ba and ba.design['can_change'] else ()
                details.append({'action':d.action,'y':y,'start':d.start,'public_map':d.ids[p.argmax()],
                    'source_p':float(p[d.ids.index(y)]),'factual_at_anchor':int(ba.predicted[ba.field.column(actual)]) if ba and ba.design['can_change'] else d.start,
                    'n_clauses':len(d.packets)-1, **support(e,i)})
            best=max(net.values()) if not mixed else net[e.anchor]
            records.append({'key':e.pub.key,'fold':k,'anchor':e.anchor,'mixed':mixed,'refs':details,
               'n_addresses':len(x),'old_net':net[e.anchor],'best_net':best,'worst_net':min(net.values()),
               'above':sum(v>net[e.anchor]+1e-12 for v in net.values()),'below':sum(v<net[e.anchor]-1e-12 for v in net.values()),
               'chosen':e.anchor,'chosen_net':net[e.anchor],'forecast':0.})
    keyed={tuple(r['key']):r for r in records}
    for k in range(3):
        selector=base.fit_route([r for r in rows if r[0]!=k])
        for part,key,q,x,net in rows:
            if part==k:
                picked,y=base.choose(selector,x,q)
                keyed[key].update({'chosen':picked,'chosen_net':net[picked],'forecast':y})
    heads=model.fit([r for g in groups for r in g]),base.fit_route(rows)
    changes=0
    for e in examples:
        if len(e.designs)==len(e.pub.links):
            x=addresses(e.pub,e.designs,heads[0],e.anchor)[2]
            changes+=base.choose(heads[1],x,e.anchor)[0]!=e.anchor
    f=args.output/'reply-and-router.joblib'
    with atomic_binary(f,replace=False) as out:
        joblib.dump(heads,out,compress=3)
    atomic_json(args.output/'training.json',records)
    audit={'frames':len(examples),'dialogues':len({e.pub.key[0] for e in examples}),
          'links':sum(len(e.designs) for e in examples),'fit_route_changes':int(changes),
          'oof_changes':sum(r['anchor']!=r['chosen'] for r in records),
          'oracle_gain':sum(r['best_net']-r['old_net'] for r in records),'chosen_route_gain':sum(r['chosen_net']-r['old_net'] for r in records),
          'chosen_net_from_locked':sum(r['chosen_net'] for r in records),'max_forecast':max(r['forecast'] for r in records)}
    assert {e.pub.key[0] for e in examples} <= set(split['dialogues']['rank_fit'])
    atomic_json(args.output/'freeze.json',{'training':audit,'model':sha(model.__file__),'heads':sha(f),'runner':sha(__file__),
        'fit_file':sha(args.output/'training.json'),'parent':sha(PARENT/'freeze.json'),'family':FAMILY,
        'source_margin':.25,'address_margin':.30,'state_margin':.02,'replacement':.25,'budget':1})
    print(audit,flush=True)


if __name__=='__main__':
    main()
