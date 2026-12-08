"""Separate insufficient information in reply fields from an inaccurate fitted association."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from experiments.io import atomic_json, sha
from . import benchmark_frames_reply_evidence as study

model,run,prev,root=study.model,study.run,study.prev,study.ROOT
upper=study.projection.max_margin


def main():
    parser=ArgumentParser(description=__doc__)
    for key in ('inputs','weights','archive','cache'):
        parser.add_argument('--'+key,required=True,type=Path)
    args=parser.parse_args();roster=run.ranking.check_inputs(args)
    h,*_=prev.audit.training.inputs(args);vocab={s:set(v) for s,v in h[0][-1].items()}
    ref={(tuple(r['key']),r['i']):{s:r[s] for s in ('p','start')} for r in prev.read(run.ranking.ROOT/'public-priors.json')}
    choices=prev.read(root/'choices.json'); heads=joblib.load(root/'heads.joblib')
    previous=prev.read(root/'verification.json')
    counts=Counter();rows=[]
    for rec,r,key in zip(prev.audit.records(args.inputs),choices,roster,strict=True):
        frame=rec[0];pub,past,turn=frame.original[0];head=r['head'];ids=frame.original[2][1][2]
        assert list(pub.key)==r['key']==key
        starts=frame.original[2][2][True][1]
        _,gold=prev.base.run.base.prev.native.target(turn,pub)
        pool=model.questions(frame,rec[3])
        wrong=[i for i,(c,y,l) in enumerate(zip(starts,gold,pub.links,strict=True)) if l.action in model.ACTIONS and y and c!=y]
        if not wrong:continue
        evidence={i:[] for i in wrong}
        for q,question in pool.items():
            alphabet=vocab.get(q[1],{()});raw=prev.base.run.base.prev.native.read_log(past,q)
            z=question.column(raw);nu=sum(question.column(v)==z for v in alphabet)/len(alphabet)
            probes,_=model.probe(rec,question,ref,heads[head],alphabet)
            for i in wrong:
                c,y=ids.index(starts[i]),ids.index(gold[i])
                p=np.array(ref[pub.key,i]['p']);prior=p[y]-p[c]
                x,_=model.design(rec,question,i);mass=softmax(x@heads[head][0])[z]
                best=upper(p,p,mass,nu,y,c)
                b=probes[i];post=b.posterior[z]
                top=int(post.argmax())==y
                if top:
                    assert best is not None and best+1e-9>=post[y]-post[c]
                evidence[i].append(dict(q=q,prior_eligible=bool(prior<=.25),
                    max_margin=best,gap=float(post[y]-post[c]),top=top,licensed=bool(b.delta[z]>.25 and b.predicted[z]==gold[i])))
        for i in wrong:
            es=evidence[i];feasible=[e for e in es if e['prior_eligible']]
            cap=[e for e in feasible if e['max_margin'] is not None and e['max_margin']>.25+1e-10]
            top=[e for e in feasible if e['top']]
            licensed=[e for e in feasible if e['licensed']]
            q=tuple(r['q'])
            counts.update(wrong=1,public_candidate=bool(es),prior_eligible_at_candidate=bool(feasible),
                          coupling_could_cross=bool(cap),chosen_coupling_could_cross=any(e['q']==q for e in cap),
                          learned_top=bool(top),learned_top_below_margin=bool(top) and not licensed,licensed=bool(licensed))
            rows.append(dict(key=pub.key,position=i,action=pub.links[i].action,addresses=len(es),
                             cap=len(cap),best_feasible_gap=max((e['max_margin'] for e in feasible if e['max_margin'] is not None),default=None),
                             learned_top=len(top),best_learned_gap=max((e['gap'] for e in feasible),default=None),
                             licensed=len(licensed)))
    assert counts['wrong']==sum(a['wrong'] for a in previous['by_action'].values())
    assert counts['licensed']==sum(a['some_address_correct_proposal'] for a in previous['by_action'].values())
    atomic_json(root/'capacity-cases.json',rows)
    atomic_json(root/'capacity.json',dict(code=sha(__file__),rows=sha(root/'capacity-cases.json'),checks=sha(root/'verification.json'),
                counts=counts,scope='Existential wrong-reference bound under fixed source prior, fixed learned clean bin masses, 25% replacement, and legal act-evidence read menu. One response at a time; existence separately per true label and query is optimistic. A crossing requires top rank and greater than 0.25 lead over the original source.'))
    print('Verified reply response information bounds',counts,flush=True)


if __name__=='__main__':
    main()
