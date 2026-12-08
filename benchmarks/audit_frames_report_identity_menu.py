"""Exact reachable source lift over a frozen read policy and pre-read address choices."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_frames_report_identity as identity
from . import fit_frames_agreement_address as route

audit, base, snapshot = identity.audit, identity.base, identity.binary.snapshot


def proposals(frame,q,local,imputer,coef,alphabet):
    pub = frame.original[0][0]
    ids, starts = list(frame.original[2][1][2]), frame.original[2][2][True][1]
    field = identity.field_values(pub,q,local,imputer,alphabet)
    items = []
    expected = 0.
    for x,p,start in zip(identity.source_design(frame,q,local,field),frame.ordering[1],starts,strict=True):
        law = identity.pair.predict(x,field.background,coef)
        joint = p * (.75*law+.25*field.noise).T
        mass = joint.sum(axis=1)
        post = joint/mass[:,None]
        col = ids.index(start)
        win = np.argmax(post,axis=1)
        gap = post[np.arange(len(mass)),win]-post[:,col]
        allowed = (win!=0)&(win!=col)&(gap>.25)&(p[win]-p[col]<=.25)
        expected += float(mass @ np.where(allowed,post[np.arange(len(mass)),win]-(post[:,col] if start else 0),0))
        items.append(identity.binary.Probe(field,ids,post,np.array(ids)[np.where(allowed,win,col)],np.where(allowed,gap,0)))
    return field,items,expected


def revision(frame,q,local,sensors,field,items,heads,imputer,reader,state_head,alphabet):
    pub,past,turn = frame.original[0]
    real = base.run.base.prev.native.read_log(past,q)
    gold = base.run.base.prev.native.target(turn,pub)
    k = field.column(real)
    start = frame.original[2][2][True][1]
    factual = sum(int(b.delta[k]>.25 and y and b.predicted[k]==y and prev!=y)
                  for b,y,prev in zip(items,gold[1],start,strict=True))
    active = np.any([b.delta>.25 for b in items],axis=0)
    if not active.any():
        return Fraction(0),0,0,factual
    values = [v for v in sorted(alphabet|{real}) if active[field.column(v)]]
    if not values:
        return Fraction(0),0,0,factual
    fresh,_ = snapshot.mem.new_frame(frame,q,local,imputer,heads)
    (pub,_,_),_,prep,*_ = fresh.original
    compiled = base.ENGINE.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],
                                       .30,trip=True,prepared=prep,address=q)
    embed = heads[0][3].pca.transform(pub.embedding[None,:])[0,:8]
    clean,total = 0,0
    for v in values:
        raw,_ = base.exp.amend(pub,q,v,compiled[2](v),prep,fresh.ordering[1],sensors,heads)
        old = identity.binary.decoded(pub,q,v,raw,fresh,heads,reader,embed,state_head)['candidate'][1]
        for i,b in enumerate(items):
            if b.delta[field.column(v)]>.25:
                raw = base.replace_switch(pub,q,v,prep,raw,b,i,heads)
        new = identity.binary.decoded(pub,q,v,raw,fresh,heads,reader,embed,state_head)['candidate'][1]
        d = sum(int(y==b)-int(y==a) for y,a,b in zip(gold[1],old,new,strict=True) if y)
        clean += int(v==real)*d
        total += int(v in alphabet)*d
    return (3*clean+Fraction(total,len(alphabet)))/4,len(values),int(active[k]),factual


def expected(row,arm,metric):
    factual,uniform = row['counts']['full'][arm]
    return (3*factual[metric]+Fraction(uniform[metric],row['alphabet']))/4


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ('archive','cache','weights','inputs'):
        parser.add_argument('--'+key,required=True,type=Path)
    args = parser.parse_args()
    root = identity.ROOT
    read = lambda path:json.loads(path.read_text())
    lock = read(root/'protocol.json')
    sc = read(root/'scores.json')
    assert sc['runner']==sha(identity.__file__) and sc['heads']==sha(root/'heads.joblib') and sc['rows']==sha(root/'rows.json')
    prior = read(identity.PARENT/'protocol.json')
    assert (sha(args.inputs),sha(args.archive),sha(args.cache/'dstc9-250.npz'))==(prior['inputs'],prior['archive'],prior['reader'])
    atomic_json(root/'menu-protocol.json',dict(runner=sha(__file__),identity=sc['runner'],heads=sc['heads'],
        scope='Original fitting rotations only, OOF new report channel. Ground truth for other addresses used only for retrospective ceilings.',
        policy='Before observing any report choose largest expected marginal sum of new threshold-licensed source gains if it exceeds anchor expectation by .30; otherwise preserve anchor. Every arm must read that address once.',
        oracle='Per frame maximize expected complete decoder source hits before noise over entire legal menu. Compare to current anchor, and quantify incremental options that rely on new report model.',
        thresholds=lock['thresholds'],family=lock['family'],bootstrap_draws=500000))
    heads,split,reader,_,imputer = audit.training.inputs(args)
    estim = audit.fit_memory(args.inputs,split['roster']['rank_fit'])
    coeff = joblib.load(root/'heads.joblib')
    state_head = joblib.load(base.old.PARENT/'snapshot-head.joblib')
    native = joblib.load(snapshot.mem.PARENT/'field-and-control.joblib')[0]
    vocab = {s:set(vals) for s,vals in heads[0][-1].items()}
    counts = Counter()
    summaries,chosen_scores = [],{}
    parents = read(identity.PARENT/'rows.json')
    at_anchor = read(root/'rows.json')
    for record,old,cur in zip(audit.records(args.inputs),parents,at_anchor,strict=True):
        frame,anchor,_,local = record
        pub,past,turn = frame.original[0]
        assert pub.key==tuple(cur['key'])==tuple(old['key'])
        if not pub.links:
            continue
        k = cur['fold']
        sensors = base.exp.field.channels(native,frame.menu,heads[0][-1])
        legacy = route.public_options(frame,anchor,sensors)
        pred,net,delta = {},{},{}
        fruitful = 0
        for q in pub.menu:
            alphabet = vocab.get(q[1],{()})
            field,items,pred[q] = proposals(frame,q,local,estim[k],coeff[k],alphabet)
            old_net = route.net(frame,q,local,sensors.get(q,()),heads,imputer) if legacy[q]['can_change'] else Fraction(0)
            correction,affected,clean,correct = revision(frame,q,local,sensors.get(q,()),field,items,heads,imputer,reader,state_head,alphabet)
            delta[q] = correction
            net[q] = old_net+correction
            counts.update(addresses=1, reachable_addresses=int(affected>0), factual_gate_addresses=clean,
                          factual_correct_proposal_addresses=int(correct>0), positive_new_addresses=int(correction>0),
                          negative_new_addresses=int(correction<0), changed_branches=affected)
            fruitful += int(correct>0)
        assert net[anchor]==expected(cur,'candidate',1)-expected(cur,'fixed_plan',1)
        qstar = max(pub.menu,key=pred.get)
        chosen = qstar if pred[qstar]-pred[anchor]>.30 else anchor
        if chosen!=anchor:
            rec = frame,chosen,sensors.get(chosen,()),local
            baseline = audit.score(*rec,heads,imputer,reader,state_head,estim[k])
            revised = identity.replay(rec,baseline,heads,imputer,reader,state_head,estim[k],coeff[k],vocab)
            assert net[chosen]==expected(revised,'candidate',1)-expected(revised,'fixed_plan',1)
            chosen_scores[pub.key] = revised
        best = max(net.values())
        summaries.append(dict(key=pub.key,fold=k,anchor=anchor,chosen=chosen,max_forecast=max(pred.values())-pred[anchor],
                addresses=len(pub.menu),anchor_net=str(net[anchor]),chosen_delta=str(net[chosen]-net[anchor]),
                oracle_gain=str(best-net[anchor]),best_vs_old_oracle=str(best-max(net[q]-delta[q] for q in net)),
                factual_correct_available=bool(fruitful), max_new_gain=str(max(delta.values()))))
        if len(summaries)%300==0:
            print('Completed menus',len(summaries),flush=True)
    atomic_json(root/'menu.json',dict(rows=summaries,counts=counts,
        changed_scores=list(chosen_scores.values()),fit_scores=sha(root/'scores.json')))
    controls = [*audit.ARMS[1:],'previous_at_anchor']
    values,units = [],[]
    for old,cur in zip(parents,at_anchor,strict=True):
        r = chosen_scores.get(tuple(cur['key']),cur)
        scores = [[float(expected(r,a,j)) for j in range(2)] for a in audit.ARMS]
        b = old['branches']['candidate']
        scores.append([.75*x+.25*y/old['alphabet'] for x,y in zip(b['actual'],b['uniform'],strict=True)])
        values.append(scores)
        units.append(dict(key=[(r['key'][0],)],endpoints=r['labels']))
    comparison = audit.stats.comparisons(units,np.asarray(values),dict(metrics=['state','copy_source'],controls=controls),lock['family'])
    atomic_json(root/'menu-scores.json',dict(comparisons=comparison,changed=len(chosen_scores),menu=sha(root/'menu.json')))
    print('Scored',len(summaries),'menus',dict(counts),flush=True)


if __name__=='__main__':
    main()
