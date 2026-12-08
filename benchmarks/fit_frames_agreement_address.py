"""Cross-fit a full-menu router on actual post-gate net source corrections."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import json

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_public_agreement as model

audit, base, snapshot = model.audit, model.base, model.snapshot


def public_options(frame, anchor, sensors):
    pub = frame.original[0][0]
    ids, start = list(frame.original[2][1][2]), frame.original[2][2][True][1]
    native_q, pending = frame.original[1],frame.original[2][-1]
    rows = {}
    for q in pub.menu:
        probes = sensors.get(q, ())
        prior_value = 0.
        largest = 0.
        active_links = set()
        for s in probes:
            i = s.test.link
            p = frame.ordering[1][i]
            col = ids.index(q[0])
            phit = p[col]*s.hit_source+(1-p[col])*s.miss_source
            for hit,mass in ((False,1-phit),(True,phit)):
                after = base.exp.field.posterior(p,col,s.factor(hit))
                _, gain = base.exp.field.move(p,after,ids.index(start[i]))
                if gain > .25:
                    active_links.add(i)
                    largest = max(largest,gain)
                    prior_value = max(prior_value,mass*gain)
        has_legacy = q==native_q and any(a.address==q for a in pending)
        rows[q] = dict(value=prior_value, can_change=bool(active_links or has_legacy),
                       max_margin=largest, active_links=len(active_links), legacy=has_legacy,
                       probes=len(probes), links=len(start), field=q[1], same_owner=q[0]==anchor[0],
                       same_slot=q[1]==anchor[1], incumbent_owner=q[0] in start,
                       pure_switch=base.ENGINE.switch.pure_switch(pub))
    for row in rows.values():
        row.update(advantage=row['value']-rows[anchor]['value'],anchor_can_change=rows[anchor]['can_change'])
    return rows


def net(frame,q,local,sensors,heads,imputer, *, exhaustive=False):
    fresh,_ = snapshot.mem.new_frame(frame,q,local,imputer,heads)
    (pub,past,turn),_,prep,*_ = fresh.original
    clean = base.run.base.prev.native.read_log(past,q)
    truth = base.run.base.prev.native.target(turn,pub)[1]
    start = prep[2][True][1]
    def delta(refs):
        return sum(int(y==b)-int(y==a) for y,a,b in zip(truth,start,refs,strict=True) if y)
    compiled = base.ENGINE.compile_one(pub,heads[0],heads[1],heads[3],heads[4],heads[5],.30,
                                       trip=False,prepared=prep,address=q)
    alpha = set(heads[0][-1].get(q[1],((),)))
    literals = {pub.current.get(q[1],()), pub.mentions.get(q[1],()), pub.recent.get(q[1],()),
                *(b.get(q[1],()) for b in pub.bank.values()), *(o.value for o in prep[1][0].get(q[1],()))}
    groups = defaultdict(set)
    for val in sorted(alpha | {clean}):
        sig = ('literal',val) if exhaustive or val==clean or val in literals else (
            'group',compiled[1](val),tuple(s.test.hit(val) for s in sensors))
        groups[sig].add(val)
    factual = uniform = 0
    for group in groups.values():
        val = min(group)
        raw,_ = base.exp.amend(pub,q,val,compiled[2](val),prep,fresh.ordering[1],sensors,heads)
        if not raw[3]:
            continue
        if base.ENGINE.switch.pure_switch(pub):
            _, refs = base.run.plans.rank.incumbent(pub,q,val,raw,prep[1],raw[3],heads[2],True)
        else:
            refs = base.ENGINE.admit(pub,start,raw[3],.25)
        refs,_ = snapshot.shared.paired_exchange.exchange(pub,prep[1][2],*fresh.ordering,start,refs,raw[3])
        v = delta(refs)
        factual += v * (clean in group)
        uniform += v * len(group & alpha)
    return (3*factual+Fraction(uniform,len(alpha)))/4


def main():
    p = ArgumentParser(description=__doc__)
    for k in ('archive','weights','cache','inputs','root'):
        p.add_argument('--'+k,type=Path,required=True)
    args = p.parse_args()
    root = args.root
    read = lambda path:json.loads((root/path).read_text())
    lock, menu, locked = read('protocol.json'), read('agreement/menu.json'), read('agreement/protocol.json')
    assert sha(args.inputs)==lock['inputs'] and sha(args.archive)==lock['archive']
    assert sha(args.cache/'dstc9-250.npz')==lock['reader'] and sha(model.__file__)==locked['runner']
    # Verified pointwise across the original legal menu, including all corrupt returns.
    # This allows the inherited end-to-end source scorer to generate identical routing targets.
    assert menu['summary']['reachable']==0 and menu['report']==sha(root/'agreement/scores.json')
    out = root/'router'
    atomic_json(out/'protocol.json',dict(runner=sha(__file__),menu=sha(root/'agreement/menu.json'),
                target='Whole decoder expected correct official sources at q minus at original anchor. Every eligible address counted, including zero and harmful outcomes.',
                features='Pre-read source priors, sensor forecasts, public address and operation metadata.',
                train='Frozen common executor; train new utility model outside the scored dialogue fold. Preserve original address unless estimated improvement is strictly above .30.',
                family=model.FAMILY+128,draws=500000,thresholds=locked['thresholds']))
    heads,split,_,_,imputer = audit.training.inputs(args)
    native_head = joblib.load(snapshot.mem.PARENT/'field-and-control.joblib')[0]
    original = {tuple(r['key']):r for r in read('rows.json')}
    used = {tuple(r['key']):r for r in menu['rows']}
    totals = Counter()
    cases = []
    for frame,anchor,_,local in audit.records(args.inputs):
        pub = frame.original[0][0]
        ref = original[pub.key]
        if not pub.links:
            continue
        assert len(pub.menu)==used[pub.key]['addresses']
        sensors = base.exp.field.channels(native_head,frame.menu,heads[0][-1])
        x = public_options(frame,anchor,sensors)
        returns = {}
        for q in pub.menu:
            if x[q]['can_change']:
                g = net(frame,q,local,sensors.get(q,()),heads,imputer)
                totals['evaluated'] += 1
                if totals['evaluated']%131==1:
                    assert net(frame,q,local,sensors.get(q,()),heads,imputer,exhaustive=True)==g
            else:
                g = Fraction(0)
                totals['structurally_constant'] += 1
                if totals['structurally_constant']%719==1:
                    assert net(frame,q,local,sensors.get(q,()),heads,imputer,exhaustive=True)==0
            returns[q] = g
        nr = ref['alphabet']
        controls = ref['branches']
        def fraction(a):
            b = controls[a]
            return Fraction(3*nr*b['actual'][1]+b['uniform'][1],4*nr)
        assert returns[anchor]==fraction('candidate')-fraction('fixed_plan'),pub.key
        cases.append((ref['fold'],pub.key,anchor,x,returns))
    floats = [(k,key,a,x,{q:float(g) for q,g in v.items()}) for k,key,a,x,v in cases]
    outcomes = []
    fitted = {}
    for k in range(3):
        router = base.fit_route([r for r in floats if r[0]!=k])
        fitted[k] = router
        for fold,key,a,x,v in cases:
            if k!=fold:
                continue
            selected,pred = base.choose(router,x,a)
            delta = [g-v[a] for q,g in v.items() if q!=a]
            counts = Counter('better' if d>0 else 'worse' if d<0 else 'same' for d in delta)
            outcomes.append(dict(key=key,fold=k,anchor=a,chosen=selected,forecast=pred,
                oracle_gain=str(max([Fraction(0),*delta])),actual_gain=str(v[selected]-v[a]),
                anchor_net=str(v[a]),addresses=len(v),alternative_counts=counts))
    assert len(cases)==len(outcomes)==len(used)
    with atomic_binary(out/'source-routers.joblib',replace=False) as f:
        joblib.dump((fitted,base.fit_route(floats)),f,compress=3)
    atomic_json(out/'rank-fit.json',dict(checked=totals,rows=outcomes,
        fitted=sha(out/'source-routers.joblib'),addresses=sum(r['addresses'] for r in outcomes),
        route_changes=sum(r['chosen']!=r['anchor'] for r in outcomes)))
    print('Complete routing replay',totals,'changes',sum(r['chosen']!=r['anchor'] for r in outcomes),flush=True)


if __name__ == '__main__':
    main()
