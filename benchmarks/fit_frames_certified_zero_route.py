"""Allocate router-training reads to an address whose decoder can change a source."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import fit_frames_randomized_report_route as old

menu,identity,audit,base,snapshot = old.menu,old.identity,old.audit,old.base,old.snapshot
ROOT = old.ROOT.parent/'certified-zero-route'
SEEDS = (0,1,2,3,4,5)


def net(row):
    return menu.expected(row,'candidate',1)-menu.expected(row,'fixed_plan',1)


def assignment(key,seed,possible):
    a,b = possible
    if a!=b:
        return b
    if not a:
        return False
    if not seed:
        return old.treat(key)
    msg = json.dumps(['joint-opportunity-replication',seed,*key],separators=(',',':')).encode()
    return sha256(msg).digest()[0]<128


def training_target(treat, observed, possible, ma, mb):
    if all(possible):
        return mb-ma+(2 if treat else -2)*(observed-(mb if treat else ma))
    return observed if treat else -observed


def scores(row):
    n = row['alphabet']
    return [(.75*np.array(a)+.25*np.array(u)/n).tolist() for a,u in (row['counts']['full'][arm] for arm in audit.ARMS)]


def main():
    parser = ArgumentParser(description=__doc__)
    for arg in ('archive','cache','weights','inputs'):
        parser.add_argument('--'+arg,required=True,type=Path)
    args=parser.parse_args()
    read=lambda path:json.loads(path.read_text())
    previous=read(old.ROOT/'scores.json')
    before=read(old.ROOT/'protocol.json')
    assert before['runner']==sha(old.__file__) and previous['models']==sha(old.ROOT/'models.joblib')
    lock=read(identity.PARENT/'protocol.json')
    assert (sha(args.inputs),sha(args.archive),sha(args.cache/'dstc9-250.npz'))==(lock['inputs'],lock['archive'],lock['reader'])
    family=before['family']+128
    protocol=dict(runner=sha(__file__),previous=previous['protocol'],upstream=previous['models'],
        experiment='Same fixed source heads, contender and ridge regression. Replace the single randomly allocated training read by a certified-zero-aware allocation. No change in address/source/state thresholds or noise.',
        rule='An arm is structurally zero if no original source alternative and no legal new threshold crossing for ANY category. If exactly one of the two arms could move a source, read it; if neither could, use anchor; if both could, randomize. The target is the exact one-read difference when the other effect is zero. In the remaining stratum use the known randomization probability and frozen forecasts.',
        audit='Both potential actions in the offline evaluator verify the certificates; policy fitting receives only the assigned scalar. Both arms share any factual response at test.',
        primary_seed=0,other_fixed_seeds=list(SEEDS[1:]),selection='Report every seed; no best-seed selection.',
        family=family,draws=500000,thresholds=before['thresholds'],primary='Positive adjusted source lower bound versus original randomized router with nonnegative state point change.')
    atomic_json(ROOT/'protocol.json',protocol)
    h,split,reader,_,fitted=audit.training.inputs(args)
    state=joblib.load(base.old.PARENT/'snapshot-head.joblib')
    native=joblib.load(snapshot.mem.PARENT/'field-and-control.joblib')[0]
    vocab={s:set(v) for s,v in h[0][-1].items()}
    params=joblib.load(old.ROOT/'models.joblib')
    counts=Counter()
    records = list(audit.records(args.inputs))
    parents = read(identity.PARENT/'rows.json')
    parent={tuple(r['key']):r for r in parents}
    assert [r[0].original[0][0].key for r in records]==list(parent)
    trained={}; logs=[]; predictions=[]; alternatives=[]
    for k in range(3):
        imputer,head,old_vec,old_reg=params[k]
        xs,train,validation = [],[],[]
        for rec in records:
            frame,q,_,local=rec
            pub=frame.original[0][0]
            fold=base.run.partition(pub.key[0])
            if fold not in (k,(k+2)%3):
                continue
            if not pub.links:
                if fold==k:
                    rr=identity.replay(rec,parent[pub.key],h,fitted,reader,state,imputer,head,vocab)
                    validation.append((pub.key,q,q,None,None,rr,rr))
                continue
            sensors=base.exp.field.channels(native,frame.menu,h[0][-1])
            alt,x,ma,mb=old.choices(frame,q,local,imputer,head,vocab,sensors)
            a=identity.replay(rec,parent[pub.key],h,fitted,reader,state,imputer,head,vocab)
            b=old.result_for(rec,alt,sensors,h,fitted,reader,state,imputer,head,vocab)
            za,zb=net(a),net(b)
            possible=(bool(x['anchor_can_change'] or x['anchor_margin']>.25),
                      bool(x['can_change'] or x['new_maximum']>.25))
            if not possible[0]:
                assert za==0, (pub.key,q,za)
                counts['checked_anchor_certificates']+=1
            if not possible[1]:
                assert zb==0, (pub.key,alt,zb)
                counts['checked_challenger_certificates']+=1
            if fold==k:
                validation.append((pub.key,q,alt,x,(ma,mb),a,b))
            else:
                xs.append(x)
                ys=[]
                assigned=[]
                observed=[]
                for seed in SEEDS:
                    t=assignment(pub.key,seed,possible)
                    obs=zb if t else za
                    target=training_target(t,float(obs),possible,ma,mb)
                    if not all(possible):
                        assert abs(target-float(zb-za))<1e-12
                    ys.append(target-(mb-ma))
                    assigned.append(t)
                    observed.append(str(obs))
                train.append(ys)
                logs.append(dict(rotation=k,key=pub.key,anchor=q,challenger=alt,possible=possible,assigned=assigned,
                                 observed=observed,anchor_expected=ma,challenger_expected=mb,
                                 audit_gain_anchor=str(za),audit_gain_challenger=str(zb)))
        vec=DictVectorizer()
        matrix=vec.fit_transform(xs)
        regs=[Ridge(alpha=3.,solver='lsqr').fit(matrix,y) for y in np.array(train).T]
        trained[k]=vec,regs
        for key,q,alt,x,m,anchor,candidate in validation:
            if x is None:
                estimates=[0.]*len(SEEDS); original=0.
            else:
                xx=vec.transform([x])
                estimates=[float(reg.predict(xx)[0]+m[1]-m[0]) for reg in regs]
                original=float(old_reg.predict(old_vec.transform([x]))[0]+m[1]-m[0])
            predictions.append(dict(key=key,anchor=q,challenger=alt,forecasts=estimates,old_forecast=original))
            alternatives.append(dict(key=key,anchors=scores(anchor),challengers=scores(candidate),endpoints=anchor['labels']))
        print('Verified assignments and scored policy rotation',k,flush=True)
    with atomic_binary(ROOT/'routers.joblib',replace=False) as f:
        joblib.dump(trained,f,compress=3)
    preds={tuple(r['key']):r for r in predictions}
    arms={tuple(r['key']):r for r in alternatives}
    old_rows=read(old.ROOT/'rows.json')
    assert len(preds)==len(arms)==len(parent)
    units=[dict(key=[(r['key'][0],)],endpoints=r['labels']) for r in parents]
    for r in old_rows:
        entry=preds[tuple(r['key'])]
        assert abs(r['prediction']-entry['old_forecast'])<1e-10
    reports=[]
    for i in SEEDS:
        vals=[]
        for key in parent:
            pre=preds[key]; pair=arms[key]
            a=pair['anchors']; b=pair['challengers']
            selected=b if pre['forecasts'][i]>.30 else a
            original=b if pre['old_forecast']>.30 else a
            vals.append([*selected,a[0],original[0]])
        reports.append(audit.stats.comparisons(units,np.asarray(vals),
                        dict(metrics=['state','copy_source'],controls=[*audit.ARMS[1:],'at_anchor','randomized_router']),family))
    atomic_json(ROOT/'training.json',logs)
    atomic_json(ROOT/'outcomes.json',[dict(**arms[k],decision=preds[k]) for k in parent])
    atomic_json(ROOT/'scores.json',dict(reports=reports,certificates=counts,training=sha(ROOT/'training.json'),
                outcomes=sha(ROOT/'outcomes.json'),routers=sha(ROOT/'routers.joblib'),protocol=sha(ROOT/'protocol.json')))
    print('Completed six predetermined training assignments',flush=True)


if __name__=='__main__':
    main()
