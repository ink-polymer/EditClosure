"""Train source utility with one randomized historical field per router-training frame."""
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
from . import audit_frames_report_identity_menu as menu
from . import benchmark_edit_closure_frames_report_identity as identity

audit,base,snapshot = menu.audit,menu.base,menu.snapshot
ROOT = identity.ROOT/'randomized-route'


def source_imputer(group):
    samples = []
    for frame,q,_,local in group:
        pub,past,_ = frame.original[0]
        vals,rows = audit.memory.candidate(pub,q,*local)
        y = base.run.base.prev.native.read_log(past,q)
        samples.append((rows,vals.index(y) if y in vals else vals.index(None)))
    return snapshot.mem.run.pointing.discourse.fit_ranker(samples)


def choices(frame,anchor,local,imputer,head,vocab,sensors):
    pub = frame.original[0][0]
    old = menu.route.public_options(frame,anchor,sensors)
    values,features = {},{}
    for q in pub.menu:
        _,options,score = menu.proposals(frame,q,local,imputer,head,vocab.get(q[1],{()}))
        max_margin = max(float(b.delta.max()) for b in options)
        values[q] = max(score,old[q]['value'])
        features[q] = {**old[q],'new_expected':score,'new_maximum':max_margin}
    alt = max((q for q in pub.menu if q!=anchor),key=values.get)
    features[alt].update(old_expected=values[anchor], new_anchor=features[anchor]['new_expected'],
                         anchor_margin=features[anchor]['new_maximum'],gain=values[alt]-values[anchor],
                         anchor_field=anchor[1],candidate_expected=values[alt],new_anchor_legacy=old[anchor]['value'])
    return alt,features[alt],values[anchor],values[alt]


def treat(key):
    material = json.dumps(['one-read-gate-utility-20261207',*key],separators=(',',':')).encode()
    return sha256(material).digest()[0] < 128


def result_for(record,q,all_sensors,h,fitted,reader,state,estim,weights,vocab):
    frame,_,_,local = record
    revised_record = frame,q,all_sensors.get(q,()),local
    old = audit.score(*revised_record,h,fitted,reader,state,estim)
    return identity.replay(revised_record,old,h,fitted,reader,state,estim,weights,vocab)


def main():
    p = ArgumentParser(description=__doc__)
    for arg in ('archive','cache','weights','inputs'):
        p.add_argument('--'+arg,type=Path,required=True)
    args = p.parse_args()
    read = lambda path:json.loads(path.read_text())
    lock = read(identity.ROOT/'protocol.json')
    prior = read(identity.PARENT/'protocol.json')
    assert (sha(args.inputs),sha(args.archive),sha(args.cache/'dstc9-250.npz'))==(prior['inputs'],prior['archive'],prior['reader'])
    protocol = dict(runner=sha(__file__),source_runner=sha(identity.__file__),menu_runner=sha(menu.__file__),
        assignment='For scoring rotation k, learn concrete-response and public imputation heads on (k+1)%3 using the original anchor. Train router on (k+2)%3. Each role is disjoint by dialogue. The shared archival components retain their original training.',
        menu='Best non-anchor according to the maximum of original and content channel pre-read utility, ties resolved by original menu order.',
        target='Randomly allocate each eligible router-training frame one anchor or challenger read with probability 1/2 using a fixed hash. Score expected downstream source corrections versus locked after the single factual value and analytic noise integration. Fit a doubly robust difference with pre-read forecasts as fixed regression controls. Include zeros and losses.',
        fit='Ridge alpha 3 on the registered public features. Select only if predicted excess correct sources > .30. No holdout selection.',
        contrasts=['fixed_plan','rules_on_independent','trippy_mpnet','same_gate_at_anchor','parent_at_anchor'],
        receipts='One unique factual address per frame within each fitted pipeline, shared by all heads trained on that frame. Audit counterfactual and comparison arms are scored separately from training.',
        draws=500000,family=lock['family']+128,thresholds=lock['thresholds'])
    atomic_json(ROOT/'protocol.json',protocol)
    h,split,reader,_,fitted = audit.training.inputs(args)
    blob = base.old.PARENT/'snapshot-head.joblib'
    assert sha(blob)==prior['states']
    state = joblib.load(blob)
    sensor_head = joblib.load(snapshot.mem.PARENT/'field-and-control.joblib')[0]
    vocab = {s:set(v) for s,v in h[0][-1].items()}
    parents = read(identity.PARENT/'rows.json')
    original = {tuple(r['key']):r for r in parents}
    records = list(audit.records(args.inputs))
    assert [list(r[0].original[0][0].key) for r in records]==split['roster']['rank_fit']
    blocks = [[r for r in records if base.run.partition(r[0].original[0][0].key[0])==k] for k in range(3)]
    source_ids = [{r[0].original[0][0].key[0] for r in group} for group in blocks]
    assert all(source_ids[k].isdisjoint(source_ids[(k+1)%3]) for k in range(3))
    learned, training, scored, receipts = {}, [],{}, []
    for k in range(3):
        channel_part,route_part = (k+1)%3,(k+2)%3
        g = blocks[channel_part]
        imputer = source_imputer(g)
        head = identity.fit([r for r in g if r[0].original[0][0].links],imputer,vocab)
        xs,ys = [],[]
        for rec in blocks[route_part]:
            frame,anchor,_,local = rec
            pub = frame.original[0][0]
            if not pub.links:
                continue
            sensors = base.exp.field.channels(sensor_head,frame.menu,h[0][-1])
            alt,x,ma,mb = choices(frame,anchor,local,imputer,head,vocab,sensors)
            treatment = treat(pub.key)
            q = alt if treatment else anchor
            rr = result_for(rec,q,sensors,h,fitted,reader,state,imputer,head,vocab)
            d = menu.expected(rr,'candidate',1)-menu.expected(rr,'fixed_plan',1)
            baseline = mb if treatment else ma
            target = mb-ma + (2 if treatment else -2)*(float(d)-baseline)
            training.append(dict(rotation=k,key=pub.key,anchor=anchor,challenger=alt,read=q,
                                 treated=treatment,observed_gain=str(d),a=ma,b=mb,target=target))
            xs.append(x)
            ys.append(target-(mb-ma))
        vec = DictVectorizer()
        reg = Ridge(alpha=3.,solver='lsqr').fit(vec.fit_transform(xs),ys)
        learned[k] = imputer,head,vec,reg
        for rec in blocks[k]:
            frame,anchor,_,local = rec
            pub = frame.original[0][0]
            old = original[pub.key]
            q = anchor
            prediction = 0.
            alt = anchor
            if pub.links:
                sensors = base.exp.field.channels(sensor_head,frame.menu,h[0][-1])
                alt,x,ma,mb = choices(frame,anchor,local,imputer,head,vocab,sensors)
                prediction = float(reg.predict(vec.transform([x]))[0]+mb-ma)
                if prediction>.30:
                    q = alt
            at_anchor = identity.replay(rec,old,h,fitted,reader,state,imputer,head,vocab)
            rr = at_anchor if q==anchor else result_for(rec,q,sensors,h,fitted,reader,state,imputer,head,vocab)
            scored[pub.key] = dict(key=pub.key,rotation=k,anchor=anchor,q=q,challenger=alt,prediction=prediction,
                                   counts=rr['counts']['full'],alphabet=rr['alphabet'],endpoints=rr['labels'],
                                   anchor_counts=at_anchor['counts']['full']['candidate'],anchor_alphabet=at_anchor['alphabet'])
        receipts.append(dict(rotation=k,channel_dialogues=len(source_ids[channel_part]),router_dialogues=len(source_ids[route_part]),
                             validation_dialogues=len(source_ids[k]),router_examples=len(xs),gate_frames=len(g)))
        print('Completed honest source and router rotation',k,flush=True)
    with atomic_binary(ROOT/'models.joblib',replace=False) as f:
        joblib.dump(learned,f,compress=3)
    results = [scored[k] for k in original]
    atomic_json(ROOT/'rows.json',results)
    atomic_json(ROOT/'training.json',training)
    values,units = [],[]
    for r,old in zip(results,parents,strict=True):
        def combine(ab,n):
            return .75*np.array(ab[0])+.25*np.array(ab[1])/n
        arms = [combine(r['counts'][a],r['alphabet']) for a in audit.ARMS]
        arm = old['branches']['candidate']
        values.append([*arms,combine(r['anchor_counts'],r['anchor_alphabet']),combine([arm['actual'],arm['uniform']],old['alphabet'])])
        units.append(dict(key=[(r['key'][0],)],endpoints=r['endpoints']))
    stats = audit.stats.comparisons(units,np.asarray(values),dict(metrics=['state','copy_source'],controls=protocol['contrasts']),protocol['family'])
    atomic_json(ROOT/'scores.json',dict(protocol=sha(ROOT/'protocol.json'),models=sha(ROOT/'models.joblib'),
                                      rows=sha(ROOT/'rows.json'),training=sha(ROOT/'training.json'),folds=receipts,comparisons=stats))
    print('Completed',len(results),'frames',flush=True)


if __name__=='__main__':
    main()
