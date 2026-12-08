"""Fit source roles from expressions and learn the address reward under that source model."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary, atomic_json, sha
from . import audit_frames_public_start as anchor
from . import edit_closure_frames_reference_language as language
from . import benchmark_frames_report_owner as owner


route, prev, engine, study = owner.route, owner.prev, owner.engine, owner.study
ROOT = anchor.ROOT.parent / 'reference-language'
FAMILY = anchor.FAMILY + 128
ARMS = anchor.ARMS


def proposals(option, gate, priors, refs):
    probes = {}
    gains = []
    for i,test in option['tests'].items():
        ref = refs[i]
        p = priors[i]
        clean = route.donor.channel.predict(test['x'],test['h'],gate)
        joint = p[:,None]*(.75*clean+.25*test['nu'])
        mass = joint.sum(axis=0)
        post = joint.T/mass[:,None]
        j = post.argmax(axis=1)
        inc = test['start']
        gap = post[np.arange(len(j)),j]-post[:,inc]
        grounded = {test['best'], inc} | {n for n,v in enumerate(ref.roles)
                                         if 'affirmed' in v or 'same_annotated_value' in v}
        allowed = np.array([n in grounded and bool(test['ids'][n]) for n in j])
        allowed &= (gap>.25) & (p[j]-p[inc]<=.25)
        delta = np.where(allowed,gap,0.)
        probes[i] = prev.identity.binary.Probe(test['c'],test['ids'],post,
            np.where(allowed,np.asarray(test['ids'])[j],test['ids'][inc]),delta)
        gains.append(float(mass@delta))
    return probes,dict(gain=sum(gains),peak=max((p.delta.max() for p in probes.values()),default=0.),
                       links=len(probes),slot=option['q'][1])


def score_at(rec,opt,probes,base,assets):
    h,reader,fitted,native,saved,vocab,_,state,_ = assets
    licensed = {i:b for i,b in probes.items() if (b.delta>.25).any()}
    q = opt['q']
    assert list(q)==base['q']
    if not licensed:
        return base['original'], {}
    one = route.locked_record(rec,q)
    k = prev.base.run.partition(one[0].original[0][0].key[0])
    sensors = prev.base.exp.field.channels(native,{q:one[0].menu.get(q,())},h[0][-1]).get(q,())
    return engine.run.fit.add_branch(one,q,licensed,base['original'],h,fitted,reader,state,sensors,saved[k],
                                     vocab.get(q[1],{()}))


def compare(units, matrix, controls):
    return prev.audit.stats.comparisons(units,np.array(matrix,dtype=float),
                                       dict(metrics=['state','copy_source'],controls=controls),FAMILY)


def run(args):
    roster = engine.run.ranking.check_inputs(args)
    history = route.ROOT/'rows.json'
    assert sha(history)==prev.read(route.ROOT/'scores.json')['rows']
    source = engine.run.ranking.ROOT/'public-priors.json'
    assert sha(source)==prev.read(engine.run.ranking.ROOT/'public-scores.json')['priors']
    assert sha(owner.ROOT/'models.joblib')==prev.read(owner.ROOT/'choices.json')['model']
    atomic_json(ROOT/'protocol.json',dict(code=sha(__file__),language=sha(language.__file__),
        public_source=sha(source),field_model=sha(owner.ROOT/'models.joblib'),
        input_sha=sha(args.inputs), previous_actions=sha(history),allocation=sha(route.ROOT/'logged.json'),
        fit='Train the conditional expression-to-source head on one original dialogue fold. '
            'Keep the same fold-specific learned field likelihood, incumbent, two public addresses and MPNet. '
            'A third historical source may be licensed only when positively named by the user. '
            'Keep the original source gap of 0.25, state guard of 0.02 and address change of 0.30.',
        reward='Fit a ridge residual to the signed, inverse-propensity-weighted source count on the one '
               'randomly allocated address, centered on the same public starting source vector for BOTH actions. '
               'Fold k+1 fits the text and report heads, k+2 fits the address head, k supplies the comparison.',
        verification='rank_fit development only. Frozen older upstream heads retain their original fit history. '
                     'Primary assigned address, forced second address, and former complete system reported separately.',
        family=FAMILY,draws=500000))
    assets = (*study.inputs(args),joblib.load(prev.base.old.PARENT/'snapshot-head.joblib'),
              joblib.load(study.PARENT/'heads.joblib'))
    records = list(prev.audit.records(args.inputs))
    parents = prev.read(prev.old.ROOT/'rows.json')
    public = {(tuple(r['key']),r['i']):{s:r[s] for s in ('p','start','ids','fold')} for r in prev.read(source)}
    logs = prev.read(route.ROOT/'logged.json')
    menus,language_rows,targets = [],[],{}
    for rec,key,old,log in zip(records,roster,parents,logs,strict=True):
        pub = study.design.public_record(rec)[0].original[0][0]
        assert list(pub.key)==key==old['key']==log['key']
        info = [public[pub.key,i] for i in range(len(pub.links))]
        refs = language.describe(pub,info)
        opts = route.address_tests(rec,tuple(old['q']),assets,public)
        assert log['j']==engine.random_index(tuple(key),'frames-two-owner-field-20261207',len(opts))
        assert list(opts[log['j']]['q'])==log['q']
        for opt in opts:
            opt['tests']={i:owner.add_owner_features(t,opt['q']) for i,t in opt['tests'].items()}
        language_rows.append(refs)
        menus.append(opts)
        targets[pub.key]=prev.base.run.base.prev.native.target(rec[0].original[0][2],pub)[1]
    original = prev.read(history)
    blocks = [[r for refs in language_rows for r in refs if r.fold==k] for k in range(3)]
    text_heads = [language.fit(block,targets) for block in blocks]
    gates,_ = joblib.load(owner.ROOT/'models.joblib')
    training,choices,routers = [],{},{}
    scored_probes,prior_scores = {},{}
    for k in range(3):
        head = (k+1)%3
        fit = (k+2)%3
        groups = [{r['key'][0] for r in parents if r['rotation']==z} for z in (k,head,fit)]
        assert all(groups[i].isdisjoint(groups[j]) for i,j in ((0,1),(0,2),(1,2)))
        samples, rewards = [],[]
        for n,(rec,opts,refs,row,log,old) in enumerate(zip(records,menus,language_rows,parents,logs,original,strict=True)):
            fold = row['rotation']
            if fold==head:
                continue
            ps = [language.predict(text_heads[head],ref) for ref in refs]
            forecasts = [proposals(a,gates[head],ps,refs) for a in opts]
            if fold==k:
                scored_probes[n] = forecasts
                prior_scores[n] = [p.tolist() for p in ps]
            elif len(opts)>1:
                j = log['j']
                counts,_ = score_at(rec,opts[j],forecasts[j][0],old['options'][j],assets)
                truth = targets[tuple(row['key'])]
                common_start = sum(bool(y) and y==ref.initial for y,ref in zip(truth,refs,strict=True))
                raw_reward = engine.point(counts['candidate'],old['options'][j]['n'])[1]-common_start
                estimates = [est['gain'] for _,est in forecasts]
                features = route.action_features(forecasts[0][1],forecasts[1][1])
                samples.append(features)
                rewards.append((2 if j else -2)*(float(raw_reward)-estimates[j]))
                training.append(dict(key=row['key'],gate_fold=head,observed=j,address=log['q'],
                                     reward=str(raw_reward),center=common_start))
        vec = DictVectorizer()
        ridge = Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(samples),rewards)
        routers[k]=vec,ridge
        for n,row in enumerate(parents):
            if row['rotation']!=k:
                continue
            options = scored_probes[n]
            value = None
            if len(options)>1:
                (_,a),(_,b)=options
                value=float(b['gain']-a['gain']+ridge.predict(vec.transform([route.action_features(a,b)]))[0])
            choices[n]=dict(key=row['key'],estimate=value,chosen=int(value is not None and value>.30))
    with atomic_binary(ROOT/'heads.joblib',replace=False) as f:
        joblib.dump((text_heads,routers),f,compress=3)
    atomic_json(ROOT/'training.json',training)
    atomic_json(ROOT/'choices.json',dict(heads=sha(ROOT/'heads.joblib'),protocol=sha(ROOT/'protocol.json'),
        training=sha(ROOT/'training.json'),choices=[choices[n] for n in range(len(roster))],priors=prior_scores))
    print('Frozen dialogue-fold heads and read choices.',flush=True)
    units,rows,primary,forced,public_matrix = [],[],[],[],[]
    language_diagnostics=Counter()
    for n,(rec,opts,refs,row,old) in enumerate(zip(records,menus,language_rows,parents,original,strict=True)):
        assert row['key']==old['key']
        truth=targets[tuple(row['key'])]
        outcomes=[]
        for j,(opt,(probes,_)) in enumerate(zip(opts,scored_probes[n],strict=True)):
            entry=old['options'][j]
            counts,changes=score_at(rec,opt,probes,entry,assets)
            outcomes.append(dict(q=entry['q'],n=entry['n'],counts=counts,changes=dict(changes),
                                 license_possible=sum(bool((b.delta>.25).any()) for b in probes.values())))
        for panel,j in ((primary,choices[n]['chosen']),(forced,len(opts)-1)):
            o=outcomes[j]
            panel.append([*[engine.point(o['counts'][a],o['n']) for a in ARMS],
                          engine.point(row['counts']['candidate'],row['alphabet']),
                          engine.point(old['options'][j]['original']['candidate'],o['n'])])
        hits=[0,0]
        for ref,p,y in zip(refs,prior_scores[n],truth,strict=True):
            if y:
                new=ref.ids[np.argmax(p)]==y
                init=ref.ids[ref.prior.argmax()]==y
                hits[0]+=int(new)
                hits[1]+=int(init)
                language_diagnostics.update(helped=int(new and not init),harmed=int(init and not new))
        public_matrix.append([[0,hits[0]],[0,hits[1]]])
        units.append(dict(key=[(row['key'][0],)],endpoints=row['endpoints']))
        rows.append(dict(key=row['key'],labels=row['endpoints'],chosen=choices[n]['chosen'],options=outcomes))
    atomic_json(ROOT/'rows.json',rows)
    controls=[*ARMS[1:],'retained_system','previous_at_same_address']
    atomic_json(ROOT/'scores.json',dict(primary=compare(units,primary,controls),forced=compare(units,forced,controls),
        linguistic_prior=compare(units,public_matrix,['previous_public_prior'])['copy_source'],
        prior_events=dict(language_diagnostics),rows=sha(ROOT/'rows.json'),choices=sha(ROOT/'choices.json')))
    print(ROOT/'scores.json',flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for name in ('inputs','archive','cache','weights'):
        parser.add_argument('--'+name,type=Path,required=True)
    run(parser.parse_args())
