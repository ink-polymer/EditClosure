"""Learn whether to change address from downstream source corrections under one logged read."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from experiments.io import atomic_binary, atomic_json, sha
from . import evaluate_frames_fork_alternative as experiment
from . import certify_frames_source_ceiling as certificate

prev,fit,ranking=experiment.prev,experiment.fit,experiment.ranking
ROOT=experiment.ROOT/'reward-router'
FAMILY=experiment.FAMILY+128
CONTROLS=('fixed_plan','rules_on_independent','trippy_mpnet','previous_candidate','same_gate_at_anchor')


def bit(tag,key):
    return sha256((tag+'/'+'/'.join(map(str,key))).encode()).digest()[0] < 128


def features(rec,lock,prior):
    frame,_,_,local=rec; pub=frame.original[0][0]
    old,alt=tuple(lock['anchor']),tuple(lock['alternative'])
    qs=fit.model.questions(frame,local); q=qs[alt]
    ids=list(frame.original[2][1][2]);targets=[i for i,l in enumerate(pub.links) if l.action in ranking.TARGET]
    p=np.array([prior[pub.key,i] for i in targets])
    return dict(field=alt[1], old_field=old[1], kind=q.cue, priority=q.priority, distinct=len(q.terms),
        same_owner=old[0]==alt[0],same_field=old[1]==alt[1],owner_mass=p[:,ids.index(alt[0])].max(),
        anchor_mass=p[:,ids.index(old[0])].max(), mean_uncertainty=1-p.max(axis=1).mean(),
        old_available=old in qs, references=len(targets), is_switch=any(pub.links[i].action=='switch_frame' for i in targets),
        alternative_utility=lock['alternative_expected'], anchor_utility=lock['at_anchor'])


def read_reward(row, action):
    table=row['alternative'] if action else row['anchor']
    return float(table['candidate'][1]-table['fixed_plan'][1])


def fit_routes(public, logged):
    # No target from the evaluation half and no counterfactual outcome is
    # passed to fitting. Use the same outer head in the two halves of a rotation.
    recipes={};pred={}
    for k in range(3):
        for half in (False,True):
            training=[r for r in logged if r['rotation']==k and r['half']!=half]
            selected=[r for r in public if r['rotation']==k and r['half']==half]
            assert {r['key'][0] for r in training}.isdisjoint(r['key'][0] for r in selected)
            vec=DictVectorizer()
            x=vec.fit_transform([r['x'] for r in training])
            reg=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(x,[r['residual'] for r in training])
            recipes[k,half]=(vec,reg)
            residual=reg.predict(vec.transform([r['x'] for r in selected]))
            for r, d in zip(selected,residual,strict=True):
                pred[tuple(r['key'])]=float(d+r['m1']-r['m0'])
    return recipes,pred


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--inputs',type=Path,required=True)
    args=cli.parse_args()
    lock=prev.read(experiment.menu.ROOT/'rows.json')
    arms=prev.read(experiment.ROOT/'rows.json')
    anchor=prev.read(fit.ROOT/'rows.json')
    assert sha(experiment.ROOT/'rows.json')==prev.read(experiment.ROOT/'scores.json')['rows']
    assert sha(experiment.menu.ROOT/'rows.json')==prev.read(experiment.menu.ROOT/'scores.json')['rows']
    assert sha(args.inputs)==prev.read(prev.identity.PARENT/'protocol.json')['inputs']
    prior={(tuple(r['key']),r['i']):r['p'] for r in prev.read(ranking.ROOT/'public-priors.json')}
    protocol=dict(runner=sha(__file__),anchor=sha(fit.ROOT/'rows.json'),interventions=sha(experiment.ROOT/'rows.json'),
        addresses=sha(experiment.menu.ROOT/'rows.json'),family=FAMILY,draws=500000,
        procedure='Within each of the three held-out gate rotations, split dialogues into two new halves by a fixed hash. Each router sees only the opposite half of the same rotation; neither half supplied labels to that rotation’s new source gate or fork-role head. In the fitting half randomly log exactly one registered address per eligible frame with probability one half. The supervised reward is final whole-pipeline expected correct sources less same-address locked sources, averaged over the original one-read replacement law. Regress a centered inverse-propensity residual with fixed ridge penalty 3. Include zeros and losses. Accept only predicted extra correct sources strictly above .30. The original MPNet, common start, .25 source and .02 state margins stand. Fixed older shared components remain training-fold artifacts. A gold-dependent envelope is a separate diagnostic, unavailable to model fitting.',
        primary='Same-address paired full-state and source scores on all rank_fit frames with nested dialogue routing. Inspect both positive and negative source changes before considering promotion. External evaluation remains unopened.')
    atomic_json(ROOT/'protocol.json',protocol)
    public=[];logged=[];evaluation={};keys=[]
    for rec,pre,alt,old in zip(prev.audit.records(args.inputs),lock,arms,anchor,strict=True):
        pub=rec[0].original[0][0];key=pub.key;keys.append(key)
        assert list(key)==pre['key']==alt['key']==old['key']
        orig={k:experiment.expected(old['counts'][k],old['alphabet']) for k in ranking.ARMS}
        new={k:experiment.expected(alt['counts'][k],alt['alphabet']) for k in ranking.ARMS}
        assert orig['fixed_plan'][1]==new['fixed_plan'][1]
        evaluation[key]=dict(anchor=orig,alternative=new,prior=experiment.expected(old['previous_at_anchor'],old['anchor_n']),
                             labels=old['endpoints'])
        if pre['alternative'] is None:
            continue
        k=prev.base.run.partition(key[0]);half=bit('fork-utility-dialogue-20261207',(key[0],))
        action=bit('fork-utility-witness-treatment-20261207',key)
        # The original descriptor utility at the anchor is contained in the
        # single-witness log even when a competing legacy utility protects it.
        entry=dict(key=key,rotation=k,half=half,x=features(rec,{**pre,'at_anchor':old['at_anchor']},prior),
                   m0=old['at_anchor'],m1=pre['alternative_expected'])
        public.append(entry)
        reward=read_reward(evaluation[key],action)
        tau=2*(1 if action else -1)*(reward-(entry['m1'] if action else entry['m0']))
        logged.append(dict(**entry,action=action,read=pre['alternative'] if action else pre['anchor'],
                           reward=reward,residual=tau))
    atomic_json(ROOT/'one-read-training.json',logged)
    models, forecasts=fit_routes(public,logged)
    with atomic_binary(ROOT/'routers.joblib',replace=False) as stream:joblib.dump(models,stream)
    atomic_json(ROOT/'frozen-choices.json',[dict(key=key,forecast=forecasts.get(key,0.),switched=forecasts.get(key,0.)>.30) for key in keys])
    rows=[];units=[];values=[];upper=[];counters=Counter();grouped={}
    for key in keys:
        entry=evaluation[key];u,v=entry['anchor'],entry['alternative']
        x=forecasts.get(key,0.);p=v if x>.30 else u
        counters.update(switched=int(x>.30),net_source_better=int(p['candidate'][1]>u['candidate'][1]),
                        net_source_worse=int(p['candidate'][1]<u['candidate'][1]))
        if x>.30:
            rows.append(dict(key=key,forecast=x,delta=[str(a-b) for a,b in zip(v['candidate'],u['candidate'],strict=True)]))
        units.append(dict(key=[(key[0],)],endpoints=entry['labels']))
        scores=[p['candidate'],*[p[k] for k in ranking.ARMS[1:]],entry['prior'],u['candidate']]
        values.append([[float(x) for x in score] for score in scores])
        group=grouped.setdefault(key[0],[0,[Fraction(0) for _ in ranking.ARMS[1:]]])
        group[0]+=entry['labels']
        per=[]
        for j,a in enumerate(ranking.ARMS[1:]):
            best=max(u['candidate'][1]-u[a][1],v['candidate'][1]-v[a][1])
            per.append(best);group[1][j]+=best
        # Fabricated zero base columns serve only to transport paired oracle
        # differences through the ordinary cluster bootstrap.
        upper.append([[0.,0.],*[[0.,-float(t)] for t in per]])
    result=prev.audit.stats.comparisons(units,np.array(values),dict(metrics=['state','copy_source'],controls=CONTROLS),FAMILY)
    oracle=prev.audit.stats.comparisons(units,np.array(upper),dict(metrics=['state','copy_source'],controls=ranking.ARMS[1:]),FAMILY)['copy_source']['comparisons']
    proof={}
    for j,name in enumerate(ranking.ARMS[1:]):
        summands=[g[1][j] for g in grouped.values()]
        labeled=sum(g[0]>0 for g in grouped.values())
        proof[name]=certificate.witness(summands,labeled,Fraction(1,40*FAMILY))
    atomic_json(ROOT/'scores.json',dict(protocol=sha(ROOT/'protocol.json'),models=sha(ROOT/'routers.joblib'),
        training=sha(ROOT/'one-read-training.json'),choices=sha(ROOT/'frozen-choices.json'),counts=counters,
        logged_rewards=dict(positive=sum(r['reward']>0 for r in logged),zero=sum(r['reward']==0 for r in logged),negative=sum(r['reward']<0 for r in logged)),
        interventions=rows,comparisons=result,oracle={a:dict(delta_pp=t['delta_pp'],ci_pp=t['ci_pp'],tail=proof[a]) for a,t in oracle.items()}))
    print('Scored reward-trained router',counters,flush=True)


if __name__=='__main__':
    main()
