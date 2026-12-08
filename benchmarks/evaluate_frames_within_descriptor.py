"""Fit the budgeted address selector on one logged read and score its frozen decisions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from experiments.io import atomic_binary,atomic_json,sha
from . import benchmark_frames_within_descriptor as run
from . import certify_frames_source_ceiling as ceiling

prev,root=run.prev,run.ROOT


def point(counts,n):
    return tuple(Fraction(3*n*f+u,4*n) for f,u in zip(*counts,strict=True))


def assignment(key,n):
    digest=sha256(('within-descriptor-log/'+'/'.join(map(str,key))).encode()).digest()
    return int(np.random.default_rng(int.from_bytes(digest[:16],'big')).integers(n))


def paired_feature(menu,j):
    old,alt=menu['actions'][0],menu['actions'][j]
    return dict(old_field=old['q'][1],new_field=alt['q'][1],same_owner=old['q'][0]==alt['q'][0],
                same_slot=old['q'][1]==alt['q'][1],old_kind=old['kind'],new_kind=alt['kind'],
                old_score=old['expected'][0],new_score=alt['expected'][0],
                old_refinement=old['expected'][0]-old['expected'][1],
                new_refinement=alt['expected'][0]-alt['expected'][1],
                old_priority=old['priority'],new_priority=alt['priority'],binary=alt['q']==menu['binary'],
                full=alt['q']==menu['full'],menu=np.log1p(menu['pool']))


def train_routes(menus,obs):
    models={};forecasts={}
    def half(m):
        return run.parent.bit('within-descriptor-router-half',[m['key'][0]])
    for k in range(3):
        block=[m for m in menus if m['k']==k and len(m['actions'])>1]
        for split in (False,True):
            train=[m for m in block if half(m)!=split]
            test=[m for m in block if half(m)==split]
            assert {m['key'][0] for m in train}.isdisjoint(m['key'][0] for m in test)
            xs=[];ys=[];weights=[]
            for m in train:
                row=obs[tuple(m['key'])]
                count=len(m['actions']);action=row['action']
                residual=row['reward']-m['actions'][action]['expected'][0]
                for j in range(1,count):
                    xs.append(paired_feature(m,j))
                    ys.append(count*(int(action==j)-int(action==0))*residual)
                    weights.append(1/(count-1))
            vec=DictVectorizer()
            reg=Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(xs),ys,sample_weight=weights)
            models[k,split]=vec,reg
            for m in test:
                predicted=reg.predict(vec.transform([paired_feature(m,j) for j in range(1,len(m['actions']))]))
                forecasts[tuple(m['key'])]=[
                    float(v+a['expected'][0]-m['actions'][0]['expected'][0]) for v,a in zip(predicted,m['actions'][1:],strict=True)]
    out=[]
    for m in menus:
        scores=forecasts.get(tuple(m['key']),[])
        choice=1+int(np.argmax(scores)) if scores and max(scores)>.30 else 0
        out.append(dict(key=m['key'],chosen=choice,forecast=scores,q=m['actions'][choice]['q']))
    return models,out


def compare(units,values,names):
    return prev.audit.stats.comparisons(units,np.asarray(values,dtype=float),
        dict(metrics=['state','copy_source'],controls=names),run.FAMILY)


def main():
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('log','route','score'))
    stage=cli.parse_args().stage
    menus=prev.read(root/'menus.json')
    assert sha(root/'menus.json')==prev.read(root/'menu-lock.json')['menus']
    if stage=='route':
        lock=prev.read(root/'log-lock.json')
        assert sha(root/'training.json')==lock['training'] and sha(__file__)==lock['runner']
        logs={tuple(r['key']):r for r in prev.read(root/'training.json')}
        models,decisions=train_routes(menus,logs)
        with atomic_binary(root/'routers.joblib',replace=False) as f:joblib.dump(models,f)
        atomic_json(root/'decisions.json',decisions)
        atomic_json(root/'route-lock.json',dict(decisions=sha(root/'decisions.json'),model=sha(root/'routers.joblib'),log=sha(root/'log-lock.json')))
        return
    panels=prev.read(root/'interventions.json')
    assert sha(root/'interventions.json')==prev.read(root/'scores-lock.json')['interventions']
    if stage=='log':
        logs=[]
        for m,p in zip(menus,panels,strict=True):
            assert m['key']==p['key']
            if len(m['actions'])==1:continue
            j=assignment(m['key'],len(m['actions']));a=p['actions'][j]
            assert a['q']==m['actions'][j]['q']
            reward=point(a['arms']['candidate'],a['n'])[1]-point(a['arms']['fixed_plan'],a['n'])[1]
            logs.append(dict(key=m['key'],action=j,read=a['q'],reward=float(reward),exact=str(reward)))
        atomic_json(root/'training.json',logs)
        atomic_json(root/'log-lock.json',dict(training=sha(root/'training.json'),runner=sha(__file__),manifest=sha(root/'scores-lock.json')))
        return
    assert sha(root/'decisions.json')==prev.read(root/'route-lock.json')['decisions']
    decisions=prev.read(root/'decisions.json')
    units=[];values=[];upper=[];scopes=defaultdict(list);metrics=defaultdict(Counter)
    counts=Counter();units_by_dialogue={}
    controls=[*run.ARMS[1:],'binary_same_address','blind_same_address','legacy_same_address','previous_candidate','full_fixed_address']
    calibration={};source_differences=[]
    for m,p,d in zip(menus,panels,decisions,strict=True):
        assert m['key']==p['key']==d['key']
        acts=p['actions'];j=d['chosen'];a=acts[j];anchor=acts[0]
        assert a['q']==d['q']
        counts.update(frames=1,addresses=len(acts),switched=int(j!=0),labels=p['labels'],
            new_nomination=int(m['full']!=m['binary']),legal_descriptors=m['pool'])
        def pts(a,name):return point(a['arms'][name] if name in run.ARMS else a[name],a['n'])
        vals=[pts(a,t) for t in (*run.ARMS,'bit','blind','legacy')]
        values.append([*vals,pts(anchor,'legacy'),pts(anchor,'candidate')])
        units.append(dict(key=[(m['key'][0],)],endpoints=p['labels']))
        cens=units_by_dialogue.setdefault(m['key'][0],[0,[Fraction(0) for _ in run.ARMS[1:]]])
        cens[0]+=p['labels']
        lim=[]
        for col,arm in enumerate(run.ARMS[1:]):
            best=max(pts(t,'candidate')[1]-pts(t,arm)[1] for t in acts)
            lim.append(best);cens[1][col]+=best
        upper.append([[0.,0.],*[[0.,-float(v)] for v in lim]])
        for label,q in (('anchor',m['anchor']),('old_nomination',m['binary'] or m['anchor']),
                        ('full_nomination',m['full'] or m['anchor']),('routed',d['q'])):
            s=next(t for t in acts if t['q']==q)
            scopes[label].append([pts(s,t) for t in (*run.ARMS,'bit','blind','legacy')])
            metrics[label].update(s['calibration'])
            for branch,diag in s['diag'].items():
                metrics[label].update({branch+'_'+name:num for name,num in diag.items()})
            if label=='full_nomination':
                diff=s['arms']['candidate'][0][1]-s['bit'][0][1]
                if diff:source_differences.append(dict(key=m['key'],q=q,factual_source_net=diff))
    reports={k:compare(units,v,controls[:6]) for k,v in scopes.items() if k!='routed'}
    result=compare(units,values,controls)
    upper_report=compare(units,upper,run.ARMS[1:])['copy_source']['comparisons']
    ceilings={}
    for col,arm in enumerate(run.ARMS[1:]):
        row=upper_report[arm]
        tail=ceiling.witness([v[1][col] for v in units_by_dialogue.values()],
                    sum(v[0]>0 for v in units_by_dialogue.values()),Fraction(1,40*run.FAMILY))
        ceilings[arm]=dict(point=row['delta_pp'],ci=row['ci_pp'],tail=tail)
    atomic_json(root/'report.json',dict(runner=sha(__file__),route=sha(root/'route-lock.json'),scores=sha(root/'scores-lock.json'),
        counts=counts,results=result,fixed_interventions=reports,diagnostics=metrics,
        factual_differences_at_full_nomination=source_differences,possible_selector=ceilings))
    print('Final',counts,'source score',result['copy_source']['candidate_pct'],flush=True)


if __name__=='__main__':main()
