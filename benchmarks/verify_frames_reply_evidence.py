"""Validate read receipts, ridge decisions, and source-gate reach on the original fitting roster."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
from experiments.io import atomic_json, sha
from . import benchmark_frames_reply_evidence as experiment

root,run,prev,model=experiment.ROOT,experiment.run,experiment.prev,experiment.model


def exact(ab,n,i):
    return Fraction(3*ab[0][i],4)+Fraction(ab[1][i],4*n)


def main():
    cli=ArgumentParser(description=__doc__)
    for key in ('inputs','archive','cache','weights'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args();roster=run.ranking.check_inputs(args)
    scored=prev.read(root/'scores.json')
    assert sha(root/'rows.json')==scored['rows'] and sha(root/'choices.json')==scored['choices']
    rows=prev.read(root/'rows.json');choices=prev.read(root/'choices.json');receipts=prev.read(root/'channel-reads.json')
    heads=joblib.load(root/'heads.joblib');routers=joblib.load(root/'routers.joblib')
    menus={(tuple(r['key']),r['head']):r for r in prev.read(root/'menus.json')}
    logs=prev.read(root/'logs.json');assert sha(root/'logs.json')==prev.read(root/'log-lock.json')['logs']
    h,_,_,_,_=prev.audit.training.inputs(args);vocab={s:set(v) for s,v in h[0][-1].items()}
    ref={(tuple(r['key']),r['i']):{s:r[s] for s in ('p','start')} for r in prev.read(run.ranking.ROOT/'public-priors.json')}
    folds=[set() for _ in range(3)]
    reward_counts=Counter()
    for k in range(3):
        j=(k+1)%3;tr=(k+2)%3
        vec,reg=routers[k];obs=[r for r in logs if r['head']==j]
        wanted={key for (key,head),m in menus.items() if head==j and m['k']==tr and len(m['arms'])>1}
        assert wanted=={tuple(r['key']) for r in obs} and len(wanted)==len(obs)
        xs=[];ys=[]
        for r in obs:
            key=tuple(r['key']);m=menus[key,j];a=r['action']
            assert r['k']==tr and a==experiment.random_index(key,'reply-act-route',2) and r['q']==m['arms'][a]['q']
            reward=Fraction(r['fraction']);assert r['reward']==float(reward)
            reward_counts['positive' if reward>0 else 'negative' if reward<0 else 'zero']+=1
            xs.append(experiment.regression_features(m))
            ys.append((2 if a else -2)*(r['reward']-m['arms'][a]['estimate']))
        x=vec.transform(xs).toarray();avg=x.mean(axis=0);x=x-avg;y=np.array(ys)
        beta=np.linalg.solve(x.T@x+3*np.eye(x.shape[1]),x.T@(y-y.mean()))
        np.testing.assert_allclose(reg.coef_,beta,atol=3e-8)
        np.testing.assert_allclose(reg.intercept_,y.mean()-avg@beta,atol=3e-8)
    totals=defaultdict(Fraction);den=Counter();by_act=defaultdict(Counter);elig=Counter()
    for rec,d,w,c,key in zip(prev.audit.records(args.inputs),choices,rows,receipts,roster,strict=True):
        frame=rec[0];pub,past,turn=frame.original[0];k=d['k'];j=(k+1)%3
        assert list(pub.key)==key==w['key']==c['key']==d['key']
        assert k==c['rotation']==prev.base.run.partition(pub.key[0]);folds[k].add(pub.key[0])
        pool=model.questions(frame,rec[3]);m=menus[pub.key,j]
        keys=list(pool)
        training_q=keys[experiment.random_index(pub.key,'reply-act-channel',len(keys))] if keys else tuple(m['q'])
        assert c['q']==list(training_q) and training_q in pub.menu
        _,gold=prev.base.run.base.prev.native.target(turn,pub)
        assert w['labels']==sum(bool(v) for v in gold)
        den[k,'state']+=1;den[k,'copy_source']+=w['labels']
        v=0.
        if len(m['arms'])>1:
            vec,reg=routers[k]
            v=float(reg.predict(vec.transform([experiment.regression_features(m)]))[0]+m['arms'][1]['estimate']-m['arms'][0]['estimate'])
        assert abs(v-d['pred'])<1e-9 and d['index']==int(v>.30) and m['arms'][d['index']]['q']==d['q']==w['chosen']['q']
        for mode,a in (('chosen',d['index']),('forced',len(m['arms'])-1)):
            data=w[mode];n=data['n'];q=tuple(data['q'])
            assert q in pub.menu and list(q)==m['arms'][a]['q'] and n==len(vocab.get(q[1],{()}))
            for arm,ab in {**data['counts'],'previous_same_address':data['previous'],'previous_anchor':w['old_anchor']}.items():
                for ix,metric in enumerate(('state','copy_source')):
                    totals[mode,k,arm,metric]+=exact(ab,w['old_n'] if arm=='previous_anchor' else n,ix)
        starts=frame.original[2][2][True][1]
        wrong={i for i,(y,c,l) in enumerate(zip(gold,starts,pub.links,strict=True))
               if l.action in model.ACTIONS and y and y!=c}
        for i in wrong:by_act[pub.links[i].action]['wrong']+=1
        found={i:[] for i in wrong}
        selected_bad=0
        for q,spec in pool.items():
            alpha=vocab.get(q[1],{()});real=prev.base.run.base.prev.native.read_log(past,q)
            options,_=model.probe(rec,spec,ref,heads[j],alpha)
            for i,b in options.items():
                z=b.field.column(real)
                if b.delta[z]<=.25:continue
                if i in wrong and b.predicted[z]==gold[i]:
                    found[i].append(q)
                if q==tuple(d['q']) and gold[i] and starts[i]==gold[i] and b.predicted[z]!=gold[i]:
                    selected_bad+=1
        elig['eligible_frames']+=bool(pool);elig['addresses']+=len(pool);elig['wrong_proposal_at_correct_selected']+=selected_bad
        for i,qs in found.items():
            b=by_act[pub.links[i].action]
            b['some_address_correct_proposal']+=bool(qs);b['selected_correct_proposal']+=tuple(d['q']) in qs
            b['nominated_correct_proposal']+=tuple(m['arms'][-1]['q']) in qs
    assert all(a.isdisjoint(b) for a,b in combinations(folds,2))
    fold_scores={}
    for k in range(3):
        fold_scores[k]={}
        for metric in ('state','copy_source'):
            fold_scores[k][metric]={b:float(100*(totals['chosen',k,'candidate',metric]-totals['chosen',k,b,metric])/den[k,metric])
                                    for b in experiment.ARMS[1:]}
    for mode in ('chosen','forced'):
        for metric in ('state','copy_source'):
            n=sum(den[k,metric] for k in range(3));s=scored['results'][mode]['scores'][metric]
            value=sum(totals[mode,k,'candidate',metric] for k in range(3))*100/n
            np.testing.assert_allclose(float(value),s['candidate_pct'],rtol=0,atol=1e-10)
            for b,row in s['comparisons'].items():
                delta=value-sum(totals[mode,k,b,metric] for k in range(3))*100/n
                np.testing.assert_allclose(float(delta),row['delta_pp'],rtol=0,atol=1e-10)
    atomic_json(root/'verification.json',dict(code=sha(__file__),scores=sha(root/'scores.json'),fold_sizes=list(map(len,folds)),
                reward_counts=reward_counts,inventory=elig,by_action=by_act,fold_deltas=fold_scores,
                decisions=len(choices),registered_frames=len(roster)))
    print('Verified fold isolation, rebuilt routers and source coverage',flush=True)


if __name__=='__main__':
    main()
