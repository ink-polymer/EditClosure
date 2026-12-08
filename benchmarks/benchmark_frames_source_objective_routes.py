"""Refit the two-address selector on realized gains of the source-trained read model."""
from collections import Counter,defaultdict
from fractions import Fraction
import json

import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from experiments.io import atomic_binary,atomic_json,sha
from . import benchmark_frames_source_objective as obs

ex,base,run,trial=obs.ex,obs.base,obs.run,obs.trial
ROOT=obs.ROOT/'matched-routing'
FAMILY=obs.FAMILY+256


def save(name,value):
    p=ROOT/name
    if p.exists():assert trial.read(p)==json.loads(json.dumps(value))
    else:atomic_json(p,value)


def main(args):
    read=trial.read;records,parents,shared,previous,menus,xs=ex.load(args)
    src=read(obs.ROOT/'scores.json');old_routes=read(ex.ROOT/'schedule.json')
    old_choices=read(ex.ROOT/'choices.json')['rows']; old_rows=read(obs.ROOT/'rows.json')
    fit=joblib.load(ex.ROOT/'heads.joblib');pre=joblib.load(run.ROOT/'request-heads.joblib')
    fit=(*fit[:2],joblib.load(obs.ROOT/'weights.joblib'),fit[3])
    save('protocol.json',dict(code=sha(__file__),inputs=sha(args.inputs),head=src['weights'],
        addresses=sha(ex.ROOT/'schedule.json'),parent=sha(obs.ROOT/'scores.json'),family=FAMILY,
        design='Same two candidate addresses and randomized payoff-logging action as the generative selector, '
        'for each dialogue role. Recompute the action features and observed clean and uniform source correction '
        'under the frozen source-trained head. Fit the payoff residual per rotation. Retain .30 for switching.'))
    def options_at(rec,m,x,registered,h):
        allowed=[tuple(a['q']) for a in registered]
        acts,arms=ex.options(rec,{q:m[q] for q in allowed if q in m},x,allowed[0],h,shared,fit,pre)
        assert [tuple(a['q']) for a in arms]==allowed
        return acts,arms
    if not (ROOT/'choices.json').exists():
        training=defaultdict(list);rewards=[];ev=[]
        for rec,p,m,x,log in zip(records,parents,menus,xs,old_routes,strict=True):
            k=p['rotation'];assert log['key']==p['key'] and log['rotation']==k
            _,eval_arms=options_at(rec,m,x,log['eval'],(k+1)%3);ev.append(eval_arms)
            if len(log['fit'])==1:continue
            acts,arms=options_at(rec,m,x,log['fit'],(k-1)%3)
            j=log['j'];q=tuple(arms[j]['q'])
            o=ex.evaluate(rec,p,*acts[q],(k-1)%3,shared,coarse_arm=False)
            f,u=o['counts']['candidate'];rw=(Fraction(f[1])-o['start'],Fraction(u[1],o['n'])-o['start'])
            rewards.append(dict(key=p['key'],q=list(q),j=j,net=list(map(str,rw))))
            for branch,delta in zip(base.p.job.BRANCHES,rw,strict=True):
                training[k,branch].append((base.p.job.features(arms,branch),
                    (2 if j else -2)*(float(delta)-arms[j][branch+'_gain'])))
        heads={}
        for key,group in training.items():
            x,y=zip(*group,strict=True);vec=DictVectorizer()
            heads[key]=vec,Ridge(alpha=3.,solver='lsqr',tol=1e-10).fit(vec.fit_transform(x),y)
        picks=[]
        for p,arms in zip(parents,ev,strict=True):
            k=p['rotation'];g=[]
            if len(arms)>1:
                for b in base.p.job.BRANCHES:
                    v,head=heads[(k+2)%3,b]
                    g.append(float(arms[1][b+'_gain']-arms[0][b+'_gain']+head.predict(v.transform([base.p.job.features(arms,b)]))[0]))
            picks.append(dict(key=p['key'],q=[list(a['q']) for a in arms],chosen=int(bool(g) and .75*g[0]+.25*g[1]>.30),gains=g))
        save('rewards.json',rewards)
        with atomic_binary(ROOT/'heads.joblib') as f:joblib.dump(heads,f,compress=3)
        save('choices.json',dict(rows=picks,receipts={n:sha(ROOT/n) for n in ('protocol.json','rewards.json','heads.joblib')}))
    lock=read(ROOT/'choices.json');assert all(sha(ROOT/n)==v for n,v in lock['receipts'].items())
    allrows=[];changes=[]
    for rec,p,m,x,log,pick,orig,old in zip(records,parents,menus,xs,old_routes,lock['rows'],old_choices,old_rows,strict=True):
        assert p['key']==pick['key']==orig['key']==old['key']; j=pick['chosen']
        if j==orig['chosen']:
            data={a:old['counts'][a] for a in obs.audit.ARMS};n=old['n']
        else:
            h=(p['rotation']+1)%3
            acts,arms=options_at(rec,m,x,log['eval'],h);q=tuple(arms[j]['q'])
            assert list(q)==pick['q'][j]
            value,_=obs.audit.exact(rec,q,h,shared,acts[q])
            data={a:v.tolist() for a,v in value.items()};n=len(shared[1][5].get(q[1],{()}))
            changes.append(dict(key=p['key'],before=orig['chosen'],after=j))
        allrows.append(dict(key=p['key'],labels=old['labels'],n=n,counts=data))
    methods=[*obs.audit.ARMS,'previous_route'];past={tuple(r['key']):r for r in old_rows}
    def metric(i):
        def points(row,a):
            if a=='previous_route':row=past[tuple(row['key'])];a='candidate'
            f,u=row['counts'][a]
            return [(3*f[j]+Fraction(u[j],row['n']))/4 for j in (i,1)]
        return run.prev.past.paired.paired(allrows,methods,points,FAMILY)
    save('rows.json',allrows)
    save('scores.json',dict(rows=sha(ROOT/'rows.json'),choices=sha(ROOT/'choices.json'),parent=sha(obs.ROOT/'rows.json'),
        primary=metric(0),five=metric(2)['state'],family=FAMILY,switches=sum(r['chosen'] for r in lock['rows']),changed=changes))
    print('Selector changed addresses:',len(changes),flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
