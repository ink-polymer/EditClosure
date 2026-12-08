"""A fixed-address comparison of training for report prediction versus terminal source prediction."""
from collections import Counter,defaultdict
from fractions import Fraction
import json

import joblib
import numpy as np

from experiments.io import sha,atomic_binary,atomic_json
from . import audit_frames_concrete_response as audit
from . import edit_closure_frames_source_objective as loss

ex=audit.experiment;run,trial,base=ex.run,ex.trial,ex.base
ROOT=ex.ROOT/'source-objective'
FAMILY=audit.FAMILY+384


def save(name,obj):
    path=ROOT/name
    if path.exists():assert trial.read(path)==json.loads(json.dumps(obj))
    else:atomic_json(path,obj)


def fit(records,parents,menus,xs,shared,previous,fitted,pre):
    alloc=trial.read(ex.ROOT/'allocation.json');coarse,ranks,initial,freq=fitted
    samples=defaultdict(list)
    for rec,p,m,x,a in zip(records,parents,menus,xs,alloc,strict=True):
        assert a['key']==p['key']
        if not m:continue
        k=p['rotation'];q=tuple(a['q']);pub=rec[0].original[0][0]
        value,(_,truth)=base.p.old.single_cell(rec,q)
        priors=trial.pair_priors(rec,k,shared);vec,w=pre[k]
        for t in m[q]:
            ids=shared[0][pub.key,t.i]['ids']
            prob=run.model.tilt(priors[t.i],vec.transform(x[t.i])@w)
            f=ex.model.features(pub,rec[3][0],t,shared[1][5].get(q[1],{()}),freq[k])
            samples[k].append((f,t,value,truth[t.i],ids,prob,coarse[k].conditional(t,ids),1/len(m[q])))
    weights={};report={}
    for k,group in samples.items():
        weights[k],report[k]=loss.SourceObjective(group,initial[k]).fit()
        report[k]['n']=len(group)
    save('fit.json',report)
    with atomic_binary(ROOT/'weights.joblib',replace=False) as f:joblib.dump(weights,f,compress=3)


def main(args):
    records,parents,shared,previous,menus,xs=ex.load(args);read=trial.read
    lock=read(ex.ROOT/'choices.json');rows=read(ex.ROOT/'rows.json')
    assert all(sha(ex.ROOT/n)==v for n,v in lock['receipts'].items())
    save('protocol.json',dict(code=sha(__file__),model=sha(loss.__file__),parent=sha(ex.ROOT/'scores.json'),
        candidates=sha(ex.ROOT/'rows.json'),source_allocation=sha(ex.ROOT/'allocation.json'),
        addresses=sha(ex.ROOT/'choices.json'),input=sha(args.inputs),family=FAMILY,
        design='Fit a shrinkage residual on the generative literal head with terminal noisy source log loss. '
        'Same training frames, single source-fit field allocation and weights, same coarse role likelihood, '
        'public source priors and response features. At scoring fix both candidate and address from the '
        'generative policy to isolate the training objective. Same .25 guard, native rules, one read.'))
    fitted=joblib.load(ex.ROOT/'heads.joblib');pre=joblib.load(run.ROOT/'request-heads.joblib')
    if not (ROOT/'weights.joblib').exists():fit(records,parents,menus,xs,shared,previous,fitted,pre)
    weights=joblib.load(ROOT/'weights.joblib');allrows=[];changes=[];counts=Counter()
    base_rows=read(ex.ROOT/'audit-counts.json')
    for rec,p,r,m,x,old in zip(records,parents,rows,menus,xs,base_rows,strict=True):
        h=(p['rotation']+1)%3;pub=rec[0].original[0][0];key=pub.key
        o=r['options'][r['chosen']];q=tuple(o['q']);orig=old['counts']
        assert list(key)==r['key']==p['key']==old['key']
        now={k:np.array(a) for k,a in orig.items()}
        now['generative']=now['candidate'].copy()
        if q in m:
            group=run.prev.rank_menu({q:m[q]},shared[0],key,fitted[1][h])[q];t=group[0]
            assert (t.i,t.target)==(o['details']['i'],o['details']['target'])
            val,(_,truth)=base.p.old.single_cell(rec,q)
            f=ex.model.features(pub,rec[3][0],t,shared[1][5].get(q[1],{()}),fitted[3][h])
            info=shared[0][key,t.i];ids=info['ids'];priors=trial.pair_priors(rec,h,shared)
            vec,w=pre[h];p0=run.model.tilt(priors[t.i],vec.transform(x[t.i])@w)
            co=fitted[0][h].conditional(t,ids);probes=[]
            for coeff in [weights[h],fitted[2][h]]:
                law=ex.model.conditional(f,t,ids,co,coeff)
                probe,arm=ex.model.decision(t,ids,[priors[t.i],p0],info['p'],f.field,law,f.noise,f.field.bins,len(f.field.values))
                probes.append(probe)
            new,prev=probes;col=f.field.column(val)
            assert bool(prev.delta[col]>.25)==o['details']['clean_licensed']
            # Decode both when either gate can fire. Posterior scores may change
            # a plan even if the set of admissible report values is identical.
            if any(max(b.delta)>.25 for b in probes):
                data,fl=audit.exact(rec,q,h,shared,({},(t,new),(t,prev)))
                assert data['pooled'].tolist()==orig['candidate']
                now.update(data);now['pooled']=np.array(orig['pooled'])
            yidx=ids.index(truth[t.i]);target=ids.index(t.target);inc=ids.index(t.incumbent)
            def point(b):
                probs=b.posterior[:,yidx];return float(-.75*np.log(probs[col])-.25*f.noise@np.log(probs))
            changes.append(dict(key=list(key),truth=int(truth[t.i]),y=t.target,observed=t.witness.column(val),
                expected=1 if q[0]==t.target else 2,old_loss=point(prev),new_loss=point(new),
                old_gap=float(prev.posterior[col,target]-prev.posterior[col,inc]),
                new_gap=float(new.posterior[col,target]-new.posterior[col,inc])))
            counts['nominated']+=1;counts['licensed']+=int(new.delta[col]>.25)
            change=now['candidate'][0,1]-now['no_update'][0,1]
            counts['factual_repairs']+=int(change>0);counts['factual_errors']+=int(change<0)
        allrows.append(dict(key=r['key'],labels=r['labels'],n=o['n'],counts={n:v.tolist() for n,v in now.items()}))
    arms=[*audit.ARMS,'generative']
    def metric(i):
        def pts(r,n):
            f,u=r['counts'][n];return [(3*f[j]+Fraction(u[j],r['n']))/4 for j in (i,1)]
        return run.prev.past.paired.paired(allrows,arms,pts,FAMILY)
    save('rows.json',allrows);save('scores.json',dict(rows=sha(ROOT/'rows.json'),weights=sha(ROOT/'weights.joblib'),
        protocol=sha(ROOT/'protocol.json'),primary=metric(0),five=metric(2)['state'],flags=counts,cases=changes,family=FAMILY))
    print(dict(counts),flush=True)


if __name__=='__main__':main(base.prep.prev.prev.parser().parse_args())
