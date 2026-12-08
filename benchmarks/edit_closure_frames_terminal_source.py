"""A single read updates joint beliefs about an active state field and a historical referent."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import benchmark_frames_owner_clue as old

run,job=old.run,old.job
owner=old.model


@dataclass
class Test:
    address: tuple
    i: int
    predicate: object
    ids: list
    inc: int
    mask: np.ndarray
    features: list
    nu: float


def public_state(frame):
    pool,scores,*_=frame.original[2][1]
    result={}
    for slot,opts in pool.items():
        by_value={}
        for o,s in zip(opts,scores[slot],strict=True):
            by_value[o.value]=max(float(s),by_value.get(o.value,-np.inf))
        values=list(by_value)
        if not values:
            continue
        probability=softmax(list(by_value.values()))
        named=[j for j,v in enumerate(values) if v and any(owner.affirmative(t) for t in v)]
        if named:
            best=max(named,key=lambda j:probability[j])
            result[slot]=(frozenset(t for t in values[best] if owner.affirmative(t)),float(probability[best]))
    return result


def public_menus(rec,priors,assets,addresses=None):
    frame,_,_,local=run.study.design.public_record(rec)
    pub,hidden,answer=frame.original[0]
    assert hidden is answer is None
    if not pub.links:return {}
    state=public_state(frame)
    ledger=run.model.Ledger(pub,local)
    menu={}
    fixed={s for s in pub.current}
    for i,link in enumerate(pub.links):
        info=priors[pub.key,i]; ids=info['ids']; inc=ids.index(info['start'])
        assert ids[0] == 0
        for q in pub.menu if addresses is None else addresses:
            f,slot=q
            cue=frozenset(t for t in link.cues.get(slot,()) if owner.affirmative(t))
            if not cue and (slot not in state or slot in fixed):continue
            values,confidence=state.get(slot,(frozenset(),0.))
            pred=owner.Clue(cue or values)
            if not pred.values:continue
            alpha=frozenset(assets[5].get(slot,{()}))
            nu=owner.uniform_hit(alpha,pred)
            src=ledger.at(f,slot,pub.key[1]-1)
            owner_values=pub.bank.get(f,{}).get(slot,())
            features=[];elig=[]
            for g in ids:
                bank=pub.bank.get(g,{})
                gsrc=ledger.at(g,slot,pub.key[1]-1) if g else None
                inherited=bool(src and gsrc and (src.turn,src.writer)==(gsrc.turn,gsrc.writer))
                coupled=(g==f or inherited)
                row=dict(slot=slot,act=link.action,explicit=bool(cue),overwrite=slot in fixed,
                         state_confidence=confidence,owner_hit=pred.column(owner_values),owner_known=bool(owner_values),
                         elected_inc_owner=f==info['start'],source_owner=g==f,source_inc=g==info['start'],
                         source_null=g==0,shared_origin=inherited,source_hit=pred.column(bank.get(slot,())),
                         source_known=bool(bank.get(slot)),similarity=pub.similarity.get(g,0.),nu=nu)
                for k in ('act','explicit','owner_hit','source_hit','source_inc','elected_inc_owner'):
                    row['connected_'+k]=row[k] if coupled else 0
                features.append(row);elig.append(coupled)
            # A shift can be due to a positive verification or evidence against
            # the earlier source. Neither requires an annotated source ID in the prefix.
            allowed=np.array(elig) | elig[inc]
            allowed[0]=False;allowed[inc]=False
            if allowed.any():
                menu.setdefault(q,[]).append(Test(q,i,pred,ids,inc,allowed,features,nu))
    return menu


def augmented(feature,a):
    f=dict(feature)
    f['terminal_bit']=a
    for k in ('act','slot','source_owner','source_inc','shared_origin','owner_hit','source_hit','explicit','overwrite'):
        f['terminal_'+k]=feature[k] if a else 0
    return f


def fitting(rows):
    x,a,b,w=zip(*rows,strict=True)
    def fit(features,labels):
        vec=DictVectorizer()
        matrix=vec.fit_transform(features)
        model=LogisticRegression(C=1.,solver='lbfgs',max_iter=650,tol=1e-9)
        model.fit(matrix,labels,sample_weight=w)
        return vec,model
    return dict(state=fit(x,a),read=fit([augmented(f,z) for f,z in zip(x,a,strict=True)],b),
                direct=fit(x,b))


def table(p,active,conditional_hit,nu):
    """Axes are observed bit, terminal bit and source. The mixture is applied once."""
    prior=np.stack((1.-active,active))*p
    truthful=np.stack((1.-conditional_hit,conditional_hit))*prior
    noise=np.array([1.-nu,nu])
    return truthful,.75*truthful+.25*noise[:,None,None]*prior


def estimates(menu,head):
    tests=[t for ts in menu.values() for t in ts]
    if not tests:return {}
    features=[f for t in tests for f in t.features]
    def predict(name,x):
        vec,reg=head[name]
        return expit(reg.decision_function(vec.transform(x)))
    p_state=predict('state',features)
    clean=np.vstack([predict('read',[augmented(f,a) for f in features]) for a in (0,1)])
    blind=predict('direct',features)
    offset=0; result={}
    for t in tests:
        end=offset+len(t.ids)
        result[t.address,t.i]=(p_state[offset:end],clean[:,offset:end],blind[offset:end])
        offset=end
    return result


def decision(t,p,original,emissions,mode='joint'):
    active,clean,blind=emissions
    truthful,joint=table(p,active,clean if mode=='joint' else np.broadcast_to(blind,clean.shape),t.nu)
    clean_by_source=truthful.sum(axis=1)
    source=joint.sum(axis=1)
    mass=source.sum(axis=1);post=source/mass[:,None]
    y=np.arange(2);winner=post.argmax(axis=1);inc=t.inc
    gap=post[y,winner]-post[:,inc]
    allow=t.mask[winner]&(gap>.25)&(p[winner]-p[inc]<=.25)&(original[winner]-original[inc]<=.25)
    pred=np.where(allow,np.asarray(t.ids)[winner],t.ids[inc])
    delta=np.where(allow,gap,0.)
    probe=run.prev.identity.binary.Probe(t.predicate,t.ids,post,pred,delta)
    clean_gain=float((clean_by_source[y,winner]-clean_by_source[:,inc])[allow].sum())
    nu=np.array([1.-t.nu,t.nu])
    noise_gain=float((nu*(p[winner]-p[inc]))[allow].sum())
    assert abs(float(mass@delta)-(.75*clean_gain+.25*noise_gain))<1e-10
    return probe,joint,dict(slot=t.address[1],links=1,peak=float(delta.max()),clean_gain=clean_gain,
                            noise_gain=noise_gain,clean_licenses=float(clean_by_source.sum(axis=1)[allow].sum()),
                            noise_licenses=float(nu[allow].sum()))


def combine(old,b):
    if old is None:return b
    assert old.ids==b.ids
    post=np.repeat(old.posterior,2,axis=0);d=np.repeat(old.delta,2);pred=np.repeat(old.predicted,2)
    for h in (0,1):
        if b.delta[h]<=.25:continue
        take=2*np.flatnonzero(old.delta<=.25)+h
        post[take]=b.posterior[h];d[take]=b.delta[h];pred[take]=b.predicted[h]
    return run.prev.identity.binary.Probe(owner.Crossed(old.field,b.field),b.ids,post,pred,d)


def plan_bit(plan,q,value,predicate):
    state,_=plan
    c=state.get(q[1])
    terminal=() if c is None else value if c.frame==q[0] else c.value
    return predicate.column(terminal)


def choose_closed(table_y,t,q,v,keep,move):
    a0=plan_bit(keep,q,v,t.predicate);a1=plan_bit(move,q,v,t.predicate)
    j0=t.ids.index(keep[1][t.i]);j1=t.ids.index(move[1][t.i])
    return move if table_y[a1,j1]>table_y[a0,j0] else keep
