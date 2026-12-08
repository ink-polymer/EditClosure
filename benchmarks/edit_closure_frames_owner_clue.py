"""Test an explicit reference clue by reading its named slot on a competing offer."""
from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from . import edit_closure_frames_verify_pair_address as corroborate

trial,job,run,pair=corroborate.trial,corroborate.job,corroborate.run,corroborate.model


@lru_cache(maxsize=16384)
def affirmative(token):
    neg,value=json.loads(token)
    return not neg and isinstance(value,(str,bool,int,float)) and value not in ('','-1') and not str(value).startswith('$')


@dataclass(frozen=True)
class Clue:
    values: frozenset

    def column(self,report):
        return int(bool(report and self.values.intersection(report)))


@dataclass(frozen=True)
class Crossed:
    original: object
    clue: Clue

    def column(self,value):
        return 2*self.original.column(value)+self.clue.column(value)


@dataclass
class Test:
    i: int
    owner: int
    inc: int
    ids: list
    clue: Clue
    noise: float
    fields: dict


@lru_cache(maxsize=16384)
def uniform_hit(alphabet,clue):
    return sum(clue.column(v) for v in alphabet)/len(alphabet)


def candidates(menu):
    pub=menu.pub
    result={}
    by_slot={}
    for owner,slot in pub.menu:
        by_slot.setdefault(slot,[]).append(owner)
    for i,link in enumerate(pub.links):
        info=menu.priors[pub.key,i]
        for slot,tokens in link.cues.items():
            cue=Clue(frozenset(t for t in tokens if affirmative(t)))
            if not cue.values or slot not in by_slot:continue
            alpha=frozenset(menu.assets[5].get(slot,{()}))
            nu=uniform_hit(alpha,cue)
            residents=pub.bank
            hits={g:cue.column(residents[g].get(slot,())) for g in pub.frames}
            for owner in by_slot[slot]:
                if owner==info['start']:continue
                q=owner,slot
                if q not in result:
                    result[q]=[]
                witness=menu.ledger.at(owner,slot,pub.key[1]-1)
                inc_value=residents.get(info['start'],{}).get(slot,())
                feat=dict(slot=slot,act=link.action,owner_hit=hits[owner],
                          owner_conflicts=int(bool(residents[owner].get(slot)) and not hits[owner]),
                          inc_hit=cue.column(inc_value),inc_known=int(bool(inc_value)),
                          shared=sum(hits.values())/max(1,len(hits)),unique=int(sum(hits.values())==1),
                          witnessed=cue.column(witness.value) if witness else 0,
                          recent=cue.column(pub.recent.get(slot,())),explicit_here=cue.column(pub.current.get(slot,())),
                          age=1./max(1,pub.key[1]-pub.created[owner]),noise=nu)
                result[q].append(Test(i,info['ids'].index(owner),info['ids'].index(info['start']),
                                      info['ids'],cue,nu,feat))
    return result


def role_features(test,role):
    f=dict(test.fields)
    f['referent_role']=role
    for k in ('slot','act','owner_hit','owner_conflicts','inc_hit','inc_known','shared','unique','witnessed'):
        f[role+'_'+k]=test.fields[k]
    return f


def role_of(test,idx):
    return 'owner' if idx==test.owner else 'incumbent' if idx==test.inc else 'other'


def fit(samples):
    from sklearn.feature_extraction import DictVectorizer
    x,y,weights=zip(*samples,strict=True)
    if len(set(y))<2:
        raise ValueError('No estimable binary return channel in this fitting split.')
    vec=DictVectorizer()
    head=LogisticRegression(C=1.,solver='lbfgs',max_iter=1000,tol=1e-9).fit(
        vec.fit_transform(x),y,sample_weight=weights)
    return vec,head


def paired_priors(menu,weights):
    result={i:np.asarray(menu.priors[menu.pub.key,i]['p']) for i in range(len(menu.pub.links))}
    for group in menu.pairs:
        prior=pair.probabilities(group,weights,True)
        for i,p in zip(group.positions,(prior.sum(axis=1),prior.sum(axis=0)),strict=True):
            result[i]=p
    return result


def probe(test,prior,oldp,head):
    vec,reg=head
    roles=('owner','incumbent','other')
    theta=expit(reg.decision_function(vec.transform([role_features(test,role) for role in roles])))
    lookup=dict(zip(roles,theta,strict=True))
    hit=np.array([lookup[role_of(test,k)] for k in range(len(prior))])
    clean=np.stack((1.-hit,hit))*prior
    nu=np.array([1.-test.noise,test.noise])
    joint=.75*clean+.25*nu[:,None]*prior
    mass=joint.sum(axis=1)
    post=joint/mass[:,None]
    g,c=test.owner,test.inc
    gap=post[1,g]-post[1,c]
    licensed=(post[1].argmax()==g and gap>.25 and prior[g]-prior[c]<=.25 and oldp[g]-oldp[c]<=.25)
    delta=float(gap) if licensed else 0.
    b=run.prev.identity.binary.Probe(test.clue,test.ids,post,np.array([test.ids[c],test.ids[g] if licensed else test.ids[c]]),
                                     np.array([0.,delta]))
    expected=float(clean[1,g]-clean[1,c]) if licensed else 0.
    noise=float(test.noise*(prior[g]-prior[c])) if licensed else 0.
    assert abs(mass[1]*delta-(.75*expected+.25*noise))<1e-12
    return b,dict(clean=expected,noise=noise,clean_hit=float(clean[1].sum()),mass=float(mass[1]),
                  old_prior=float(oldp[g]-oldp[c]),prior=float(prior[g]-prior[c]),gap=float(gap),
                  owner_hit=float(hit[g]),inc_hit=float(hit[c]),licensed=bool(licensed))


def merged(old,new):
    if new.delta[1]<=.25:
        return old
    if old is None:
        return new
    assert old.ids==new.ids
    n=len(old.predicted)
    post=np.repeat(old.posterior,2,axis=0)
    delta=np.repeat(old.delta,2)
    pred=np.repeat(old.predicted,2)
    for iy in range(n):
        # An existing corroborated binding retains precedence on that exact branch.
        if old.delta[iy]<=.25:
            j=2*iy+1
            post[j]=new.posterior[1]
            delta[j]=new.delta[1]
            pred[j]=new.predicted[1]
    return run.prev.identity.binary.Probe(Crossed(old.field,new.field),old.ids,post,pred,delta)


def assess(tests,menu,priors,channel,q):
    details={}
    for t in tests.get(q,[]):
        details[t.i]=probe(t,priors[t.i],np.asarray(menu.priors[menu.pub.key,t.i]['p']),channel)
    return details


def plan(menu,channel,pair_weights,anchor):
    tests=candidates(menu)
    priors=paired_priors(menu,pair_weights)
    arms={}
    for q in sorted(set(tests)|{anchor}):
        details=assess(tests,menu,priors,channel,q)
        records=[d for _,d in details.values()]
        arms[q]=dict(q=q,slot=q[1],links=len(records),peak=max([d['gap'] for d in records if d['licensed']]+[0.]),
                     clean_gain=sum(d['clean'] for d in records),noise_gain=sum(d['noise'] for d in records),
                     clean_licenses=sum(d['clean_hit'] for d in records if d['licensed']),
                     noise_licenses=sum(t.noise for t in tests.get(q,[]) if details[t.i][1]['licensed']),
                     backed=sum(d['licensed'] for d in records),tests=len(records))
    # The alternative must be actionable by this fitted decoder for a positive response.
    alt=[q for q,v in arms.items() if q!=anchor and v['backed']]
    if not alt:return [arms[anchor]]
    best=min(alt,key=lambda q:(-(.75*arms[q]['clean_gain']+.25*arms[q]['noise_gain']),q))
    return [arms[anchor],arms[best]]


def evaluate_at(menu,q,params,channel):
    w,writer,margin=params
    opt,design=menu.at(q)
    probes,_=pair.propose(opt,menu.pairs,w,writer,design,margin,True)
    old=probes.copy()
    tests=candidates(menu)
    details=assess(tests,menu,paired_priors(menu,w),channel,q)
    for i,(b,_) in details.items():
        both=merged(old.get(i),b)
        if both is not None:probes[i]=both
    return opt,probes,old,details
