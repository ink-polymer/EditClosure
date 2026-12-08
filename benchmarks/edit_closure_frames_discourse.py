"""Resolve indirect references from public offer history before purchasing a field."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction import DictVectorizer

from . import edit_closure_frames_challenger as engine
from . import edit_closure_frames_native as native
from . import edit_closure_frames_repair as repair


@lru_cache(maxsize=32768)
def phrase(token):
    neg, val = json.loads(token)
    return val.casefold() if not neg and isinstance(val,str) and len(val)>2 and any(c.isalpha() for c in val) else ''


@lru_cache(maxsize=32768)
def pattern(text):
    return re.compile(r'(?<!\w)'+re.escape(text)+r'(?!\w)')


def position(text, token):
    word = phrase(token)
    match = pattern(word).search(text) if word else None
    return match.start() if match else -1


def history(turns, public):
    """Only past write destinations, past schema keys, and the visible wizard text."""
    last, events = {}, Counter()
    last_batch = []
    parents = {}
    for t,turn in enumerate(turns[:public.key[1]]):
        parents.update((f['frame_id'], f['frame_parent_id']) for f in turn['labels']['frames'])
        if turn['author']!='wizard':
            continue
        tagged,_=repair.offer_groups(turn)
        batch = [f for f in tagged if f in public.frames]
        if batch:
            last_batch=batch
        for f in batch:
            last[f]=t
            events[f]+=1
    freq=Counter((s,v) for f in public.frames for s,vs in public.bank[f].items() for v in vs)
    profiles={}
    for f in public.frames:
        clues=[]
        for s,vs in public.bank[f].items():
            for v in vs:
                now=position(public.text,v)
                previous=position(public.previous_text,v)
                written=v in public.mentions.get(s,())
                if (written or now>=0 or previous>=0) and freq[s,v]<len(public.frames):
                    clues.append((s,v,now,previous,written,freq[s,v]))
        profiles[f]=clues
    return last,events,last_batch,parents,profiles


def frame_features(public, prepared, link_index, context):
    last,events,batch,parents,profiles=context
    _,prior,locks,_=prepared
    ids=prior[2]
    raw=engine.binding.source_table(prior,True)[link_index]
    start=locks[True][1][link_index]
    link=public.links[link_index]
    n=len(ids)-1
    text=public.text
    ordinal = re.search(r'\b(first|second|third|last|latter|former)\s+(?:one|option|package|offer|hotel|trip|flight|choice)\b',text)
    ord_index = {'first':0,'former':0,'second':1,'third':2,'last':-1,'latter':-1}.get(ordinal[1] if ordinal else '')
    positional = [f for f in public.frames if any(c[3]>=0 and c[5]==1 for c in profiles[f])]
    positional.sort(key=lambda f:min(c[3] for c in profiles[f] if c[3]>=0 and c[5]==1))
    order=positional or batch
    chosen=order[ord_index] if ord_index is not None and order and ord_index<len(order) else None
    multi=bool(re.search(r'\b(?:each|both|all|compare|either)\b',text))
    earlier=bool(re.search(r'\b(?:previous|original|earlier|before|first|initial)\b',text))
    xs=[]
    for j,f in enumerate(ids):
        clues=profiles.get(f,())
        others=[g for g in ids if g!=f]
        data={'null':f==0,'initial_binding':f==start,
              'prior_gap':float(np.clip(raw[j]-max(raw[ids.index(g)] for g in others),-15,15)),
              'source_position':(j/n if n else 0.),'latest':f==ids[-1], 'first':j==1,
              'age':1/(1+public.key[1]-public.created.get(f,-100)),
              'mpnet_similarity':public.similarity.get(f,0.),'was_offered':f in last,
              'offer_recency':1/(1+public.key[1]-last.get(f,-100)),
              'offer_frequency':float(np.log1p(events[f])),'in_previous_offer_group':f in batch,
              'parent_of_latest':parents.get(ids[-1])==f and f!=0,
              'current_clues':sum(c[2]>=0 or c[4] for c in clues),
              'previous_clues':sum(c[3]>=0 for c in clues),
              'unique_current':sum((c[2]>=0 or c[4]) and c[5]==1 for c in clues),
              'unique_previous':sum(c[3]>=0 and c[5]==1 for c in clues),
              'explicit_ordinal_match':f==chosen,
              'set_query_previous_offer':multi and f in batch, 'earlier_query_first':earlier and j==1}
        # Cross source-dependent evidence with the visible type of reference.
        xs.append({**data,**{link.action+'/'+k:v for k,v in data.items()}})
    return xs


@dataclass(frozen=True)
class Ranker:
    vectorizer: object
    weights: object

    def probabilities(self,xs):
        return softmax(self.vectorizer.transform(xs) @ self.weights)


def fit_ranker(groups):
    features=[x for xs,_ in groups for x in xs]
    v=DictVectorizer()
    x=v.fit_transform(features)
    sizes=np.array([len(xs) for xs,_ in groups])
    offsets=np.r_[0,sizes.cumsum()[:-1]]
    gold=offsets+np.asarray([i for _,i in groups])
    def loss(w):
        score=x @ w
        maxima=np.maximum.reduceat(score,offsets)
        exp=np.exp(score-np.repeat(maxima,sizes))
        norm=np.add.reduceat(exp,offsets)
        err=exp/np.repeat(norm,sizes)
        err[gold]-=1
        return np.sum(maxima+np.log(norm)-score[gold])+2*(w @ w), x.T @ err+4*w
    result=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':800,'ftol':1e-10})
    if not result.success:
        raise ValueError(result.message)
    return Ranker(v,result.x)


@dataclass(frozen=True)
class Witness:
    link: int
    frame: int
    old: int
    slot: str
    token: str
    prior: tuple
    report_features: tuple


def nominate(public,prepared,context,ranker,mode):
    ids=prepared[1][2]
    proposals=[]
    for i,link in enumerate(public.links):
        if link.cues:
            continue
        old=prepared[2][True][1][i]
        xs=frame_features(public,prepared,i,context)
        p=ranker.probabilities(xs)
        for j,f in enumerate(ids):
            if not f or f==old:
                continue
            entries=[]
            for s,v,current,previous,written,freq in context[-1][f]:
                if mode=='current' and current<0 and not written:
                    continue
                # The same resident token on the incumbent provides no distinction.
                if v in public.bank.get(old,{}).get(s,()):
                    continue
                strength=(int(written or current>=0),1/freq,int(previous>=0),len(phrase(v)))
                entries.append((strength,s,v))
            if not entries:
                continue
            strength,s,v=max(entries)
            a,b=float(p[j]),float(p[ids.index(old)])
            three=tuple(np.maximum([a,b,max(0.,1.-a-b)],1e-10))
            proposals.append(Witness(i,f,old,s,v,three,(float(strength[0]),float(strength[1]),
                                     float(strength[2]),float(f in context[2]))))
    return proposals


@dataclass(frozen=True)
class Calibration:
    temperature: float
    bias: object
    match: object

    def probabilities(self,w):
        return softmax(np.log(w.prior)/self.temperature+self.bias)

    def reliability(self,w):
        x=np.array([1.,*w.report_features])
        return float(1/(1+np.exp(-np.clip(x @ self.match,-30,30))))


def calibrate(rows):
    # Every hypothetical read is integrated over the fixed replacement channel.
    # The disjoint calibration fold supplies the real responses for fitting only.
    ps=np.log(np.array([w.prior for w,_,_ in rows]))
    labels=np.asarray([label for _,label,_ in rows])
    masses=np.asarray([mass for _,_,mass in rows])
    def loss(params):
        scale=params[0]
        logits=scale*ps+np.r_[params[1:],0.]
        return np.sum(masses*(logsumexp(logits,axis=1)-logits[np.arange(len(rows)),labels]))+3*np.sum((params-[1,0,0])**2)
    fit=minimize(loss,[1.,0.,0.],method='L-BFGS-B',bounds=[(.33,2.),(-3,3),(-3,3)])
    x=np.array([[1.,*w.report_features] for w,_,_ in rows])
    def match_loss(params):
        z=x @ params
        return np.sum(np.logaddexp(0,z)-masses*z)+np.sum(params**2)
    match=minimize(match_loss,np.zeros(x.shape[1]),method='L-BFGS-B')
    if not fit.success or not match.success:
        raise ValueError((fit.message,match.message))
    return Calibration(1/fit.x[0],np.r_[fit.x[1:],0.],match.x)


@dataclass(frozen=True)
class RoutedModel:
    original: object

    @property
    def classes_(self):
        return self.original.model.classes_

    def transform(self,rows):
        return rows

    def predict_proba(self,rows):
        result=np.empty((len(rows),len(self.classes_)))
        standard=[i for i,r in enumerate(rows) if 'discourse_probs' not in r]
        if standard:
            x=self.original.vectorizer.transform([rows[i] for i in standard])
            result[standard]=self.original.model.predict_proba(x)
        for i,r in enumerate(rows):
            if 'discourse_probs' in r:
                alt,inc,other=r['discourse_probs']
                probs={'alternative':alt,'incumbent':inc,'neither':other}
                result[i]=[probs[label] for label in self.classes_]
        return result

    def rescore(self,public,value,eligible,pending):
        legacy=[pair for pair in eligible if 'discourse_probs' not in pair[0].features]
        current=[pair for pair in eligible if 'discourse_probs' in pair[0].features]
        if legacy:
            current+=self.original.report_gate.rescore(public,value,legacy,
                      [c for c in pending if 'discourse_probs' not in c.features])
        return current


def plan(public,prepared,anchor,read_floor,witnesses,calibration):
    fallback,prior,locks,pending=prepared
    old,original,_=engine.select(fallback,pending,anchor,read_floor)
    cost=sum(c.match_probability*g for c,g in original if g>.25)
    by_address=defaultdict(list)
    for w in witnesses:
        p=calibration.probabilities(w)
        gain=p[0]-p[1]
        if gain<=.25:
            continue
        q=w.frame,w.slot
        reliability=calibration.reliability(w)
        c=engine.Alternative(w.link,w.frame,w.old,q,(w.token,),reliability,{'discourse_probs':tuple(p)})
        by_address[q].append((gain*reliability,c))
    if not by_address:
        return old,prepared,False
    values={q:max(val for val,_ in ws)-(cost if q!=old else 0.) for q,ws in by_address.items()}
    best=max(values,key=values.get)
    if best!=old and values[best]<=read_floor:
        best=old
    extra=[c for _,c in by_address.get(best,())]
    return best,(fallback,prior,locks,[*pending,*extra]),bool(extra)
