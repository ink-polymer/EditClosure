"""Public field predicates and a calibrated binary observation model for Frames."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import edit_closure_frames_referring as referring


WORDS = re.compile(r"[^\W_]+", re.UNICODE)
TEXT_FIELDS = {'name','dst_city','or_city','seat','accommodation','str_date','end_date','amenities'}
STOP = {'any','all','yes','no','one','two','three','none','true','false','hotel','city','flight',
        'room','business trip','vacation','dontcare','unknown'}
THRESHOLD = .25


@lru_cache(maxsize=65536)
def words_of(token):
    negative,value = json.loads(token)
    if negative or not isinstance(value,str) or value in STOP or len(value)<3 or value.startswith('$'):
        return ()
    words=tuple(WORDS.findall(value.casefold()))
    return words if any(w.isalpha() for w in words) else ()


def lexicon(vocabulary):
    result=defaultdict(lambda:defaultdict(set))
    for s,values in vocabulary.items():
        if s in TEXT_FIELDS:
            for value in values:
                for token in value:
                    words=words_of(token)
                    if words:
                        result[s][words].add(token)
    return {s:dict(d) for s,d in result.items()}


def mentions(pub,index):
    # Match both train vocabulary and visible resident values, including
    # newly introduced names. Never enumerate the hidden historical values.
    out=[]
    for text in (pub.text,pub.previous_text):
        words=WORDS.findall(text.casefold())
        spans={}
        for i in range(len(words)):
            for n in range(1,min(12,len(words)-i)+1):
                spans.setdefault(tuple(words[i:i+n]),i)
        found=defaultdict(dict)
        for s,d in index.items():
            for k in d.keys() & spans.keys():
                for token in d[k]:
                    found[s][token]=spans[k]
        for frame in pub.bank.values():
            for s,vals in frame.items():
                if s not in TEXT_FIELDS:
                    continue
                for token in vals:
                    k=words_of(token)
                    if k in spans:
                        found[s][token]=spans[k]
        out.append(found)
    return out


@lru_cache(maxsize=65536)
def number(token):
    negative,value=json.loads(token)
    if negative or not isinstance(value,str) or re.fullmatch(r'\d+(?:\.\d+)?',value) is None:
        return None
    return float(value)


@dataclass
class Test:
    link: int
    address: tuple
    kind: str
    tokens: frozenset
    pivot: float | None
    sign: int
    x: dict

    def hit(self, report):
        if self.pivot is None:
            return not self.tokens.isdisjoint(report)
        return any(n is not None and self.sign*(n-self.pivot)>0 for n in map(number,report))


def name_tokens(found,slot,position,size):
    values=found.get(slot,{})
    if size>1 and len(set(values.values()))==size:
        offset=sorted(set(values.values()))[position]
        return frozenset(v for v,k in values.items() if k==offset)
    return frozenset(values)


def tests(pub, prior, probs, index):
    if not pub.links:
        return {}
    now,last=mentions(pub,index)
    ids=prior[2]
    ordered=defaultdict(list)
    for i,link in enumerate(pub.links):
        ordered[link.action].append(i)
    comparison={s:sign for s,sign,pattern in referring.COMPARE if re.search(pattern,pub.text)}
    available=defaultdict(list)
    for f,s in pub.menu:
        available[s].append(f)
    out=defaultdict(list)
    for i,link in enumerate(pub.links):
        positions=ordered[link.action]
        pos=positions.index(i)
        for s,fs in available.items():
            current=name_tokens(now,s,pos,len(positions))
            previous=name_tokens(last,s,pos,len(positions))
            hints=[('typed',link.cues.get(s,())),('turn_field',pub.mentions.get(s,())),
                   ('turn_text',current),('preceding_offer',previous),('resident_user_value',pub.recent.get(s,()))]
            kind,tokens=next(((k,frozenset(v)) for k,v in hints if v),('',frozenset()))
            prices={f:number(pub.bank[f][s][0]) for f in fs if len(pub.bank[f].get(s,()))==1}
            for f in fs:
                predicate=kind
                pivot=None
                sign=comparison.get(s,0)
                if sign and predicate not in ('typed','turn_field'):
                    others=[v for j,v in prices.items() if j!=f and v is not None]
                    if others:
                        pivot=max(others) if sign>0 else min(others)
                        predicate='relative_value'
                if not predicate:
                    continue
                shadow=pub.bank[f].get(s,())
                test=Test(i,(f,s),predicate,tokens,pivot,sign,{})
                peers=[test.hit(pub.bank[g].get(s,())) for g in fs if g!=f]
                test.x={'kind':predicate,'field':s,'action':link.action,
                        'kind_field':predicate+'/'+s,'action_kind':link.action+'/'+predicate,
                        'has_resident':bool(shadow),'resident_hit':test.hit(shadow),
                        'peer_hit_fraction':sum(peers)/max(len(peers),1),
                        'public_frequency':len(tokens),'source_prior':float(probs[i,ids.index(f)]),
                        'latest':f==pub.frames[-1],'recent':1/(1+pub.key[1]-pub.created[f]),
                        'mpnet_similarity':pub.similarity.get(f,0.),'n_offers':np.log1p(len(fs)),
                        'group_size':len(positions),'position':pos/max(1,len(positions)-1)}
                out[f,s].append(test)
    return dict(out)


def observation_features(x,is_source):
    # Shared base logit and source-specific correction; partial pooling
    # regularizes rare (field, discourse-act) combinations.
    return {**x,'is_source':int(is_source),
            **{'source/'+k:v for k,v in x.items() if is_source}}


def fit_channel(rows):
    vec=DictVectorizer()
    x=vec.fit_transform([observation_features(t.x,good) for t,good,_,_ in rows])
    clf=LogisticRegression(C=.6,max_iter=1500,random_state=737)
    clf.fit(x,[int(hit) for _,_,hit,_ in rows],sample_weight=[w for *_,w in rows])
    if clf.n_iter_.max()>=clf.max_iter:
        raise ValueError('Incomplete channel fit')
    return vec,clf


def rates(model, probes):
    vec,clf=model
    x=[observation_features(t.x,source) for t in probes for source in (False,True)]
    return clf.predict_proba(vec.transform(x))[:,1].reshape(-1,2)


@lru_cache(maxsize=30000)
def background(alphabet,tokens,pivot,sign):
    predicate=Test(0,(),'',tokens,pivot,sign,{})
    return sum(predicate.hit(v) for v in alphabet)/len(alphabet)


@dataclass
class ResponseTest:
    test: Test
    miss_source: float
    hit_source: float

    def factor(self, hit):
        b,a=self.miss_source,self.hit_source
        return a/b if hit else (1.-a)/(1.-b)


def channels(model, menu, vocabulary):
    qs=[q for q in menu if menu[q]]
    if not qs:
        return {}
    probes=[t for q in qs for t in menu[q]]
    result=defaultdict(list)
    for t,(other,own) in zip(probes,rates(model,probes),strict=True):
        alphabet=tuple(vocabulary.get(t.address[1],((),)))
        noise=background(alphabet,t.tokens,t.pivot,t.sign)
        # Clipping is a numerical safeguard for the trained logistic model.
        b,a=np.clip(.75*np.array([other,own])+.25*noise,1e-8,1-1e-8)
        result[t.address].append(ResponseTest(t,b,a))
    return dict(result)


def posterior(prior, column, multiplier):
    row=prior.copy()
    row[column]*=multiplier
    return row/row.sum()


def move(prior,post,inc):
    winner=int(np.argmax(post))
    gap=post[winner]-post[inc]
    # An eligible rebinding must cross the original decision margin as a
    # result of this response. This includes contrary evidence at the incumbent.
    return (winner,float(gap)) if winner!=0 and winner!=inc and gap>THRESHOLD and prior[winner]-prior[inc]<=THRESHOLD else (inc,0.)


def value(q, sensors, ids, ps, refs, pub):
    total=0.
    f=ids.index(q[0])
    for sensor in sensors:
        i=sensor.test.link
        p=ps[i]
        own=p[f]
        prob=own*sensor.hit_source+(1.-own)*sensor.miss_source
        inc=ids.index(refs[i])
        for hit,mass in ((True,prob),(False,1.-prob)):
            post=posterior(p,f,sensor.factor(hit))
            win,delta=move(p,post,inc)
            if not delta:
                continue
            if (pub.links[i].action=='request_compare' and any(j!=i and l.action=='request_compare'
                      and refs[j]==ids[win] for j,l in enumerate(pub.links))):
                continue
            # The released source metric ignores null-labeled references.
            # Predicting the null ID earns zero even when it is the true class.
            total+=mass*(post[win] if ids[inc]==0 else delta)
    return total
