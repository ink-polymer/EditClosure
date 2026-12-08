"""Choose a row of the last public offer list, then test a property on either competing frame."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer

from . import edit_closure_frames_offer_constraints as offers
from . import edit_closure_frames_referring as referring
from . import edit_closure_frames_owner_clue as owner
from . import edit_closure_frames_repair as repair


DEICTIC = re.compile(r"\b(?:this|that|these|those|same|book it|sounds? (?:good|great)|the package|another (?:option|city)|go with)\b")
ORDINAL = re.compile(r"\b(first|second|third|last|former|latter)\s+(?:(?:travel|hotel|flight)\s+)?(?:one|offer|option|package|choice|trip)s?\b")
STOP = {"true","false","yes","no","any","hotel","none","dontcare","-1"}
IDENTIFIERS = set(referring.IDENTIFIERS) | {"gst_rating","n_adults","budget"}


@lru_cache(maxsize=32768)
def position(text,token):
    word=offers.words(token)
    if len(word)<2 or word in STOP:
        return None
    # Integers of one or two digits can denote e.g. a date, party size or hotel class.
    if word.isdecimal() and len(word)<3:
        return None
    m=re.search(r"(?<!\w)"+re.escape(word).replace(r"\ ",r"[\W_]+")+r"(?!\w)",text)
    return m.start() if m else None


def displayed(pub, wizard, writes, previous_turn):
    """Use only public write destinations and literal mention order, never target reference ids."""
    explicit,_=repair.offer_groups(wizard) if wizard is not None else ({},{})
    tagged=set(explicit)&set(pub.frames)
    attributes=defaultdict(dict)
    located=defaultdict(dict)
    sources=tagged if tagged else set(pub.frames)
    text=pub.previous_text
    for s,events in writes.items():
        if s not in IDENTIFIERS:
            continue
        for e in events:
            if e.turn==previous_turn and e.speaker=="wizard" and e.destination in sources and e.value:
                attributes[e.destination][s]=tuple(sorted(set(attributes[e.destination].get(s,()))|set(e.value)))
    for g in sources:
        for s,values in pub.bank.get(g,{}).items():
            if s not in IDENTIFIERS:
                continue
            for token in values:
                off=position(text,token)
                if off is not None:
                    located[g][s,token]=off
        for s,values in attributes[g].items():
            for token in values:
                off=position(text,token)
                if off is not None:
                    located[g][s,token]=off
    aliases=Counter(item for positions in located.values() for item in positions)
    starts={}
    for g,positions in located.items():
        distinct=[off for item,off in positions.items() if aliases[item]==1]
        if distinct:
            starts[g]=min(distinct)
            for (s,v),off in positions.items():
                if s not in attributes[g]:
                    values=pub.bank[g].get(s,())
                    if values:
                        attributes[g][s]=values
    offered=sorted(tagged or starts.keys())
    # In the published text we must locate every listed option to claim an exact ordinal.
    ordered=(sorted(offered,key=starts.get) if offered and all(g in starts for g in offered)
             and len({starts[g] for g in offered})==len(offered) else [])
    return {g:attributes[g] for g in offered},ordered


def select_offers(pub, attrs, order):
    if not attrs:
        return {}
    result={}
    for i,ref in enumerate(pub.links):
        group=[j for j,r in enumerate(pub.links) if r.action==ref.action]
        ordinal=ORDINAL.search(pub.text)
        if ordinal and len(group)==1:
            j=referring.NUMBER[ordinal[1]]
            if -len(order)<=j<len(order):
                result[i]=(order[j],"ordinal")
            continue
        def match_count(g):
            return sum(bool(set(v)&set(attrs[g].get(s,()))) for s,v in ref.cues.items() if s in IDENTIFIERS)
        matches={g:match_count(g) for g in attrs};maximum=max(matches.values())
        named=[g for g,v in matches.items() if v==maximum and v>0]
        if len(named)==1:
            result[i]=(named[0],"attribute")
            continue
        if len(group)>1 and len(group)==len(order) and (ref.action=="request_compare" or referring.PLURAL.search(pub.text)):
            result[i]=(order[group.index(i)],"listed_group")
            continue
        if len(group)>1:
            continue
        if ref.action!="request_compare" and len(attrs)>=2:
            for slot,sign,pattern in offers.COMPARISONS:
                if not re.search(pattern,pub.text,re.I):
                    continue
                numbers={g:[offers.numeric(v) for v in a.get(slot,())] for g,a in attrs.items()}
                if any(len(v)!=1 or v[0] is None for v in numbers.values()):
                    continue
                vals={g:sign*v[0] for g,v in numbers.items()}
                best=[g for g,v in vals.items() if v==max(vals.values())]
                if len(best)==1:
                    result[i]=(best[0],"extreme");break
        if i not in result and len(attrs)==1 and DEICTIC.search(pub.text):
            result[i]=(next(iter(attrs)),"single_offer")
    return result


@dataclass(frozen=True)
class Signature:
    selected: frozenset
    competing: frozenset

    def column(self, value):
        a=bool(self.selected.intersection(value or ()))
        b=bool(self.competing.intersection(value or ()))
        return 1 if a and not b else 2 if b and not a else 0


@dataclass
class Question:
    i:int
    target:int
    incumbent:int
    q:tuple
    witness:Signature
    features:dict


def candidates(pub, attrs, order, priors):
    menu=set(pub.menu)
    questions=defaultdict(list)
    claims=select_offers(pub,attrs,order)
    for i,(target,reason) in claims.items():
        info=priors[pub.key,i];inc=info["start"]
        if not inc or target==inc:
            continue
        for slot,value in attrs[target].items():
            rival=attrs.get(inc,{}).get(slot,pub.bank.get(inc,{}).get(slot,()))
            a=frozenset(v for v in value if owner.affirmative(v))
            b=frozenset(v for v in rival if owner.affirmative(v))
            if not a or not b or a&b:
                continue
            signature=Signature(a,b)
            for reader in (target,inc):
                q=(reader,slot)
                if q not in menu:
                    continue
                f=dict(slot=slot,act=pub.links[i].action,reason=reason,read_target=(reader==target),
                       number_of_offers=min(4,len(attrs)),both_published=slot in attrs.get(inc,{}),
                       locally_selected=bool(a.intersection(pub.bank.get(target,{}).get(slot,()))),
                       recent=pub.key[1]-1==pub.created.get(reader),similarity=pub.similarity.get(reader,0.))
                questions[q].append(Question(i,target,inc,q,signature,f))
    return questions


def role(test, label):
    return "target" if label==test.target else "incumbent" if label==test.incumbent else "other"


def design(t,r):
    return {**t.features,"role":r,**{r+"_"+k:v for k,v in t.features.items() if k!="similarity"}}


@dataclass
class Channel:
    vec:DictVectorizer
    weights:np.ndarray

    @classmethod
    def fit(cls, samples):
        if not samples:
            return None
        xs,y,ws=zip(*samples,strict=True)
        vec=DictVectorizer()
        x=vec.fit_transform(xs); y=np.asarray(y); ws=np.asarray(ws);p=x.shape[1]
        def loss(v):
            w=v.reshape(p,3)
            logit=x@w
            prob=softmax(logit,axis=1)
            nll=-ws@np.log(prob[np.arange(len(y)),y])+v@v/2
            prob[np.arange(len(y)),y]-=1.
            return nll,(x.T@(prob*ws[:,None])+w).ravel()
        optimum=minimize(loss,np.zeros(p*3),jac=True,method="L-BFGS-B",options={"ftol":1e-12,"maxiter":400})
        if not optimum.success:
            raise ArithmeticError(optimum.message)
        return cls(vec,optimum.x.reshape(p,3))

    def conditional(self,t,ids):
        roles=["target","incumbent","other"]
        table=softmax(self.vec.transform([design(t,r) for r in roles])@self.weights,axis=1)
        return np.asarray([table[roles.index(role(t,g))] for g in ids])


@lru_cache(maxsize=8192)
def noise(signature, alphabet):
    return np.bincount([signature.column(v) for v in alphabet],minlength=3)/len(alphabet)


def evaluate(test, p, old, ids, cond, nu):
    clean=cond.T*p
    joint=.75*clean+.25*nu[:,None]*p
    mass=joint.sum(axis=1)
    post=joint/mass[:,None]
    g=ids.index(test.target);c=ids.index(test.incumbent)
    y=1 if test.q[0]==test.target else 2
    gain=post[y,g]-post[y,c]
    # An incumbent-side rival match must positively identify the OTHER published
    # value. Missing, mixed and unrelated values never trigger an exclusion.
    ok=bool(np.argmax(post[y])==g and gain>.25 and max(old[g]-old[c],p[g]-p[c])<=.25 and
            cond[g,y]>cond[c,y])
    delta=np.zeros(3);delta[y]=gain if ok else 0.
    predicted=np.full(3,ids[c]);predicted[y]=ids[g] if ok else ids[c]
    probe=owner.run.prev.identity.binary.Probe(test.witness,ids,post,predicted,delta)
    return probe,dict(clean_gain=float(clean[y,g]-clean[y,c]) if ok else 0.,
                 noise_gain=float(nu[y]*(p[g]-p[c])) if ok else 0.,peak=float(delta[y]),
                 clean_licenses=float(clean[y].sum()) if ok else 0.,noise_licenses=float(nu[y]) if ok else 0.,
                 margin=float(gain),observed_class=y)
