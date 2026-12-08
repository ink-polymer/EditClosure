"""Ground a referring expression before choosing a single corroborating field."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

from . import edit_closure_frames_challenger as engine
from . import edit_closure_frames_discourse as discourse


ORDINAL = re.compile(r'\b(first|second|third|last|original|previous|former|latter)\s+(?:offered\s+)?(?:one|offer|option|package|trip|choice|hotel|flight)\b')
NUMBER = {'first':0,'original':0,'former':0,'second':1,'third':2,'last':-1,'latter':-1,'previous':-2}
PLURAL = re.compile(r'\b(?:both|either|these|those|compare|comparison|two (?:options|offers|packages|trips))\b')
COMPARE = (
    ('price',-1,r'(?:the|that|which) (?:cheaper|cheapest|least expensive|less expensive|most affordable)|(?:is|was) cheaper'),
    ('price',1,r'(?:the|that|which) (?:more expensive|most expensive|pricier)'),
    ('duration',1,r'(?:the|that|which) (?:longest|longer)'),
    ('duration',-1,r'(?:the|that|which) (?:shortest|shorter)'),
    ('category',1,r'(?:the|that|which) (?:nicest|highest.rated|better.rated)'),
)
IDENTIFIERS = {'name','dst_city','or_city','price','category','str_date','end_date','duration','seat'}


@lru_cache(maxsize=32768)
def surface(token):
    neg, value = json.loads(token)
    if neg or not isinstance(value,str) or value.startswith('$') or len(value)<3 or value=='-1':
        return None
    return discourse.pattern(value)


def ordered(positions):
    by_offset=defaultdict(list)
    for f, p in positions.items():
        if p:
            by_offset[min(p)].append(f)
    return [group[0] for _,group in sorted(by_offset.items()) if len(group)==1]


@dataclass
class Query:
    link: int
    old: int
    address: tuple
    token: str
    kind: str
    features: dict


def public_rows(pub, prep, turns):
    if not pub.links:
        return [], []
    context=discourse.history(turns,pub)
    _,_,batch,_,_=context
    ids=prep[1][2]
    frequencies=Counter((s,t) for f in pub.frames for s,ts in pub.bank[f].items() for t in ts)
    clues=defaultdict(list)
    before,now=defaultdict(list),defaultdict(list)
    for f,s in pub.menu:
        if s not in IDENTIFIERS:
            continue
        for token in pub.bank[f].get(s,()):
            pattern=surface(token)
            here=pattern.search(pub.text) if pattern else None
            last=pattern.search(pub.previous_text) if pattern else None
            freq=frequencies[s,token]
            clues[f].append((s,token,here is not None,last is not None,freq))
            if freq==1:
                if last:
                    before[f].append(last.start())
                if here:
                    now[f].append(here.start())
    previous_order=ordered(before)
    displayed=previous_order if len(previous_order)>=2 else list(dict.fromkeys(batch))
    current_order=ordered(now)
    ordinal=ORDINAL.search(pub.text)
    ordinal_frame=None
    if ordinal and displayed and -len(displayed)<=NUMBER[ordinal[1]]<len(displayed):
        ordinal_frame=displayed[NUMBER[ordinal[1]]]
    extremes={}
    for field,sign,pattern in COMPARE:
        if re.search(pattern,pub.text) is None:
            continue
        scope=displayed if len(displayed)>=2 else pub.frames
        numbers={}
        for f in scope:
            tokens=pub.bank[f].get(field,())
            if len(tokens)==1:
                neg,v=json.loads(tokens[0])
                if not neg and isinstance(v,str) and re.fullmatch(r'\d+(?:\.\d+)?',v):
                    numbers[f]=sign*float(v)
        if len(numbers)>=2:
            top=max(numbers.values())
            best=[f for f,v in numbers.items() if v==top]
            if len(best)==1:
                extremes[best[0]]=field
    group_ids=defaultdict(list)
    for i,l in enumerate(pub.links):
        group_ids[l.action].append(i)
    all_rows,queries=[],[]
    for i,l in enumerate(pub.links):
        old=prep[2][True][1][i]
        group=group_ids[l.action]
        p=group.index(i)
        multi=len(group)>1 and bool(PLURAL.search(pub.text) or l.action=='request_compare')
        def member(order):
            return order[p] if multi and len(order)==len(group) else None
        xs=discourse.frame_features(pub,prep,i,context)
        for j,(f,x) in enumerate(zip(ids,xs,strict=True)):
            vals=clues[f]
            typed=sum(bool(set(v)&set(pub.bank.get(f,{}).get(s,()))) for s,v in l.cues.items())
            flags={'ordinal':f==ordinal_frame,'extreme':f in extremes,'set_pos':f==member(current_order),
                   'offered_pos':f==member(displayed),'typed':typed,
                   'now_unique':sum(a and n==1 for _,_,a,b,n in vals),
                   'before_unique':sum(b and n==1 for _,_,a,b,n in vals),
                   'link_index_by_frame_rank':(p/max(len(group)-1,1)-.5)*(j/max(len(ids)-1,1)-.5),
                   'in_recent_set':multi and f in displayed}
            x.update(flags)
            x.update({l.action+'/'+name:v for name,v in flags.items()})
            if not f or f==old:
                continue
            for s,t,here,last,n in vals:
                alt=pub.bank.get(old,{}).get(s,())
                if t in alt:
                    continue
                if t in l.cues.get(s,()):
                    kind='typed'
                elif extremes.get(f)==s:
                    kind='extreme'
                elif flags['set_pos'] and here:
                    kind='ordered_name'
                elif here and n==1 and not l.cues:
                    kind='current_name'
                elif (last or f in batch) and n==1 and alt and not l.cues:
                    kind='ordinal' if flags['ordinal'] else 'ordered_offer' if flags['offered_pos'] else None
                else:
                    kind=None
                if kind:
                    queries.append(Query(i,old,(f,s),t,kind,{'kind':kind,'field':s,'action':l.action,
                           'old_field_known':bool(alt),'field_unique':n==1,'visible_now':here,
                           'previous':last,'ambiguous_group':len(group)>1,'joint_cues':typed}))
        all_rows.append(xs)
    return all_rows,queries


def options(queries, probabilities, ids):
    out=[]
    for w in queries:
        p=probabilities[w.link]
        a,b=p[ids.index(w.address[0])],p[ids.index(w.old)]
        x={**w.features,'alt_prior':float(a),'inc_prior':float(b),'gap':float(a-b),
           'log_prior_ratio':float(np.log(max(a,1e-9)/max(b,1e-9)))}
        out.append((w,x))
    return out


def calibration(rows):
    vec=DictVectorizer()
    x=vec.fit_transform([f for f,_,_,_ in rows])
    y=np.asarray([label for _,label,_,_ in rows])
    mass=np.asarray([m for _,_,m,_ in rows])
    weight=np.asarray([w for *_,w in rows])
    model=LogisticRegression(C=1.,max_iter=1200,random_state=737)
    model.fit(x,y,sample_weight=weight*mass)
    if list(model.classes_)!=[0,1,2]:
        raise ValueError('Insufficient calibration classes')
    match=Ridge(alpha=3.,solver='lsqr').fit(x,mass,sample_weight=weight)
    return vec,model,match


def actions(opts, calibrated, enabled):
    eligible=[(w,x) for w,x in opts if enabled or w.kind in ('typed','current_name')]
    if not eligible:
        return {}
    vec,clf,match=calibrated
    matrix=vec.transform([x for _,x in eligible])
    proposals=defaultdict(dict)
    for (w,_),p,r in zip(eligible,clf.predict_proba(matrix),match.predict(matrix),strict=True):
        if p[0]-p[1]>.25:
            a=engine.Alternative(w.link,w.address[0],w.old,w.address,(w.token,),float(np.clip(r,0,1)),
                                 {'discourse_probs':tuple(map(float,p))})
            value=a.match_probability*(p[0]-p[1])
            old=proposals[w.address].get(w.link)
            if old is None or value>old[0]:
                proposals[w.address][w.link]=(value,a,w.kind)
    return {q:[(a,kind) for _,a,kind in links.values()] for q,links in proposals.items()}


def attach(prep, q, proposals):
    fallback,prior,locked,pending=prep
    # A duplicated old proposal for the same address, link and confirming
    # token must not boost its local posterior twice. Keep its best score
    # in the new-proposal collapse; omit overlapping old evidence below.
    overlaps={(a.link,a.frame) for a,_ in proposals}
    remaining=[]
    for a in pending:
        if a.address!=q:
            remaining.append(a)
            continue
        if (a.link,a.frame) not in overlaps:
            remaining.append(a)
    return fallback,prior,locked,[*remaining,*[a for a,_ in proposals]]


def address_features(q, prior_q, proposals):
    # Cap multiple clues for the same reference at the best forecast.
    risks=defaultdict(list)
    for a,kind in proposals:
        alt,inc,_=a.features['discourse_probs']
        risks[a.link].append(a.match_probability*(alt-inc))
    gain=sum(max(values) for values in risks.values())
    return {'plug_in_gain':gain,'largest':max(max(v) for v in risks.values()),'same_address':q==prior_q,
            'same_frame':q[0]==prior_q[0], 'same_slot':q[1]==prior_q[1],'field':q[1],
            'links':len(risks),**{'evidence/'+kind:1 for _,kind in proposals}}
