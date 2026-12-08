"""Attach visible offer descriptions to historical frame identities before a paid read."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import re

import numpy as np

from . import edit_closure_frames_repair as repair


@lru_cache(maxsize=65536)
def terms(text):
    return frozenset(re.findall(r"[\w]+(?:[.'-][\w]+)*",text.casefold()))


@lru_cache(maxsize=65536)
def literal(token):
    no,value=json.loads(token)
    if no or not isinstance(value,str) or value.startswith('$') or value=='-1':return frozenset()
    return terms(value)


@dataclass(frozen=True)
class Quote:
    time: int
    offer: int
    full: tuple
    detail: tuple
    unique: bool


def clauses(text):
    # Keep decimals intact, including prices and hotel ratings.
    return [s.strip() for s in re.split(r'[;!?\n]+|(?<!\d)\.(?=\s)|\s+(?:or|alternatively|whereas)\s+',text,flags=re.I) if s.strip()] or [text]


def public_quotes(turns, stop):
    seen=set(); quotes=[]; user=''
    for t,turn in enumerate(turns[:stop]):
        # Only structural IDs and public write arguments are accessed here.
        ids={row['frame_id'] for row in turn['labels']['frames']}
        born=ids-seen;seen.update(ids)
        if turn['author']=='user':
            user=turn['text'];continue
        tagged,_=repair.offer_groups(turn)
        owners=sorted((born|set(tagged))&ids)
        if not owners:continue
        text=turn['text']; parts=clauses(text)
        claims={f:{literal(v) for s,values in tagged.get(f,{}).items() if s!='id' for v in values if literal(v)} for f in owners}
        specific={f:[] for f in owners}
        for sentence in parts:
            words=terms(sentence)
            matched=[f for f in owners if any(val<=words for val in claims[f])]
            if len(matched)==1:specific[matched[0]].append(sentence)
        for f in owners:
            detail=' '.join(specific[f]) if specific[f] else text
            quotes.append(Quote(t,f,(user,text),(user,detail),bool(specific[f] or len(owners)==1)))
    return quotes


def quote_design(case, q, quotes, vectors, separate):
    pub,ids,pos,_,start,fields,_=case
    field=fields[q[1]]
    offered=defaultdict(list)
    for quote in quotes:
        if quote.time >= pub.key[1]:break
        if quote.offer in ids:offered[quote.offer].append(quote)
    response_words=[tuple(literal(token) for token in (value or ()) if literal(token)) for value in field.values]
    current=terms(pub.text)
    atoms=[]; factors=[]; differentiated=[]
    for f in ids:
        docs=offered[f]
        if not docs:
            atoms.append(np.zeros((len(response_words),4)));factors.append([0.]*7);differentiated.append(False);continue
        keys=[d.detail if separate else d.full for d in docs]
        similarity=np.array([vectors[k]@pub.embedding for k in keys])
        age=np.array([1/(pub.key[1]-d.time) for d in docs]); lexical=[terms(k[1]) for k in keys]
        overlap=np.array([len(current&v)/max(1,len(current|v)) for v in lexical])
        best=int(np.argmax(similarity)); most=int(np.argmax(age))
        hit=np.array([[float(any(w<=words for w in vals)) for vals in response_words] for words in lexical])
        supports=np.column_stack((hit.max(axis=0),hit[best],hit[most],(hit*age[:,None]).max(axis=0)))
        atoms.append(supports)
        factors.append([similarity[best],similarity[most],max(overlap),overlap[best],max(age),np.log1p(len(docs)),1.])
        differentiated.append(any(d.full!=d.detail for d in docs))
    hit=np.stack(atoms); stats=np.array(factors)
    own=ids.index(q[0]);inc=ids.index(start)
    attrs=np.array([[r['explicit'],r['visible'],r['previous'],r['mentions'],r['empty']] for r in field.rows],float)
    z=[]
    for i in range(len(ids)):
        scores=np.r_[stats[i],stats[i]-stats[inc],i==own]
        val=np.column_stack((hit[i],hit[i]-hit[inc],hit[own],attrs))
        z.append(np.column_stack((val,(val[:,:,None]*scores).reshape(len(attrs),-1))))
    return np.stack(z),dict(quoted=sum(bool(offered[f]) for f in ids),clause_specific=sum(differentiated))
