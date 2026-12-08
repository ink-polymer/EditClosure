"""Reconstruct indexed historical fields from typed, publicly visible writes."""

from collections import defaultdict
from dataclasses import dataclass, replace
import json

import numpy as np
from scipy.special import softmax
from . import edit_closure_frames_repair as repair


@dataclass(frozen=True)
class Write:
    turn: int
    speaker: str
    destination: int
    value: tuple


def history(turns, stop, alias, forms):
    slots=defaultdict(list)
    parents={}
    for t,turn in enumerate(turns[:stop]):
        for f in turn['labels']['frames']:
            parents[f['frame_id']]=f['frame_parent_id']
        tagged,free=repair.offer_groups(turn)
        for frame,raw in [*tagged.items(),(0,free)]:
            for s,v in forms.fields(repair.normalize(raw,alias)).items():
                if v:
                    slots[s].append(Write(t,turn['author'],frame,v))
    return slots,parents


def ancestors(frame,parents):
    seen={frame}
    while (frame:=parents.get(frame)) and frame not in seen:
        seen.add(frame)
    return seen


def candidate(pub,q,past,parents):
    f,s=q
    start=pub.created[f]
    original=pub.bank[f].get(s,())
    lineage=ancestors(f,parents)-{f}
    table=defaultdict(dict)
    table[original]['resident']=1.
    table[()]['empty']=1.
    for e in past.get(s,()):
        # Mark rather than assume ownership of unaddressed writes.
        a=table[e.value]
        tag=('self' if e.destination==f else 'parent' if e.destination in lineage else
             'unbound' if e.destination==0 else 'other')
        epoch='birth' if e.turn==start else 'before' if e.turn<start else 'after'
        for key in ('any',tag,e.speaker,tag+'/'+e.speaker,epoch,epoch+'/'+e.speaker,tag+'/'+epoch):
            a['count/'+key]=min(6,a.get('count/'+key,0)+1)
            a['near_birth/'+key]=max(a.get('near_birth/'+key,0.),1/(1+abs(start-e.turn)))
            a['recent/'+key]=1/(pub.key[1]-e.turn)
    for g in lineage:
        v=pub.bank.get(g,{}).get(s,())
        if v:
            table[v]['ancestor_resident']=1.
    for g in pub.frames:
        v=pub.bank[g].get(s,())
        if v and v in table:
            table[v]['resident_count']=table[v].get('resident_count',0)+1
    values=list(table)+[None]
    design=[]
    for v in values:
        attrs=table[v] if v is not None else {'unavailable':1.}
        row={**attrs,**{s+'/'+k:a for k,a in attrs.items()},
             'unset_prediction':float(not original),'schema_age':np.log1p(pub.key[1]-start),
             'options':np.log1p(len(values)), 'field':s}
        if v is not None:
            row['multi_atom']=len(v)>1
            for token in v:
                neg,word=json.loads(token)
                if neg:
                    row[s+'/negation']=1.
                if s in ('n_adults','n_children','category','gst_rating') or (
                    isinstance(word,str) and (word.startswith('$') or word=='-1')):
                    row[s+'/value/'+str(word)]=1.
        # Features of the unknown target and the existing value predict when
        # the menu fails or abstention is preferable.
        if v==original or v is None:
            tag='existing/' if v==original else 'unknown/'
            row[tag+'field']=s
            row[tag+'observed']=bool(original)
            row[tag+'options']=np.log1p(len(values))
        design.append(row)
    return values,design


def reconstruct(pub,head,past,parents):
    bank={f:d.copy() for f,d in pub.bank.items()}
    items=[(q,*candidate(pub,q,past,parents)) for q in pub.menu]
    x=[row for _,_,rows in items for row in rows]
    scores=head.vectorizer.transform(x) @ head.weights
    offset=0
    for (f,s),values,rows in items:
        p=softmax(scores[offset:offset+len(rows)])
        offset+=len(rows)
        best=int(p.argmax())
        proposal=values[best]
        if proposal is None or p[best]-p[0]<=.02:
            continue
        if proposal:
            bank[f][s]=proposal
        else:
            bank[f].pop(s,None)
    assert offset==len(scores)
    return replace(pub,bank=bank)
