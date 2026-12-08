"""Two observable properties of one field in an answer to a preceding offer."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np
from scipy.special import softmax
from . import benchmark_frames_within_descriptor as run

ACTIONS = ('inform','affirm','negate','request')
roles = run.fit.model.roles


@lru_cache(maxsize=65536)
def identity(atom):
    _, value = json.loads(atom)
    return None if value is None or value in ('-1','?','') else json.dumps(value,sort_keys=True)


@dataclass(frozen=True)
class Query:
    address: tuple
    cue: frozenset
    offer: frozenset
    support: tuple
    priority: float

    def column(self, value):
        return self.support.index(int(bool(self.cue.intersection(value))) +
                                  2*int(any(identity(v) in self.offer for v in value)))


def questions(frame, local):
    pub=frame.original[0][0]
    use=[i for i,l in enumerate(pub.links) if l.action in ACTIONS]
    if not use:
        return {}
    cue=defaultdict(set); partner=defaultdict(set)
    for i in use:
        for s,v in pub.links[i].cues.items():
            cue[s].update(a for a in v if identity(a) is not None)
    # Explicit fields written in the immediately preceding wizard turn are
    # public, including an accepted or rejected offer not repeated by the user.
    for slot,events in local[0].items():
        for e in reversed(events):
            assert e.turn < pub.key[1]
            if e.turn < pub.key[1]-1:
                break
            if e.speaker=='wizard':
                partner[slot].update(v for a in e.value if (v:=identity(a)) is not None)
    ids=frame.original[2][1][2]
    result={}
    for q in pub.menu:
        owner,slot=q
        c=frozenset(cue[slot]); w=frozenset(partner[slot])
        if not (c or w):
            continue
        # A multi-valued field may satisfy both tests. If every cue implies
        # offer agreement a cue-only outcome is impossible.
        support=[0]
        if c and any(identity(a) not in w for a in c):
            support.append(1)
        if w:support.append(2)
        if c and w:support.append(3)
        idx=ids.index(owner)
        pri=max(frame.ordering[1][i][idx] for i in use)
        priority=(1+bool(c)+bool(c and w))*(.2+4*pri*(1-pri))
        result[q]=Query(q,c,w,tuple(support),float(priority))
    return result


def design(rec,q,i):
    frame,_,_,(events,parents)=rec
    pub=frame.original[0][0];ids=frame.original[2][1][2];owner,slot=q.address
    last={}
    for event in events.get(slot,()):
        if event.destination:
            last[event.destination]=event
    src=np.asarray(ids); oi=ids.index(owner)
    def tag(value):return q.support[q.column(value)]
    resident=np.array([tag(pub.bank.get(f,{}).get(slot,())) for f in ids])
    trace=np.array([tag(last[f].value) if f in last else -1 for f in ids])
    was_partner=np.array([f in last and last[f].speaker=='wizard' and last[f].turn==pub.key[1]-1 for f in ids])
    support=np.asarray(q.support)
    answer=np.column_stack((support&1,support>>1,support==3))
    flags=np.array([1.,bool(q.cue),bool(q.offer),slot in pub.current,was_partner[oi],
                    *(roles.FAMILY.get(slot)==a for a in roles.FAMILIES)])
    public=np.column_stack(((answer[:,None,:]*flags[None,:,None]).reshape(len(support),-1),
                            support==resident[oi],support==trace[oi],
                            (support[:,None]==resident[None,1:]).mean(axis=1)))
    start=frame.original[2][2][True][1][i]
    action=pub.links[i].action
    source=[]
    for j,f in enumerate(ids):
        relations=np.array([1.,f==owner,f==start,f==0,bool(f and f==parents.get(owner)),
                            bool(f and owner==parents.get(f)),was_partner[j],
                            *(action==a for a in ACTIONS)])
        profile=np.column_stack((answer,support==resident[j],support==trace[j],
                                 (support==resident[j])&(resident[j]!=resident[oi])))
        source.append((profile[:,None,:]*relations[None,:,None]).reshape(len(support),-1))
    return public,np.asarray(source)


def probe(rec, query, priors, heads, alphabet):
    if not query:
        return {},0.
    frame=rec[0];pub=frame.original[0][0];ids=list(frame.original[2][1][2])
    nu=np.bincount([query.column(v) for v in alphabet],minlength=len(query.support))/len(alphabet)
    opts={};benefit=0.
    for i,link in enumerate(pub.links):
        if link.action not in ACTIONS:continue
        row=priors[pub.key,i];p=np.asarray(row['p']);c=ids.index(row['start'])
        x,z=design(rec,query,i)
        mass=softmax(x@heads[0])
        joint=.75*run.model.balance(p,mass,z@heads[1])+.25*(p[:,None]*nu)
        posterior=(joint/joint.sum(axis=0)).T
        np.testing.assert_allclose(posterior.T@(.75*mass+.25*nu),p,atol=1e-9)
        acts=[run.prev.base.exp.field.move(p,v,c) for v in posterior]
        delta=np.array([d for _,d in acts])
        opts[i]=run.prev.identity.binary.Probe(query,ids,posterior,[ids[a] for a,_ in acts],delta)
        for k,(a,d) in enumerate(acts):
            if d>.25:
                benefit+=joint[a,k]-(joint[c,k] if ids[c] else 0.)
    return opts,float(benefit)
