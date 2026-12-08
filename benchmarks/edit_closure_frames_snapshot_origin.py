"""Recover publicly witnessed writers at fork time for single-field source nominations."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import benchmark_frames_report_owner as owner


@dataclass(frozen=True)
class Origin:
    writer: int
    turn: int
    value: tuple


class PublicWrites(dict):
    def __init__(self, writes, turns):
        super().__init__(writes)
        # Only keys in completed public snapshots are examined. An interval ends as
        # soon as its field disappears, even if the same literal appears again.
        spans = defaultdict(list)
        active = set()
        for t,turn in enumerate(turns):
            keys = {(frame['frame_id'],slot) for frame in turn['labels']['frames'] for slot in frame['info']}
            for cell in keys-active:
                spans[cell].append([t,t])
            active=keys
            for cell in active:
                spans[cell][-1][1]=t
        self.presence=dict(spans)


class Ledger:
    def __init__(self, pub, local):
        events, self.parents = local
        self.birth = pub.created
        self.stop = pub.key[1]
        self.events = defaultdict(list)
        self.presence = events.presence
        self.writers = defaultdict(set)
        for slot, writes in events.items():
            for w in writes:
                if not w.turn < self.stop:
                    raise ValueError('A public write must precede the current turn.')
                if not w.destination or not w.value:
                    continue
                self.events[w.destination,slot].append(Origin(w.destination,w.turn,w.value))
                self.writers[slot,w.value].add(w.destination)
        # Cache lives only as long as this public prefix.
        self.at = lru_cache(None)(self._at)

    def _at(self,f,slot,cutoff):
        birth = self.birth.get(f)
        if birth is None or cutoff<birth:
            return None
        since=next((a for a,b in reversed(self.presence.get((f,slot),())) if a<=cutoff<=b),None)
        if since is None:
            return None
        for event in reversed(self.events.get((f,slot),())):
            if since<=event.turn<=cutoff:
                return event
        parent = self.parents.get(f)
        if since==birth and parent and parent!=f:
            # Public order is ambiguous for two siblings/edits within one turn.
            # Inheritance uses only strictly earlier parent writes.
            return self.at(parent,slot,birth-1)
        return None


def catalog(pub, ledger, slot):
    captures = {}
    for f in pub.frames:
        if (f,slot) in pub.menu:
            captures[f] = ledger.at(f,slot,ledger.stop-1)
    support = defaultdict(set)
    for f,z in captures.items():
        if z:
            support[z.value].add(f)
            if z.writer in pub.frames:
                support[z.value].add(z.writer)
    for (s,v), writers in ledger.writers.items():
        if s==slot:
            support[v].update(writers.intersection(pub.frames))
    return captures,support


def address_score(pub, q, tab, infos):
    captures,support = tab
    f,s = q
    z = captures.get(f)
    values = {v for v in (pub.bank[f].get(s),z.value if z else None) if v}
    if not values or not support:
        return 0.
    total = 0.
    for link,info in zip(pub.links,infos,strict=True):
        incumbent = info['start']; distribution = dict(zip(info['ids'],info['p'],strict=True))
        best=0.
        for v in values:
            alternatives = support.get(v,set())-{incumbent}
            if not alternatives:
                continue
            mass=sum(distribution[i] for i in alternatives)
            distinct=incumbent not in support[v]
            inherited=bool(z and z.value==v and z.writer!=f)
            cue=bool(set(v).intersection(link.cues.get(s,())))
            best=max(best,mass*(1-mass)*(1+distinct+inherited+2*cue)/len(alternatives))
        total+=best
    return total


def options(rec, initial, assets, prior):
    frame,_,_,local = owner.study.design.public_record(rec)
    pub,history,truth = frame.original[0]
    assert history is truth is None and initial in pub.menu
    chosen=[initial]
    if not pub.links:return [dict(q=initial,tests={})]
    infos=[prior[pub.key,i] for i in range(len(pub.links))]
    ledger=Ledger(pub,local)
    tables={s:catalog(pub,ledger,s) for s in {s for _,s in pub.menu}}
    ranks=[(address_score(pub,q,tables[q[1]],infos),q) for q in pub.menu if q!=initial]
    if ranks:
        score,q=min(ranks,key=lambda item:(-item[0],item[1]))
        if score>0:chosen.append(q)
    k=owner.prev.base.run.partition(pub.key[0])
    result=[]
    for q in chosen:
        f,s=q;captures,support=tables[s]
        tests={}
        alpha=assets[5].get(s,{()})
        field=owner.prev.identity.field_values(pub,q,local,assets[4][k][0],alpha)
        for i,(link,info) in enumerate(zip(pub.links,infos,strict=True)):
            ids,p,start=info['ids'],np.array(info['p']),info['start']
            assert ids==[0,*pub.frames] and info['fold']==k
            allowed=np.array([[bool(v and g and g!=start and g in support.get(v,())) for v in field.values] for g in ids])
            if not allowed.any():continue
            x=[]
            for j,g in enumerate(ids):
                z=captures.get(g)
                cols=[]
                for v in field.values:
                    own=bool(v and z and z.value==v)
                    written=bool(v and g in ledger.writers.get((s,v),()))
                    producer=bool(v and captures.get(f) and captures[f].value==v and captures[f].writer==g)
                    fresh=bool(v and z and z.turn>=pub.created.get(f,ledger.stop) and own)
                    role=np.array([own,written,producer,own and z.writer!=g,own and z.writer==g,
                                   allowed[j,field.column(v)],fresh,
                                   bool(v and g and v==pub.bank[g].get(s)),g==start,g==f,g==0],dtype=float)
                    visible=np.array([1.,bool(v and set(v).intersection(link.cues.get(s,()))),
                                      bool(v and v==pub.bank[f].get(s)),len(support.get(v,()))==1,
                                      link.action=='switch_frame',link.action=='request_compare',
                                      link.action in ('affirm','negate'),v is None,not v],dtype=float)
                    cols.append(np.outer(role,visible).ravel())
                x.append(cols)
            tests[i]=dict(c=field,ids=ids,start=ids.index(start),p=p,h=field.background,nu=field.noise,
                          allowed=allowed,x=np.asarray(x))
        result.append(dict(q=q,tests=tests))
    return result


def proposals(opt, coef):
    probes={}; gain=0.; peak=0.
    for i,t in opt['tests'].items():
        channel=owner.route.donor.channel.predict(t['x'],t['h'],coef)
        joint=t['p'][:,None]*(.75*channel+.25*t['nu'])
        mass=joint.sum(axis=0);post=joint.T/mass[:,None]
        cols=np.arange(len(mass)); winner=post.argmax(axis=1);inc=t['start']
        gap=post[cols,winner]-post[:,inc]
        legal=t['allowed'][winner,cols] & (gap>.25) & (t['p'][winner]-t['p'][inc]<=.25)
        delta=np.where(legal,gap,0.)
        probes[i]=owner.prev.identity.binary.Probe(t['c'],t['ids'],post,
                      np.where(legal,np.asarray(t['ids'])[winner],t['ids'][inc]),delta)
        gain+=float(mass@delta);peak=max(peak,float(delta.max()))
    return probes,dict(gain=gain,peak=peak,slot=opt['q'][1],links=len(probes))
