"""Use chronological public witnesses to score the same closed five-slot states."""

import argparse
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_binding_diversity as diversity
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_binding_review as review
from . import benchmark_edit_closure_read_value as old
from .edit_closure_entities import VENUE_REFERENCES, canonical, explicit_reference
from .edit_closure_open_spans import visible_prefix
from .edit_closure_route_evidence import REVISION_WORD, ROLE_CUE
from .edit_closure_route_recovery import route_pair
from .edit_closure_venue_evidence import CONFIRM, DECLINE, OFFER


ARMS = ('review_witness','rank_and_review_witness')
WIDTH = 24
NEGATED = re.compile(r'\b(?:not|never|avoid|other than|except|cancel)(?:\s+\w+){0,3}\s+$')


@lru_cache(maxsize=16384)
def contains(text,name):
    return bool(name) and (' '+name+' ') in (' '+text+' ')


@lru_cache(maxsize=2048)
def public_events(prefix,turn):
    return tuple((stamp,user,canonical(text),bool(OFFER.search(text)),bool(REVISION_WORD.search(text)),
                  route_pair(text),tuple(explicit_reference(text,i) for i in range(2)),
                  bool(CONFIRM.search(text)),bool(DECLINE.search(text)))
                 for stamp,user,text in prefix if stamp<=turn and (stamp!=turn or user))


class Witnesses:
    def __init__(self,prefix,turn,names):
        self.turn = turn
        self.names = tuple(frozenset(n for n in g if n) for g in names)
        self.events = public_events(tuple(prefix),turn)
        self.latest = {}
        self.lookup = {}
        self.times = {row[0]:row[2] for row in self.events}

    def strength(self,events):
        return max((1./(1.+self.turn-s) for s in events),default=0.)

    def event_trace(self,name,slot):
        key = name,slot
        if key in self.lookup:
            return self.lookup[key]
        observed, typed, excluded, confirmed, rejected = [],[],[],[],[]
        for i,(stamp,user,text,offer,revision,pair,_,_,_) in enumerate(self.events):
            if not contains(text,name):
                continue
            starts = [m.start() for m in re.finditer(r'(?<!\w)'+re.escape(name)+r'(?!\w)',text)]
            direct = any(ROLE_CUE[slot-3].search(text[max(0,j-55):j]) for j in starts) if slot>=3 else bool(VENUE_REFERENCES[slot].search(text))
            exact_pair = slot>=3 and pair is not None and pair[slot-3]==name
            negated = any(NEGATED.search(text[max(0,j-45):j]) for j in starts)
            observed.append((stamp,user,offer,revision))
            if negated:
                excluded.append(stamp)
            elif direct or exact_pair:
                typed.append(stamp)
            if not user and offer and i+1 < len(self.events):
                n,responded,reply,*_,positive,negative = self.events[i+1]
                unambiguous = sum(contains(text,v) for v in self.names[slot])==1
                if responded and (unambiguous or contains(reply,name)):
                    if negative:
                        rejected.append(n)
                    elif positive:
                        confirmed.append(n)
        result = observed,typed,excluded,confirmed,rejected
        self.lookup[key] = result
        return result

    def binding(self,atom,name,slot,read):
        observed,typed,excluded,confirmed,rejected = self.event_trace(name,slot)
        hit = max(typed,default=-1)
        latest = max((s for s,*_ in observed),default=-1)
        if slot not in self.latest:
            self.latest[slot] = {v:max(self.event_trace(v,slot)[1],default=-1) for v in sorted(self.names[slot])}
        other = max((s for v,s in self.latest[slot].items() if v!=name),default=-1)
        origin = join.signature(atom)
        source = [(s,tag[slot-3]) for s,user,_,_,_,_,tag,*_ in self.events
                  if slot>=3 and user and tag[slot-3] is not None]
        freshest = source[-1][1] if source else -2
        linked_at = atom[1] if isinstance(atom,tuple) else -1
        return [self.strength(s for s,u,_,_ in observed if u),
                self.strength(s for s,u,_,_ in observed if not u),
                self.strength(s for s,_,offer,_ in observed if offer),
                self.strength(s for s,_,_,revision in observed if revision),
                self.strength(typed),self.strength(excluded),self.strength(confirmed),self.strength(rejected),
                other>max(hit,latest),bool(other>=0 and other==self.turn),
                freshest==origin,bool(source and freshest!=origin),
                self.strength(s for s,target in source if target==origin),
                contains(self.times.get(linked_at,''),name),linked_at>=0 and latest>=linked_at,
                contains(self.times.get(read[1],''),name),
                (1./(1.+self.turn-latest)) if latest>=0 else 0.]


def evidence(rows,raw):
    tables = {}
    enriched = []
    for frame,source in rows:
        dialogue,turn = frame.key
        prefix = visible_prefix(raw[dialogue],turn)
        witnesses,cache = {},{}
        cases,additions = [],[]
        for row in frame.scenarios:
            by_slot = tuple(frozenset(name for _,name in pool) for pool in row.pools)
            if by_slot not in witnesses:
                witnesses[by_slot] = Witnesses(prefix,turn,by_slot)
            witness = witnesses[by_slot]
            arrays = []
            for slot,options in enumerate(row.pools):
                values = []
                for atom,name in options:
                    key = by_slot[slot],slot,atom,name,row.field
                    if key not in cache:
                        cache[key] = witness.binding(atom,name,slot,row.field)
                    values.append(cache[key])
                arrays.append(np.asarray(values,dtype=float))
            features = tuple(np.column_stack((x,b)) for x,b in zip(row.features,arrays,strict=True))
            cases.append(replace(row,features=features))
            additions.append(tuple(arrays))
        tables[frame.key] = additions
        enriched.append((replace(frame,scenarios=tuple(cases)),source))
    return enriched,tables


def offers(rows,models,tables,enriched):
    matrix = np.concatenate([x for frame,_ in rows for r in frame.scenarios for x in r.features])
    local = np.c_[np.log(np.clip(models[0].predict(matrix),.01,.99)),np.clip(models[1].predict(matrix),0.,1.)]
    offset = 0
    records = []
    for frame,src in rows:
        groups = []
        for row,observed in zip(frame.scenarios,tables[frame.key],strict=True):
            dim = [len(p) for p in row.pools]
            end = offset+sum(dim)
            profile = np.split(local[offset:end],np.cumsum(dim)[:-1])
            offset = end
            scores = [a[:,0]+(.2*a[:,1] if i>=3 else 0.) for i,a in enumerate(profile)]
            paths = [p for _,p in diversity.distinct(row,scores,WIDTH)]
            base = replace(row,features=tuple(x[:,:x.shape[1]-side.shape[1]] for x,side in zip(row.features,observed,strict=True))) if enriched else row
            weight,before,x,y,clean = diversity.choices(frame,base,profile,paths,src)
            if paths:
                delta = np.asarray([np.concatenate([b[j]-b[0] for b,j in zip(observed,p,strict=True)]) for p in paths])
                x = np.column_stack((x,delta))
            groups.append((weight,before,x,y,clean))
        records.append((frame,groups))
    if offset!=len(matrix):
        raise ValueError('A binding feature was reused or lost')
    return records


def evaluate(base,extra,tables):
    ids = [f.key[0].split(':',1)[-1] for f,_ in base]
    results = [None]*len(base)
    for fold,(fit,test) in enumerate(GroupKFold(n_splits=5).split(base,groups=ids),1):
        inner = {name:[] for name in ARMS}
        halves = list(GroupKFold(n_splits=3).split(fit,groups=[ids[i] for i in fit]))
        for arm,rows in zip(ARMS,(base,extra),strict=True):
            use = arm==ARMS[1]
            for a,b in halves:
                inner[arm].extend(offers([rows[fit[i]] for i in b],join.fit([rows[fit[i]] for i in a]),tables,use))
        for arm,rows in zip(ARMS,(base,extra),strict=True):
            gates = review.fit_verifier(inner[arm])
            held = offers([rows[i] for i in test],join.fit([rows[i] for i in fit]),tables,arm==ARMS[1])
            for i,(f,options) in zip(test,held,strict=True):
                if results[i] is None:
                    results[i] = {'key':f.key,'section':f.section,'endpoints':f.endpoints,
                                  'original':np.sum([o[1] for o in options],axis=0).tolist()}
                delta = np.zeros((len(review.RULES),2))
                for _,_,x,y,_ in options:
                    if not len(x):
                        continue
                    g,h,s = [learner.predict(x) for learner in gates]
                    for k,(risk,bonus,threshold) in enumerate(review.RULES):
                        utility = np.where(s>=-.035,g-risk*np.maximum(h,0.)+bonus*s,-np.inf)
                        p = int(utility.argmax())
                        if utility[p]>threshold:
                            delta[k] += y[p,[0,2]]
                results[i][arm] = {'changes':delta.tolist(),'covered':any(r[4] for r in options)}
        print('chronological nested fold',fold,len(test),'held frames',flush=True)
    return results


def run(args):
    earlier = json.loads(args.review.read_bytes())
    if (earlier['source']!=sha(review.__file__) or earlier['binding_source']!=sha(join.__file__)
            or earlier['reference']!=sha(args.reference)):
        raise ValueError('The fixed reader, addresses, binding pool and baseline must match')
    normal = old.read_split(args.data,'val')[0]
    aliases = old.masked_development(args.data)[0]
    raw = {d['dialogue_id']:d for d in (*normal,*aliases)}
    base = list(join.compile_rows(args))
    enriched,tables = evidence(base,raw)
    records = evaluate(base,enriched,tables)
    result = diversity.summarize(records,earlier,ARMS)
    print('same-pool chronological results',{k:{x:y for x,y in p.items() if x!='rules'} for k,p in result.items()},flush=True)
    atomic_json(args.output,{'arms':result,'records':records,'inputs':{'review':sha(args.review),'reference':sha(args.reference)},
                             'source':sha(__file__)})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','guard','open_model','venues',
                 'reference','review','output'):
        p.add_argument('--'+name.replace('_','-'),dest=name,type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh result path')
    run(args)
