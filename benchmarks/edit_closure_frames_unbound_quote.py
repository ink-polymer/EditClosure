"""Resolve an anaphor to a public text clause before deciding which historical record owns it."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import re

from . import edit_closure_frames_antecedent_field as tagged
from . import edit_closure_frames_quoted_offers as quotes
from . import edit_closure_frames_field_test as names
from . import edit_closure_frames_native as native
from . import audit_edit_closure_frames_typed_mentions as typed


@dataclass(frozen=True)
class Property:
    tokens: frozenset
    tests: frozenset

    def matches(self,v):
        return bool(self.tokens.intersection(v or ())) or any(typed.matches(t,v or ()) for t in self.tests)


@dataclass(frozen=True)
class Contrast:
    wanted: Property
    rival: Property

    def column(self,v):
        a=self.wanted.matches(v);b=self.rival.matches(v)
        return int(a and not b)+2*int(b and not a)


def properties(text,bank):
    found=defaultdict(set);conditions=defaultdict(set)
    for attrs in bank.values():
        for slot,tokens in attrs.items():
            if slot in tagged.IDENTIFIERS:
                found[slot].update(v for v in tokens if tagged.position(text,v) is not None)
    for t in typed.extract(text):
        conditions[t[0]].add(t)
    return {s:Property(frozenset(found[s]),frozenset(conditions[s]))
            for s in found.keys()|conditions.keys() if found[s] or conditions[s]}


def clause_for(pub,clauses,i):
    act=pub.links[i].action
    group=[j for j,r in enumerate(pub.links) if r.action==act]
    m=tagged.ORDINAL.search(pub.text)
    if m and len(group)==1:
        j=tagged.referring.NUMBER[m[1]]
        return (j%len(clauses),"ordinal") if -len(clauses)<=j<len(clauses) else (None,None)
    match=[sum(w.matches(vals) for s,vals in pub.links[i].cues.items()
               if (w:=c.get(s)) is not None) for c in clauses]
    if max(match)>0 and match.count(max(match))==1:
        return match.index(max(match)),"attribute"
    if len(group)>1 and len(clauses)==len(group) and (act=="request_compare" or tagged.referring.PLURAL.search(pub.text)):
        return group.index(i),"listed_group"
    if len(group)==1 and len(clauses)>1 and act!="request_compare":
        for slot,sign,pattern in tagged.offers.COMPARISONS:
            if not re.search(pattern,pub.text,re.I):
                continue
            nums=[]
            for c in clauses:
                prop=c.get(slot)
                if not prop:break
                values={t[2] for t in prop.tests if t[1]=="number"}
                values.update(a for t in prop.tokens if (a:=tagged.offers.numeric(t)) is not None)
                if len(values)!=1:break
                nums.append(sign*next(iter(values)))
            if len(nums)==len(clauses) and nums.count(max(nums))==1:
                return nums.index(max(nums)),"extreme"
    if len(group)==1 and len(clauses)==1 and tagged.DEICTIC.search(pub.text):
        return 0,"single_offer"
    return None,None


def candidates(rec,corpus,priors):
    pub=rec[0].original[0][0]
    if not pub.links or not pub.previous_text:
        return {}
    clauses=[p for cut in quotes.clauses(pub.previous_text) if (p:=properties(cut,pub.bank))]
    if not clauses:
        return {}
    d,t=pub.key
    turns=corpus[d]["turns"]
    prev=next(j for j in range(t-1,-1,-1) if turns[j]["author"]=="wizard")
    assert pub.previous_text==turns[prev]["text"].casefold()
    writes=rec[3][0]
    announced={(e.destination,s) for s,events in writes.items() for e in events if e.turn==prev and e.destination}
    result=defaultdict(list)
    menu=set(pub.menu)
    for i,ref in enumerate(pub.links):
        index,reason=clause_for(pub,clauses,i)
        if index is None:continue
        c=clauses[index]
        info=priors[pub.key,i];inc=info["start"]
        if not inc:continue
        for slot,want in sorted(c.items()):
            alternative=[p[slot] for j,p in enumerate(clauses) if j!=index and slot in p]
            incval=pub.bank.get(inc,{}).get(slot,())
            rival_tokens=set().union(*(p.tokens for p in alternative))
            if incval and not want.matches(incval):
                rival_tokens.update(v for v in incval if tagged.owner.affirmative(v))
            rival=Property(frozenset(rival_tokens-want.tokens),
                           frozenset().union(*(p.tests for p in alternative))-want.tests)
            if not rival.tokens and not rival.tests:continue
            sig=Contrast(want,rival)
            for target in pub.frames:
                if target==inc:continue
                profile=pub.bank.get(target,{})
                agrees=sum(prop.matches(profile.get(s,())) for s,prop in c.items() if s!=slot)
                current=int(want.matches(profile.get(slot,())))
                for reader in (target,inc):
                    q=(reader,slot)
                    if q not in menu or q in announced:continue
                    # A third value or an empty return cannot veto the incumbent.
                    f=dict(slot=slot,act=ref.action,reason=reason,read_target=reader==target,
                           number_of_offers=min(4,len(clauses)),both_published=False,
                           locally_selected=current,recent=pub.key[1]-1==pub.created.get(reader),
                           similarity=pub.similarity.get(reader,0.),other_matches=min(3,agrees),
                           target_known=slot in profile,inc_known=bool(incval),rival_in_text=bool(alternative),
                           agreement_with_prior=float(info["p"][info["ids"].index(target)]))
                    result[q].append(tagged.Question(i,target,inc,q,sig,f))
    return result
