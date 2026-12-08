"""Use a nonempty contradiction from the incumbent and public support for a competing source."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import re

from . import edit_closure_frames_antecedent_field as channels
from . import edit_closure_frames_unbound_quote as clauses


ENTITY = {'or_city', 'dst_city', 'name'}
DATE = {'str_date', 'end_date'}
NUMBER = {'price','budget','duration','n_adults','n_children','category','gst_rating'}
UNKNOWN = {'true','false','unknown','none','any','dontcare',"don't care",'no preference',
           'unspecified','n/a','tbd','?','not sure','-1',''}
QUALIFIED = re.compile(r"\b(?:not|no|except|instead|rather|avoid|under|over|between|around|about|or|"
                       r"least|most|less|more|cheaper|higher|lower|before|after|up to|within)\b|n['’]t\b")
NUMERIC = re.compile(r'(?:usd\s*|\$)?(\d+(?:\.\d+)?)(?:\s*(?:usd|stars?|/10|days?|adults?|children))?')


@lru_cache(maxsize=32768)
def normalized(slot, token):
    neg, raw = json.loads(token)
    if neg or isinstance(raw, bool) or not isinstance(raw,(str,int,float)):
        return None
    value = ' '.join(str(raw).casefold().split())
    if value in UNKNOWN or (value.startswith('$') and slot not in ('price','budget')):
        return None
    if slot in NUMBER:
        m = NUMERIC.fullmatch(value.replace(',', ''))
        return float(m[1]) if m else None
    if slot in DATE:
        value = clauses.native.scalar(slot,value)
        return value if any(value.startswith(month+' ') for month in clauses.native.MONTHS) and re.fullmatch(
            r'[a-z]+ (?:[1-9]|[12]\d|3[01])',value) else None
    if slot in ENTITY and value and value[0].isalnum() and not QUALIFIED.search(value):
        return value
    return None


@dataclass(frozen=True)
class Check:
    slot: str
    predicate: clauses.Property

    def column(self, report):
        actual = [normalized(self.slot,v) for v in report]
        wanted = {normalized(self.slot,v) for v in self.predicate.tokens} - {None}
        if wanted.intersection(actual) or any(clauses.typed.matches(t, tuple(report)) for t in self.predicate.tests):
            return 1
        # Missing, negative, unparsable and underspecified values do not refute
        # a source. Every component must be comparable to the public predicate.
        return 2 if actual and all(v is not None for v in actual) else 0


def descriptions(pub, link):
    exact = {s:frozenset(v for v in values if normalized(s,v) is not None)
             for s,values in link.cues.items()}
    predicates = {s:(clauses.Property(v,frozenset()),'explicit') for s,v in exact.items() if v}
    if len(pub.links)==1 and not QUALIFIED.search(pub.text):
        for s,prop in clauses.properties(pub.text,pub.bank).items():
            if s not in ENTITY|DATE|NUMBER:
                continue
            positive = frozenset(v for v in prop.tokens if normalized(s,v) is not None)
            if s not in predicates and len(positive)+len(prop.tests)==1:
                predicates[s] = clauses.Property(positive,prop.tests), 'utterance'
    return predicates


def build(rec, priors):
    pub, past, labels = rec[0].original[0]
    assert past is labels is None
    if not pub.links:
        return {}
    profiles = {f: dict(pub.bank.get(f, {})) for f in pub.frames}
    recent = {}
    for slot, events in rec[3][0].items():
        for e in events:
            if e.turn >= pub.key[1]:
                raise ValueError('Incomplete turn supplied as a write')
            if e.destination in profiles and e.value and (e.destination,slot) in pub.menu:
                profiles[e.destination][slot] = e.value
                recent[e.destination, slot] = e.turn
    legal = set(pub.menu)
    result = defaultdict(list)
    for i, link in enumerate(pub.links):
        info = priors[pub.key, i]
        inc = info['start']
        if not inc:
            continue
        for slot, (p, kind) in sorted(descriptions(pub, link).items()):
            q = inc, slot
            if q not in legal:
                continue
            field = Check(slot, p)
            matches = [f for f in pub.frames if f != inc and (f,slot) in legal
                       and field.column(profiles[f].get(slot, ())) == 1]
            for target in matches:
                features = dict(slot=slot, act=link.action, reason=kind, read_target=False,
                    origin='incumbent_contradiction', both_menus=False, competitors=len(matches),
                    inc_public=field.column(profiles[inc].get(slot, ())), same_value=bool(p.tokens),
                    explicit=kind=='explicit', last_turn_write=(recent.get(q)==pub.key[1]-1),
                    target_age=1/(pub.key[1]-pub.created[target]),
                    inc_age=1/(pub.key[1]-pub.created[inc]),
                    similarity=float(pub.similarity.get(target,0.)))
                result[q].append(channels.Question(i,target,inc,q,field,features))
    return dict(result)
