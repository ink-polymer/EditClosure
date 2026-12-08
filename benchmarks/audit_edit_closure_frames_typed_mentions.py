"""Training-only coverage of numeric and date predicates extracted from visible turns."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
import re

from experiments.io import atomic_json,sha
from . import benchmark_edit_closure_frames_reply_clause as work
from . import edit_closure_frames_native as native

WORDS={'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10}
NUMBER=r'(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)'
COUNT=r'(?:'+NUMBER+'|'+'|'.join(WORDS)+')'
MONTH=r'(?:'+'|'.join(sorted(native.MONTH_ALIASES,key=len,reverse=True))+')'


def numeric(s):
    s=s.lower().replace(',','')
    try:
        return float(WORDS[s] if s in WORDS else s)
    except (TypeError,ValueError):
        return None


def extract(text):
    """Build tests before choosing an address. No value vocabulary or gold snapshot is needed."""
    t=text.casefold().replace('–','-')
    predicates=set()
    for token,slot in ((r'(?:adults?|grown[ -]?ups?)','n_adults'),(r'(?:children|child|kids?)','n_children'),
                       (r'(?:days?)','duration'),(r'(?:stars?)','category')):
        for m in re.finditer(r'(?<![\w.])('+COUNT+r')\s*[- ]?\s*'+token+r'\b',t):
            predicates.add((slot,'number',numeric(m[1])))
    for m in re.finditer(r'(?<![\w.])('+NUMBER+r')\s*(?:/\s*10\b|out of (?:10|ten)\b)',t):
        predicates.add(('gst_rating','number',numeric(m[1])))
    for m in re.finditer(r'(?<![\w.])('+NUMBER+r')(?!\d|[.,]\d)',t):
        left,right=t[max(0,m.start()-35):m.start()],t[m.end():m.end()+24]
        money=bool(re.search(r'(?:\$|usd)\s*$|(?:costs?|price|priced)\s*(?:is|of|at|would be|:)?\s*$',left)
                   or re.match(r'\s*(?:usd|dollars?)\b',right))
        budget=bool(re.search(r'(?:budget|spend|afford|up to|ballpark)\s*(?:is|of|about|around|:)?\s*\$?\s*$',left)
                    or re.match(r'\s*to spend\b',right))
        if budget or money:
            predicates.add(('budget' if budget else 'price','number',numeric(m[1])))
    for g in (r'\b('+MONTH+r')\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b',
              r'\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?('+MONTH+r')\b'):
        for m in re.finditer(g,t):
            month,day=(m[1],m[2]) if m[1] in native.MONTH_ALIASES else (m[2],m[1])
            if 1<=int(day)<=31:
                for slot in ('str_date','end_date'):
                    predicates.add((slot,'date',native.MONTH_ALIASES[month]+' '+str(int(day))))
    for m in re.finditer(r'\b(?:on|until|from|leave|return|back)\s+(?:on\s+)?(?:the\s+)?(\d{1,2})(?:st|nd|rd|th)\b',t):
        if 1<=int(m[1])<=31:
            for slot in ('str_date','end_date'):
                predicates.add((slot,'day',int(m[1])))
    return predicates


@lru_cache(maxsize=32768)
def matches(test,values):
    slot,kind,expected=test
    for token in values:
        neg,v=json.loads(token)
        if neg or not isinstance(v,(str,int,float)):
            continue
        text=str(v).strip().casefold()
        if kind=='number':
            match=re.fullmatch(r'(?:usd\s*|\$)?('+NUMBER+r')(?:\s*(?:usd|stars?|/10|days?))?',text)
            if match and numeric(match[1])==expected:
                return True
        else:
            clean=native.scalar(slot,text)
            m=re.fullmatch(r'('+MONTH+r') (\d{1,2})',clean)
            if m and ((kind=='date' and clean==expected) or (kind=='day' and int(m[2])==expected)):
                return True
    return False


def main():
    args=work.base.arguments()
    corpus,_,split,_=work.run.base.prev.inputs(args)
    reader=work.run.base.prev.read_json
    original=reader(work.PARENT/'remaining-actions-rank-fit.json')
    prior=reader(work.PARENT.parent/'edit_closure_frames_reply_clause_20261206'/'clause-oracle.json')
    old_clauses={(tuple(r['key']),r['position']) for r in prior['rows']}
    stats=Counter()
    types=defaultdict(Counter)
    details=[]
    dialogues=set()
    for r in original['rows']:
        key=tuple(r['key'])
        d,t=key
        if d not in split['dialogues']['rank_fit']:
            raise ValueError('A diagnostic reference left the training split')
        turns=corpus[d]['turns']
        previous=next((z['text'] for z in reversed(turns[:t]) if z['author']=='wizard'),'')
        now=extract(turns[t]['text'])
        then=extract(previous)
        past=turns[t-1]['labels']['frames']
        active=native.menu(past)
        # Counterfactual reads are used only for scoring public predicates.
        target,start=r['target'],r['start']
        real=[]
        false=[]
        unique=[]
        for term in sorted(now|then):
            observed=[f for f,s in active if s==term[0] and matches(term,native.read_log(past,(f,s)))]
            if start in observed:
                continue
            if target in observed:
                real.append(term)
                if len(observed)==1:
                    unique.append(term)
            if any(f!=target for f in observed):
                false.append(term)
        wrong=target!=start
        existing=(key,r['i']) in old_clauses or any(v['correct'] for v in r['levels'].values())
        fresh=bool(real) and not existing
        stats.update(references=1,wrong=wrong,wrong_with_typed_support=wrong and bool(real),
                     unique_support=bool(unique),newly_covered_errors=fresh,
                     unique_new_errors=fresh and bool(unique),correct_with_false_candidate=not wrong and bool(false))
        if fresh:
            dialogues.add(d)
        for field in {v[0] for v in real}:
            types[field].update(supported=1,new=fresh)
        details.append({'key':key,'position':r['i'],'wrong':wrong,'old_support':existing,
                        'correct_tests':real,'unique':unique,'false_tests':false})
    report={'scope':'rank_fit hypothesis discovery; public text extraction, privileged coverage scoring',
            'model':sha(__file__),'summary':dict(stats),'new_dialogues':len(dialogues),
            'slots':{s:dict(c) for s,c in types.items()},'rows':details}
    atomic_json(args.output/'typed-text-coverage.json',report)
    print(dict(stats),'new dialogues',len(dialogues),flush=True)


if __name__=='__main__':
    main()
