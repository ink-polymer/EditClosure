"""Contrast the wording of one public request against each possible historical referent."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
from scipy.special import softmax

from . import edit_closure_frames_antecedent_field as quote
from . import edit_closure_frames_fork_roles as learner
from . import audit_edit_closure_frames_typed_mentions as quantities

WORDS = re.compile(r"[a-z0-9]+")
ENTITIES = {"dst_city","or_city","name"}
IGNORED = {"true","false","any","yes","no","none","unknown","hotel","package","trip","not","business"}
NEGATIVE = re.compile(r"\b(?:instead of|rather than|other than|not|except|excluding|anything but)(?:\s+the|\s+one|\s+in|\s+to|\s+from|\s+at){0,4}\s*$")
ORIGIN = re.compile(r"\b(?:from|departing|leaving|out of)(?:\s+from)?\s*$")
DEST = re.compile(r"\b(?:to|in|visit|visiting|for)\s*$")
CHOOSE = re.compile(r"\b(?:want|choose|take|prefer|like|book|select|go with)(?:\s+the|\s+that|\s+to|\s+in){0,4}\s*$")
TOPIC = {
    "choose": r"\b(?:choose|prefer|like|take|book|go with|select)\b",
    "revise": r"\b(?:instead|rather|change|what if|how about|another|actually)\b",
    "compare": r"\b(?:compare|difference|cheaper|lower|both|each|either)\b",
    "question": r"\?|\b(?:is there|does|can you|what|which)\b",
    "accept": r"\b(?:yes|sure|lets|let's|sounds|please do|do it)\b",
}
TOPIC = {k:re.compile(v) for k,v in TOPIC.items()}


@lru_cache(maxsize=65536)
def lexical_spans(slot, literal, text):
    phrase=quote.offers.words(literal)
    if len(phrase)<2 or phrase in IGNORED: return ()
    pieces=phrase.split()
    # Short or numeric values require a semantic unit (party size, stars, dates, etc.).
    if all(v.isdigit() for v in pieces):return ()
    tokens=tuple(WORDS.finditer(text))
    found=[]
    for j in range(len(tokens)-len(pieces)+1):
        words=[m[0] for m in tokens[j:j+len(pieces)]]
        exact=words==pieces
        if not exact:
            if slot not in ENTITIES or len(pieces)!=1 or min(len(words[0]),len(phrase))<5:continue
            a,b=words[0],phrase
            if abs(len(a)-len(b))==1:
                longer,shorter=(a,b) if len(a)>len(b) else (b,a)
                close=any(longer[:k]+longer[k+1:]==shorter for k in range(len(longer)))
            else:
                close=quote.offers.close_name(a,b)
            if not close:continue
        start=tokens[j].start(); prefix=text[max(0,start-60):start]
        if NEGATIVE.search(prefix):role="rejected"
        elif ORIGIN.search(prefix):role="from"
        elif DEST.search(prefix):role="to"
        elif CHOOSE.search(prefix):role="chosen"
        else:role="named"
        found.append((start,role,"exact" if exact else "typo"))
    return tuple(found)


def utterance_rows(pub, events, infos):
    """Only the resident public profile and completed public writes may explain a phrase."""
    if not pub.links:return []
    profiles={f:dict(pub.bank.get(f,{})) for f in pub.frames}
    for s,seq in events.items():
        for w in seq:
            assert w.turn<pub.key[1]
            if w.destination in profiles and w.value and (w.destination,s) in pub.menu:
                profiles[w.destination][s]=w.value
    texts=[pub.text,pub.previous_text]
    typed=[quantities.extract(t) for t in texts]
    matches=defaultdict(set)
    by_offset=defaultdict(set)
    for f,profile in profiles.items():
        for s,vals in profile.items():
            for block,text in enumerate(texts):
                for v in vals:
                    for off,role,sp in lexical_spans(s,v,text):
                        key=(block,off,role,sp)
                        matches[f].add((s,key));by_offset[key].add(f)
                for pred in typed[block]:
                    if pred[0]==s and quantities.matches(pred,vals):
                        key=(block,pred,"quantity","exact")
                        matches[f].add((s,key));by_offset[key].add(f)
    intents=[k for k,e in TOPIC.items() if e.search(pub.text)]
    names=sorted({o for b,o,role,sp in by_offset if b==0 and isinstance(o,int) and role!="rejected"})
    rows=[]
    for i,link in enumerate(pub.links):
        info=infos[pub.key,i];peers=[j for j,x in enumerate(pub.links) if x.action==link.action]
        index=peers.index(i)
        designs=[]
        for f in info["ids"]:
            feats=Counter()
            for s,(block,off,relation,spelling) in matches[f]:
                competing=len(by_offset[block,off,relation,spelling])
                prefix="request" if block==0 else "reply"
                feat=prefix+"/"+s+"/"+relation
                feats[feat]+=1/competing
                feats[prefix+"/grounded"]+=1/competing
                feats[prefix+"/"+spelling]+=1/competing
                if relation in ("to","from") and s in ("dst_city","or_city"):
                    agrees=(relation=="from")== (s=="or_city")
                    feats[prefix+("/direction_agrees" if agrees else "/direction_conflicts")]+=1/competing
                if block==0 and len(names)==len(peers) and off==names[index]:
                    feats["matching_mention_position"]+=1/competing
            profile=profiles.get(f,{})
            for slot,vals in link.cues.items():
                if not profile.get(slot):continue
                kind="agreement" if set(vals).intersection(profile[slot]) else "conflict"
                feats["reference_argument/"+kind]+=1
                feats[slot+"/"+kind]+=1
            # Competing options may fit the same phrase. Their lexical evidence is
            # discounted above; recency and the frozen reader provide further context.
            feats["incumbent"]=int(f==info["start"])
            feats["unresolved"]=int(f==0)
            feats["embedding_similarity"]=float(pub.similarity.get(f,0))
            feats["recency"]=1/(pub.key[1]-pub.created[f]) if f else 0.
            feats["latest"]=int(bool(f) and pub.created[f]==max(pub.created.values()))
            x=dict(feats)
            for cue in [link.action,*intents]:
                x.update({cue+"/"+k:v for k,v in feats.items()})
            designs.append(x)
        rows.append(designs)
    return rows


@dataclass
class TrainingReference:
    ids: list
    design: list
    prior: np.ndarray
    target: int


def tilt(prior, scores):
    p=np.asarray(prior,float)
    if not np.all(np.isfinite(scores)) or np.any(p<0) or not np.isclose(p.sum(),1):
        raise ValueError("Invalid reference model")
    log=np.full(len(p),-np.inf)
    log[p>0]=np.log(p[p>0])+np.asarray(scores)[p>0]
    return softmax(log)
