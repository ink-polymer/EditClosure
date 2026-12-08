"""Ground a reference in candidate-specific phrases without opening a historical field."""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
from scipy.special import softmax

from . import edit_closure_frames_fork_roles as roles


@lru_cache(maxsize=32768)
def spans(literal, text):
    phrase = roles.literal(literal).strip()
    if not phrase or phrase.isdigit():
        return ()
    out = []
    for m in re.finditer(r'(?<!\w)' + re.escape(phrase) + r'(?!\w)', text):
        prefix = text[max(0, m.start()-45):m.start()]
        rejected = re.search(
            r"\b(?:not|except|instead of|rather than|other than|anything but)"
            r"(?: the| that| in| to| at| one| going| from){0,4}\s+$", prefix)
        out.append((m.start(), m.end(), bool(rejected)))
    return tuple(out)


@dataclass
class Reference:
    key: tuple
    position: int
    fold: int
    prior: np.ndarray
    ids: list
    initial: int
    action: str
    words: tuple
    roles: list


def describe(pub, links):
    text = ' '.join(pub.text.casefold().split())
    profile = {}
    replacements = {}
    for f in pub.frames:
        matches = []
        for slot, values in pub.bank[f].items():
            for value in values:
                for left, right, negative in spans(value, text):
                    matches.append((slot, value, left, right, negative))
                    replacements.setdefault((left, right), set()).add(slot)
        profile[f] = matches
    chunks, end = [], 0
    for (left, right), slots in sorted(replacements.items(), key=lambda pair:(pair[0][0], -pair[0][1])):
        if left >= end:
            chunks.extend((text[end:left], ' field' + sorted(slots)[0] + ' '))
            end = right
    chunks.append(text[end:])
    words = re.findall(r"[a-z]+", ''.join(chunks))
    terms = tuple(sorted(set(words) | {a+' '+b for a,b in zip(words,words[1:])}))
    affirmed = {f: {v[2] for v in ms if not v[4]} for f,ms in profile.items()}
    order = sorted(set().union(*affirmed.values()))
    out = []
    for i,(link,info) in enumerate(zip(pub.links,links,strict=True)):
        positions = [j for j,l in enumerate(pub.links) if l.action == link.action]
        pos = positions.index(i)
        unique = [f for f in pub.frames if affirmed[f] and not any(
            affirmed[f] & affirmed[g] for g in pub.frames if g!=f)]
        role_vectors = []
        for f in info['ids']:
            matches = profile.get(f, [])
            mentions = affirmed.get(f, set())
            vector = {
                'unresolved':f==0, 'incumbent':f==info['start'], 'first':f==pub.frames[0],
                'newest':f==pub.frames[-1], 'affirmed':bool(mentions), 'unique':f in unique,
                'excluded':any(m[4] for m in matches),
                'first_named':bool(order and order[0] in mentions),
                'last_named':bool(order and order[-1] in mentions),
                'same_reference_position':len(order)==len(positions) and order[pos] in mentions,
                'same_annotated_value':any(m[1] in link.cues.get(m[0],()) and not m[4] for m in matches),
                'best_birth_similarity':bool(f and pub.similarity.get(f,-2)==max(pub.similarity.values(),default=-1)),
            }
            role_vectors.append(tuple(k for k,v in vector.items() if v))
        out.append(Reference(pub.key,i,info['fold'],np.asarray(info['p']),info['ids'],info['start'],
                             link.action,terms,role_vectors))
    return out


def features(ref, vocab):
    terms = [w for w in ref.words if w in vocab]
    return [{feature:1. for role in row for feature in
             (role, role+'/act/'+ref.action, *(role+'/words/'+w for w in terms))} for row in ref.roles]


def fit(refs, targets):
    # Count a phrase once per dialogue frame, even when it has several reference labels.
    vocab = Counter(w for words in {r.key:r.words for r in refs}.values() for w in words)
    vocab = frozenset(w for w,n in vocab.most_common(300) if n>=4)
    cases = [roles.Position(r.key,r.position,r.fold,tuple(r.ids),r.ids.index(targets[r.key][r.position]),
                            r.ids.index(r.initial),r.action,r.prior,features(r,vocab)) for r in refs]
    return vocab, roles.fit(cases)


def predict(head, ref):
    vocab,(vectorizer,weight) = head
    score = vectorizer.transform(features(ref,vocab)) @ weight
    logp = np.full(len(ref.prior), -np.inf)
    supported = ref.prior > 0
    logp[supported] = np.log(ref.prior[supported])
    return softmax(logp+score)
