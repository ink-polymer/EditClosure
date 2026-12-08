"""Fit an address-list-relative ranker for native historical frame references."""

from collections import defaultdict
from dataclasses import dataclass
import json
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import edit_closure_frames_model as models


WORD = re.compile(r'\w+')
ORDINALS = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth')
OPTION = re.compile(r'\b(?:option|package|offer|choice)\s*(?:number\s*|#\s*)?([1-9])\b')


@dataclass(frozen=True)
class ReferenceRanker:
    vectorizer: DictVectorizer
    weights: np.ndarray


def cue_features(public, address, response):
    frames = (0, *public.frames)
    siblings = defaultdict(list)
    for f in public.frames:
        siblings[public.created[f]].append(f)
    words = set(WORD.findall(public.text))
    wanted = {i for i, term in enumerate(ORDINALS) if term in words}
    wanted |= {int(s)-1 for s in OPTION.findall(public.text)}
    recent_group = siblings[max(siblings)]
    result = []
    for i, link in enumerate(public.links):
        for f in frames:
            x = models.link_features(public, link, f, address, response)
            evidence = public.bank.get(f, {})
            for s, tokens in link.cues.items():
                facts = response if response is not None and address == (f, s) else evidence.get(s, ())
                x['cue_present:'+s] = bool(facts)
                x['cue_exact:'+s] = bool(set(tokens).intersection(facts))
            # The text evidence uses the resident approximation only. Thus
            # arbitrary out-of-class reports still share the same features.
            named, overlapped = 0, 0.
            for s in ('or_city', 'dst_city', 'name', 'seat', 'price'):
                for token in evidence.get(s, ()):
                    _, value = json.loads(token)
                    if isinstance(value, str):
                        value_words = set(WORD.findall(value))
                        similarity = len(value_words.intersection(words))/max(1, len(value_words))
                        overlapped += similarity
                        named += len(value) > 2 and bool(value_words) and similarity == 1.
            kin = siblings[public.created[f]] if f else ()
            rank = kin.index(f) if kin else -1
            x.update({'text_grounded_values': named, 'text_word_match': overlapped,
                      'latest_offer_group': f in recent_group, 'sibling_count': len(kin),
                      'ordinal_match_within_group': rank in wanted and len(kin) > 1,
                      'ordinal_match_latest_group': f in recent_group and rank in wanted,
                      'last_sibling_cue': bool(kin) and rank == len(kin)-1 and 'last' in words,
                      'initial_sibling_cue': rank == 0 and 'other' in words and len(kin) == 2,
                      'comparison_argument_order': len(public.links) > 1 and rank == i,
                      'schema_size': len(evidence)})
            result.append(x)
    return result


def fit(samples):
    rows, positives, negatives, weights = [], [], [], []
    for public, q, response, (_, refs) in samples:
        ids = (0, *public.frames)
        start = len(rows)
        rows.extend(cue_features(public, q, response))
        for i, target in enumerate(refs):
            here = start+i*len(ids)
            hit = ids.index(target)
            for j in range(len(ids)):
                if j != hit:
                    positives.append(here+hit)
                    negatives.append(here+j)
                    weights.append(1./(len(ids)-1))
    vectorizer = DictVectorizer()
    table = vectorizer.fit_transform(rows)
    by_pair = table[positives] - table[negatives]
    strength = LogisticRegression(C=2., fit_intercept=False, solver='liblinear', max_iter=500,
                                  random_state=737)
    weights = np.asarray(weights)
    strength.fit(sparse.vstack((by_pair, -by_pair)), np.r_[np.ones(len(weights)), np.zeros(len(weights))],
                 sample_weight=np.r_[weights, weights])
    if strength.n_iter_[0] >= strength.max_iter:
        raise ValueError('The source ranker did not converge')
    return ReferenceRanker(vectorizer, strength.coef_[0]), {
        'training_reference_queries': round(float(weights.sum())), 'paired_alternatives': len(weights),
        'iterations': int(strength.n_iter_[0]),
    }


def scores(ranker, public, q, response):
    if not public.links:
        return np.empty((0, len(public.frames)+1))
    rows = ranker.vectorizer.transform(cue_features(public, q, response))
    return np.asarray(rows @ ranker.weights).reshape(len(public.links), len(public.frames)+1)
