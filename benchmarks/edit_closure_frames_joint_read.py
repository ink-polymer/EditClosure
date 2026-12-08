"""Estimate the incremental value of a read with a frozen response gate."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from . import edit_closure_frames_read_utility as utility


def hypothetical(c, old_gain, pending):
    # The hypothetical response equals the public cue. Every term below is
    # available before the read. Training verifies it against the gate itself.
    f = c.features
    peers = [p for p in pending if p.link == c.link and p.address[1] == c.address[1] and p.frame != c.frame]
    matches = [p for p in peers if p.features['shadow_matches']]
    return {**f, 'old_gain':old_gain, 'exact_requested':True, 'requested_fraction':1., 'reported_fraction':1.,
            'agrees_with_public_alternative':f['shadow_matches'], 'agrees_with_public_incumbent':f['incumbent_shadow_matches'],
            'separates_public_sources':f['shadow_matches'] and not f['incumbent_shadow_matches'],
            'public_rival_matches':len(matches), 'public_rival_count':len(peers),
            'rival_max_prior':max((p.features['prior_alternative'] for p in matches), default=0.),
            'other_cue_advantage':f['other_matching_cues'] - f['other_incumbent_matching_cues'],
            'rival_cue_advantage':f['other_matching_cues'] - max((p.features['other_matching_cues'] for p in peers),default=0),
            'prior_disadvantage':f['prior_incumbent'] - f['prior_alternative'],
            'recency_advantage':f['alt_public_recency'] - f['incumbent_public_recency'],
            'similarity_advantage':f['alt_public_similarity'] - f['incumbent_public_similarity'],
            'shared_offer_and_ambiguous':bool(matches) and f['same_offer_turn']}


def options(fallback, candidates, anchor, anchor_floor, gate):
    bought, targeted = anchor.choose_address(fallback,candidates,anchor_floor)
    if not candidates:
        return bought,targeted,{}
    pending, scores = zip(*candidates,strict=True)
    designs = [hypothetical(c,g,pending) for c,g in candidates]
    x = gate.vectorizer.transform(designs)
    probs = gate.estimator.predict_proba(x)
    p = softmax(np.log(np.maximum(probs,1e-12)) / gate.temperature,axis=1)
    classes = list(gate.estimator.classes_)
    pred = gate.mix*(p[:,classes.index('alternative')]-p[:,classes.index('incumbent')]) + (1.-gate.mix)*np.asarray(scores)
    original, projected = defaultdict(list), defaultdict(list)
    for (c,g), net in zip(candidates,pred,strict=True):
        original[c.address].append((c,g))
        projected[c.address].append((c,net))
    original.setdefault(fallback,[])
    features = {}
    for q, group in original.items():
        desc = utility.describe(group,anchor.source_margin)
        summary = utility.describe(projected[q],anchor.source_margin)
        desc.update({'projected_'+k:summary[k] for k in ('admissible_nominations','best_confirmation_gain',
                     'admissible_confirmation_mass','estimated_source_gain')})
        features[q] = desc
    base = features[bought]
    rows = {}
    for q, desc in features.items():
        if q == bought:
            continue
        rows[q] = {**desc, **{'anchor_'+k:v for k,v in base.items()},
                   **{'difference_'+k:float(desc.get(k,0))-float(base.get(k,0)) for k in desc.keys() | base.keys()},
                   'same_field_as_anchor':q[1]==bought[1], 'same_frame_as_anchor':q[0]==bought[0],
                   'is_original_fallback':q==fallback,'field='+q[1]:1,'anchor_field='+bought[1]:1}
    return bought,targeted,rows


@dataclass(frozen=True)
class JointRead:
    anchor: object
    anchor_floor: float
    gate: object
    regressor: object

    def choose_address(self,fallback,candidates,floor):
        anchor,targeted,rows = options(fallback,candidates,self.anchor,self.anchor_floor,self.gate)
        if rows:
            estimates = self.regressor.score(list(rows.values()))
            i = int(np.argmax(estimates))
            if estimates[i] > floor:
                q = list(rows)[i]
                return q,any(c.address == q for c,_ in candidates)
        return anchor,targeted
