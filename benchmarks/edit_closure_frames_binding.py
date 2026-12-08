"""Constrain only bindings supported by the public Frames reference structure."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax

from . import edit_closure_frames_model as base
from . import edit_closure_frames_native as native
from . import edit_closure_frames_source_rank as source_rank
from . import edit_closure_frames_switch as switch


@dataclass(frozen=True)
class ReferenceRead:
    state: object
    reference: source_rank.ReferenceRanker


def choose(public, vocabulary, chooser):
    if not isinstance(chooser, ReferenceRead):
        return switch.choose(public, vocabulary, chooser)
    fallback = switch.choose(public, vocabulary, chooser.state)
    if not public.links:
        return fallback
    ids = (0, *public.frames)
    probabilities = softmax(source_rank.scores(chooser.reference, public, fallback, None), axis=1)
    allowed = set(public.menu)
    best, value = fallback, .22
    for link, p in zip(public.links, probabilities, strict=True):
        if not link.cues:
            continue
        for f, prob in zip(ids, p, strict=True):
            if f == 0 or prob < .12:
                continue
            for slot, cue in link.cues.items():
                q = f, slot
                if q not in allowed:
                    continue
                guess = public.bank[f].get(slot, native.EMPTY)
                utility = 2.*prob*(1.-prob)*(1.15 if not set(cue).intersection(guess) else 1.)
                if utility > value:
                    best, value = q, utility
    return best


def source_table(prepared, rules):
    _, _, ids, scores, witnesses = prepared
    if not rules:
        return scores
    scores = scores.copy()
    for row, f in witnesses.items():
        scores[row, ids.index(f)] += 1.
    return scores


def joint_compare(public, prepared, refs, rules):
    positions = [i for i, r in enumerate(public.links) if r.action == 'request_compare']
    if len(positions) < 2:
        return refs
    bound = [refs[i] for i in positions if refs[i]]
    if len(bound) == len(set(bound)):
        return refs
    _, _, ids, _, _ = prepared
    local = source_table(prepared, rules)[positions]
    # A public multi-offer comparison refers to distinct historic offers.
    # Current/unresolved (zero) remains available independently in every row.
    matrix = np.concatenate((local[:, 1:], np.repeat(local[:, :1], len(positions), axis=1)), axis=1)
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    result = list(refs)
    for row, col in zip(rows, cols, strict=True):
        result[positions[row]] = ids[col+1] if col < len(ids)-1 else 0
    return tuple(result)


def restore(public, prepared, *, rules):
    plan, refs = base.decode(public, prepared, rules=rules, closed=False)
    refs = joint_compare(public, prepared, refs, rules)
    if not switch.pure_switch(public) or not refs[0]:
        # Unrelated slots retain separate typed addresses. Shared addresses
        # still materialize the same single response; no common-parent prior
        # is imposed when the public turn does not switch to one snapshot.
        return plan, refs
    f, = refs
    pool, state, ids, _, _ = prepared
    ref_scores = source_table(prepared, rules)[0]
    margin = ref_scores[ids.index(f)] - max(score for i, score in zip(ids, ref_scores, strict=True) if i != f)
    if margin < .75:
        return plan, refs
    slots = {s for origin, s in public.menu if origin == f}
    snapshot = {}
    for s in slots & pool.keys():
        choices = pool[s]
        from_frame = [i for i, opt in enumerate(choices) if opt.frame == f]
        if from_frame:
            pos = max(from_frame, key=state[s].__getitem__)
            if state[s][pos] >= max(state[s]) - .75:
                snapshot[s] = choices[pos]
                continue
        snapshot[s] = plan[s]
    return snapshot, refs
