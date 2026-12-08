"""Rank complete state edits and compare joint and slot-marginal decisions."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from heapq import nlargest

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import edit_closure_frames_model as slots
from . import edit_closure_frames_switch as switch


BEAM = 12
FIELDS = ('n_adults','str_date','end_date','budget','category','dst_city','or_city',
          'duration','max_duration','min_duration','price','name','gst_rating','n_children','NO_RESULT')
CLEAR = slots.Choice('clear', 0, ())


@dataclass
class Menu:
    fields: tuple
    plans: list
    features: np.ndarray
    references: tuple

    def output(self, index):
        return dict(zip(self.fields, self.plans[index], strict=True)), self.references


def inherited(public, q, field, report, parent):
    if (parent, field) == q:
        return report
    return public.bank[parent].get(field, ())


def incumbent(public, q, report, raw, prior, eligible, gate, rules):
    # Preserve the two original gates, including the atomic source/state test
    # for a pure switch. The new state head can abstain on top of this policy.
    from . import edit_closure_frames_challenger as engine
    fixed, proposal, modest = raw[1][rules]
    refs = engine.admit(public, fixed[1], eligible, .25)
    def estimate(plan):
        x = engine.decode.confidence_features(public, q, report, fixed, plan, prior, raw[2])
        return gate.deltas.predict(gate.vectorizer.transform([x]))[0][0]
    state = modest if estimate((modest, fixed[1])) > .02 else fixed[0]
    if refs != fixed[1] and switch.pure_switch(public):
        other = engine.witness.hold_snapshot(public, raw[2], proposal[0], refs, rules)
        if other != fixed[0] and estimate((other, refs)) <= .02:
            refs = fixed[1]
        else:
            state = other
    return state, refs


def menu(public, q, report, raw, prior, gate, embedding, *, rules=True):
    pool, scores, _, _, witnesses = raw[2]
    old, refs = incumbent(public, q, report, raw, prior, raw[3], gate, rules)
    fixed = raw[1][rules][0][0]
    fields = tuple(sorted(set(pool) | set(old) | set(fixed)))
    initial = tuple(old.get(s, CLEAR) for s in fields)
    plans = {tuple(c.value for c in initial): initial}
    attach = len(public.links) == 1 and public.links[0].action == 'switch_frame'
    catalogs, value_scores = [], []
    for s in fields:
        opts = list(pool.get(s, ()))
        values = scores.get(s, ())
        ranked = [(c, float(v) + .5 * int(rules and attach and c.frame != 0 and c.frame == witnesses.get(0)))
                  for c, v in zip(opts, values, strict=True)]
        bottom = min((v for _, v in ranked), default=0.) - 2
        for c in (fixed.get(s, CLEAR), old.get(s, CLEAR), CLEAR):
            if all(o != c for o, _ in ranked):
                ranked.append((c, bottom))
        ranked.sort(key=lambda t: -t[1])
        catalogs.append(ranked)
        lookup = {}
        for c,v in ranked:
            lookup.setdefault(c.value, v)
        value_scores.append(lookup)
    parents = refs if attach else (0, *public.frames)
    for f in dict.fromkeys(parents):
        if switch.pure_switch(public):
            break
        beam = [(0., ())]
        for ranked in catalogs:
            seen, allowed = set(), []
            for c, v in ranked:
                if c.frame in (0, f) and c.value not in seen:
                    allowed.append((c, v))
                    seen.add(c.value)
            beam = nlargest(BEAM, ((score + v, partial + (c,)) for score, partial in beam
                                   for c,v in allowed), key=lambda x:x[0])
        for _, choices in beam:
            plans.setdefault(tuple(c.value for c in choices), choices)
    field_ids = {s:i for i,s in enumerate(fields)}
    schemas = {f:{s for g,s in public.menu if g == f} for f in public.frames}
    desired = {s for s,v in public.current.items() if v}
    projections = {f:tuple(inherited(public,q,s,report,f) for s in fields) for f in public.frames}
    local_best = [next(iter(v)) for v in value_scores]
    present_best = [max(v.values()) for v in value_scores]
    initial_values = tuple(c.value for c in initial)
    read_i = field_ids.get(q[1])
    options, features = [], []
    for key, choices in plans.items():
        active = {s for s,v in zip(fields,key) if v}
        diffs = [a != b for a,b in zip(key, initial_values)]
        regret = [top - lookup[v] for top,lookup,v in zip(present_best,value_scores,key)]
        frame_set = {c.frame for c in choices if c.frame and c.value}
        nearest = min(public.frames, key=lambda f: (sum(a != b for a,b in zip(key,projections[f])),
                                                     len(active ^ schemas[f]), f))
        bank = projections[nearest]
        subset = sorted(regret, reverse=True)
        x = [len(fields),len(public.frames),len(public.links),len(desired),len(active),
             len(frame_set),sum(diffs),key == initial_values,sum(regret),max(regret,default=0),
             sum(subset[:3]),sum(r > 1e-8 for r in regret),sum(c.mode == 'span' and bool(c.value) for c in choices),
             sum(a != b for a,b in zip(key,bank)),len(active ^ schemas[nearest]),
             len(active - schemas[nearest] - desired),len(schemas[nearest] - active),nearest==q[0],
             nearest==public.frames[-1],nearest in refs,public.similarity.get(nearest,0.),
             sum(public.current.get(s) != key[field_ids[s]] for s in desired if s in field_ids),
             read_i is not None and choices[read_i].frame==q[0], report==public.bank[q[0]].get(q[1],()),
             attach, public.key[1], *embedding]
        for s in FIELDS:
            i = field_ids.get(s)
            x.extend((s in active, i is not None and diffs[i], 0 if i is None else regret[i],
                      i is not None and key[i] == bank[i], s in schemas[nearest], s in desired,
                      i is not None and key[i] == local_best[i]))
        options.append(choices)
        features.append(x)
    return Menu(fields, options, np.asarray(features, dtype=np.float32), refs)


def train(matrices, targets, weights):
    model = HistGradientBoostingClassifier(max_iter=110, learning_rate=.09, max_leaf_nodes=15,
                min_samples_leaf=45, l2_regularization=4., early_stopping=False, random_state=737)
    return model.fit(np.concatenate(matrices), np.concatenate(targets), sample_weight=np.concatenate(weights))


def decide(item, probability):
    best = int(probability.argmax())
    if probability[best] - probability[0] <= .02:
        return item.output(0), item.output(0), False
    # Both decisions share the exact same fitted scores, plan set and gate.
    # Coordinates may pick different plans in the marginal control.
    marginal = {}
    for i,s in enumerate(item.fields):
        weights, options = Counter(), {}
        for plan, mass in zip(item.plans, probability, strict=True):
            c = plan[i]
            weights[c.value] += mass
            options.setdefault(c.value, c)
        marginal[s] = options[max(weights, key=weights.get)]
    return item.output(best), (marginal,item.references), True
