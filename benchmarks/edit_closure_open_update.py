"""Open-vocabulary candidates and source-preserving updates after one read."""

from dataclasses import dataclass
from math import log1p

import numpy as np
from collections import defaultdict

from .benchmark_edit_closure_replan import source_signature
from .edit_closure_copy_rank import witness_text
from .edit_closure_entities import SLOTS
from .edit_closure_entity_belief import World
from .edit_closure_lineage import materialized_lineage
from .edit_closure_recombination import EMPTY, anchored, slot_donors
from .edit_closure_state_correction import preserves_sources


@dataclass(frozen=True)
class Expansion:
    base: World
    alternatives: tuple
    features: np.ndarray


def repair_slots(anchor, changes, field, value, case, support):
    """Rebuild the joint state with one assignment per referenced field."""
    grounded = any(atom == field and name == value for atom, name in changes.values())
    p = EMPTY
    for i, (atom, name) in enumerate(zip(anchor.plan, anchor.answer, strict=True)):
        atom, name = changes.get(i, (atom, name))
        if atom == field and grounded:
            name = value
        p = p.append(atom, name, 0.)
        if p is None:
            return None
    world = World(p.answer, p.assignments, p.plan, 1.)
    world = materialized_lineage(world, case, field, value, support)
    return world if preserves_sources(source_signature(anchor), source_signature(world)) else None


class OpenUpdate:
    def __init__(self, correction, fitted, spans, hints):
        self.correction = correction
        self.fitted = fitted
        self.spans = spans
        self.hints = hints
        self.field = correction.read.key
        self.frame = correction.frame
        self.visible_names = {c.name for group in spans for c in group}

    def response_class(self, value):
        if value in self.visible_names:
            return 'visible-span', value
        return self.correction.response_class(value)

    def alternatives(self, value, use_text=True, use_read=True):
        c, frame, q = self.correction, self.frame, self.field
        base = anchored(c, value, self.fitted)
        donors, _ = slot_donors(c, value)
        compatible = [dict() for _ in SLOTS]
        options = []
        for i, cluster in enumerate(self.spans):
            for span in cluster:
                compatible[i][span.name] = span.probability
                if not use_text or span.name == base.answer[i] or span.probability < .28:
                    continue
                atom = span.name
                if i >= 3 and source_signature(base)[i-3] >= 0:
                    source = source_signature(base)[i-3]
                    fields = [key for key in frame.case.fields if key[0] == source and i in self.hints.get(key, {})
                              and self.hints[key][i].name == span.name]
                    atom = max(fields, key=lambda key: key[1]) if fields else None
                if atom is not None:
                    options.append(({i: (atom, span.name)}, (True, False), span.probability))
                if use_read and span.name == value:
                    options.append(({i: (q, value)}, (True, True), span.probability))
        if use_read and value:
            domain = q[0]
            current = frame.rank.turn.log_keys[domain][0] == q
            consumers = [i for i in range(3, 5) if base.plan[i] == base.plan[domain] and isinstance(base.plan[i], tuple)]
            typed = [i for i in range(3, 5) if any(tags[i-3] == domain for _, _, _, tags in frame.history[-3:])]
            identified = [i for i in range(3, 5) if source_signature(base)[i-3] == domain]
            routes = dict.fromkeys((*consumers, *typed, *identified))
            changes = {domain: (q, value)}
            options.append((changes, (False, True), compatible[domain].get(value, 0.)))
            if current or value in self.visible_names or routes:
                for i in routes:
                    options.append(({i: (q, value)}, (False, True), compatible[i].get(value, 0.)))
                    options.append(({**changes, i: (q, value)}, (False, True), compatible[i].get(value, 0.)))
                if routes:
                    options.append(({**changes, **dict.fromkeys(routes, (q, value))}, (False, True), 0.))
        if use_text and self.spans[3] and self.spans[4]:
            a, b = self.spans[3][0], self.spans[4][0]
            if a.stamp == b.stamp and a.name != b.name and min(a.probability, b.probability) >= .3:
                options.append(({3: (a.name, a.name), 4: (b.name, b.name)}, (True, False), min(a.probability, b.probability)))

        raw_priors = [defaultdict(float) for _ in donors]
        for options_by_slot, slot in zip(raw_priors, donors, strict=True):
            for (_, val), p in slot.items():
                options_by_slot[val] += p
        _, user, system, _ = frame.history[-1]
        uniq, alternatives, rows = set(), [], []
        for changes, mechanism, certainty in options:
            candidate = repair_slots(base, changes, q, value, frame.case, c.support)
            if candidate is None or candidate.answer == base.answer or (candidate.plan, candidate.answer) in uniq:
                continue
            uniq.add((candidate.plan, candidate.answer))
            delta = [a != b for a, b in zip(candidate.answer, base.answer, strict=True)]
            features = [*mechanism, certainty, float(c.section), sum(delta), *delta,
                        1./(1.+frame.case.turn-q[1]), log1p(frame.case.turn),
                        q == frame.rank.turn.log_keys[q[0]][0], *(q[0] == i for i in range(3)),
                        value in self.visible_names, *witness_text(user, system, value), len(self.hints.get(q, {}))]
            for i, (new, old) in enumerate(zip(candidate.answer, base.answer, strict=True)):
                features.extend((bool(new), bool(old), new == value, candidate.plan[i] == q,
                                 raw_priors[i].get(new, 0.), raw_priors[i].get(old, 0.),
                                 compatible[i].get(new, 0.), compatible[i].get(old, 0.),
                                 *witness_text(user, system, new)[:2]))
            alternatives.append(candidate)
            rows.append(features)
        return Expansion(base, tuple(alternatives), np.asarray(rows))


def query_features(frame, fields, spans, hints, source):
    """Rank fields before reading any value, emphasizing slots without strong text support."""
    prior = frame.rank.prior
    base = frame.case.worlds[frame.rank.start]
    worlds = frame.case.worlds
    text = [group[0].probability if group else 0. for group in spans]
    result = []
    for q in fields:
        supports = [float(sum(p for p, w in zip(prior, worlds, strict=True) if w.plan[i] == q)) for i in range(5)]
        compatible = [hints.get(q, {}).get(i) for i in range(5)]
        fit = [candidate.probability if candidate else 0. for candidate in compatible]
        missing = [float(not v) or 1.-t for v, t in zip(base.answer, text, strict=True)]
        result.append([*frame.rank.previous[q].scores, q[0] == 0, q[0] == 1, q[0] == 2,
                       1./(1.+frame.case.turn-q[1]), q == frame.rank.turn.log_keys[q[0]][0],
                       *[name == q for name in base.plan], *supports, *fit, *missing,
                       *(m*max(p, t) for m, p, t in zip(missing, supports, fit, strict=True)),
                       float(source)])
    return np.asarray(result)
