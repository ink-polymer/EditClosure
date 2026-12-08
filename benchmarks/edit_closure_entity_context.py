"""Causal long-history recalibration of finite closed-plan states."""

from dataclasses import dataclass
from math import log1p
import re

import numpy as np
from scipy.special import softmax

from .edit_closure_entities import DIRECTION, SLOTS, TAXI, canonical
from .edit_closure_entity_belief import Case, World, calibrate


AFFIRM = re.compile(r'\b(?:yes|please book|book it|reserve it|sounds good|that works|that will work|perfect|great|thank you)\b')
REJECT = re.compile(r'\b(?:instead|different|somewhere else|not that|no thanks|rather|another)\b')


@dataclass(frozen=True)
class ContextCase(Case):
    base_mass: np.ndarray
    slot_cases: tuple
    slot_indices: tuple


@dataclass(frozen=True)
class ContextModel:
    models: tuple
    blend: float

    def world_probabilities(self, case):
        prior = np.log(case.base_mass)
        correction = np.zeros(len(prior))
        for model, local, indices in zip(self.models, case.slot_cases, case.slot_indices, strict=True):
            before = np.asarray([w.proposal_mass for w in local.worlds])
            calibrated = model.world_probabilities(local)
            correction += (np.log(calibrated)-np.log(before))[indices]
        return softmax(prior+self.blend*correction)


def named_role(text, name, role):
    start = 0
    while (pos := text.find(name, start)) >= 0:
        start = pos+len(name)
        cues = [(word.end(), i) for i, pattern in enumerate(DIRECTION) for word in pattern.finditer(text[:pos])]
        if cues:
            end, i = max(cues)
            if i == role and set(text[end:pos].split()) <= {'the', 'at', 'my', 'our', 'this'}:
                return True
    return False


def history_features(value, slot, history):
    last = history[-1][0]
    if not value:
        return [0.]*12
    token = ' '+value+' '
    user = [t for t, u, _, _, _, _ in history if token in u]
    system = [t for t, _, s, _, _, _ in history if token in s]
    accepted = [t for t, _, s, yes, _, _ in history if token in s and yes]
    rejected = [t for t, _, s, _, no, _ in history if token in s and no]
    direct = [t for t, u, _, _, _, taxi in history if taxi and slot >= 3 and named_role(u, token, slot-3)]
    age = [1./(1.+last-times[-1]) if times else 0. for times in (user, system, accepted, rejected, direct)]
    return [*(log1p(len(times)) for times in (user, system, accepted, rejected, direct)), *age,
            int(bool(user) and user[-1] == last), int(bool(system) and system[-1] == last)]


def with_history(cases, dialogues, baseline):
    indexed = {(c.dialogue, c.turn): c for c in cases}
    made = []
    for d in dialogues:
        history = []
        taxi = False
        for turn in d.prefixes:
            u, s = ' '+canonical(turn.user)+' ', ' '+canonical(turn.system)+' '
            taxi = bool(TAXI.search(turn.user) or TAXI.search(turn.system)) or taxi
            history.append((turn.timestamp, u, s, bool(AFFIRM.search(u)), bool(REJECT.search(u)), taxi))
            c = indexed.get((d.key, turn.timestamp))
            if c is None:
                continue
            weights = np.maximum(baseline.world_probabilities(c), 1e-15)
            weights /= weights.sum()
            slot_cases, indices = [], []
            for slot in range(len(SLOTS)):
                values = tuple(dict.fromkeys(w.answer[slot] for w in c.worlds))
                position = {w: i for i, w in enumerate(values)}
                lookup = np.asarray([position[w.answer[slot]] for w in c.worlds])
                aggregate = np.bincount(lookup, weights=weights, minlength=len(values))
                features, local_worlds = [], []
                for i, value in enumerate(values):
                    group = (lookup == i)
                    proposals = [w.plan[slot] for w, match in zip(c.worlds, group, strict=True) if match]
                    live = [p for p in proposals if isinstance(p, tuple)]
                    features.append([bool(value), log1p(len(values)), log1p(turn.timestamp),
                                     float(np.log(aggregate[i])), float(aggregate[i]),
                                     float(max(weights[group])/aggregate[i]), log1p(int(group.sum())),
                                     int(bool(live)), int(any(d.public[p].speaker == 'USER' for p in live)),
                                     1./(1.+turn.timestamp-max(h[1] for h in live)) if live else 0.,
                                     int(value == turn.user_values[slot]), int(value == turn.system_values[slot]),
                                     *history_features(value, slot, history)])
                    local_worlds.append(World((value,), (), (), float(aggregate[i])))
                slot_cases.append(Case(c.dialogue, c.turn, {}, (), tuple(local_worlds), np.asarray(features),
                                       (turn.reference[slot],), {}))
                indices.append(lookup)
            made.append(ContextCase(c.dialogue, c.turn, c.priors, c.fields, c.worlds, c.features, c.reference, c.hidden,
                                    weights, tuple(slot_cases), tuple(indices)))
    if len(made) != len(cases):
        raise ValueError('Historical context could not align to the proposal frames')
    return made


def fit_marginals(training, l2):
    return tuple(calibrate([case.slot_cases[i] for case in training], l2) for i in range(len(SLOTS)))
