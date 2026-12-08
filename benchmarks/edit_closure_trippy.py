"""TripPy's span, inform and refer heads at a shared one-read interface."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from .edit_closure_entities import canonical, explicit_reference


MODES = ('keep', 'clear', 'span', 'inform', 'refer')


@dataclass(frozen=True)
class Option:
    mode: str
    atom: tuple | str | None
    value: str
    observed: bool = False
    copied_slot: int | None = None

    @property
    def source(self):
        if self.copied_slot is not None:
            return self.copied_slot
        return self.atom[0] if isinstance(self.atom, tuple) else -1


def options(turn, first, spans, legal, field, response, slot, open_slots=()):
    """Use public spans, one paid response and a frozen pre-read state."""
    user, system = (' '+canonical(line)+' ' for line in (turn.user, turn.system))
    reference = explicit_reference(turn.user, slot - 3) if slot >= 3 else None
    proposal = [(Option('keep', first.plan[slot], first.answer[slot], slot in open_slots), 0., 0.),
                (Option('clear', None, ''), 0., 0.)]
    proposal.extend((Option('span', item.name, item.name), item.probability, 1./(1.+turn.timestamp-item.stamp))
                    for item in spans[slot])
    if slot >= 3 or slot == field[0]:
        proposal.append((Option('inform', field, response, observed=True), 0., 1./(1.+turn.timestamp-field[1])))
    if slot >= 3:
        proposal.extend((Option('refer', first.plan[i], first.answer[i], i in open_slots, copied_slot=i), 0., 0.) for i in range(3)
                        if first.answer[i] and (not isinstance(first.plan[i], tuple) or first.plan[i] in legal))
    heads, matrix = [], []
    for choice, probability, recency in dict.fromkeys(proposal):
        value = choice.value
        domain = choice.source
        # Inform predicts the paid response symbol. Its realized value is inserted only after decoding.
        observed = choice.observed
        term = ' '+value+' '
        heads.append(choice)
        matrix.append([*(choice.mode == mode for mode in MODES), *(slot == i for i in range(5)),
                       *(domain == i for i in range(3)), domain == reference and domain >= 0,
                       slot == field[0], bool(first.answer[slot]), *(bool(s) for s in first.answer[:3]),
                       bool(value) and not observed, bool(value and not observed and term in user),
                       bool(value and not observed and term in system), probability, recency,
                       value == first.answer[slot] and not observed,
                       *(field[0] == i for i in range(3)), *(reference == i for i in range(3))])
    return tuple(heads), np.asarray(matrix)


def gate_features(pointer_features, embedding):
    return np.r_[embedding, pointer_features.max(axis=0)]


def choose(heads, pointer_scores, gate_scores, gate_classes):
    """Pick the per-slot gate first, then the highest-scoring available pointer."""
    available = {opt.mode for opt in heads}
    mode = max((str(m) for m in gate_classes if m in available),
               key=lambda m: gate_scores[m], default='keep')
    return heads[max((i for i, opt in enumerate(heads) if opt.mode == mode), key=lambda i: pointer_scores[i])]


def fit(rows):
    pointers, pointer_targets, pointer_weights = [], [], []
    gates, gate_targets, gate_weights = [], [], []
    for _, _, matrix, gate, correctness, order, weight in rows:
        pointers.extend(matrix)
        pointer_targets.extend(correctness)
        pointer_weights.extend([weight/len(matrix)]*len(matrix))
        if order is not None:
            gates.append(gate)
            gate_targets.append(order)
            gate_weights.append(weight)
    class_mass = {m: sum(w for g, w in zip(gate_targets, gate_weights, strict=True) if g == m) for m in MODES}
    if any(mass <= 0 for mass in class_mass.values()):
        raise ValueError('The training roster must provide supervision for all five TripPy gates')
    total = sum(gate_weights)
    balanced = [w * (total/(len(MODES)*class_mass[g]))**.5 for g, w in zip(gate_targets, gate_weights, strict=True)]
    gate = LogisticRegression(C=8., max_iter=500, random_state=737).fit(gates, gate_targets, sample_weight=balanced)
    pointers = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=23, random_state=737, early_stopping=False).fit(
        pointers, pointer_targets, sample_weight=pointer_weights)
    return gate, pointers, len(gates), class_mass
