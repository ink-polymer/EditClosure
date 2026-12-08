"""Calibrate whether each slot should have an output at the current prefix."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.linear_model import SGDClassifier

from .edit_closure_entities import Assignment, CLEAR, SLOTS, TAXI, canonical
from .edit_closure_entity_context import AFFIRM, REJECT


@dataclass(frozen=True)
class ActivityThresholds:
    venue: float
    attraction: float
    taxi: float

    def array(self):
        return np.asarray([self.venue, self.venue, self.attraction, self.taxi, self.taxi])


def activity_signals(examples):
    signals, last_named, labels = [], [], []
    previous = None
    for row, example in enumerate(examples):
        d, t = example.dialogue, example.turn
        if d.key != previous:
            previous = d.key
            remembered = [row]*len(SLOTS)
            update_times = [None]*len(SLOTS)
            user_refs, system_refs = [0]*len(SLOTS), [0]*len(SLOTS)
        user = canonical(t.user)
        signals.append([])
        for i in range(len(SLOTS)):
            present_user, present_sys = t.user_values[i] is not None, t.system_values[i] is not None
            if present_user or (present_sys and AFFIRM.search(user)):
                remembered[i], update_times[i] = row, t.timestamp
            if i >= 3 and example.hints[i-3] is not None and TAXI.search(t.user):
                remembered[i], update_times[i] = row, t.timestamp
            user_refs[i] += int(present_user)
            system_refs[i] += int(present_sys)
            timing = .25*min(t.timestamp-update_times[i], 30) if update_times[i] is not None else 8.
            keys = t.log_keys[i] if i < 3 else ()
            signals[-1].append((present_user, present_sys, np.log1p(user_refs[i]), np.log1p(system_refs[i]),
                                len(keys)/3, timing, bool(keys and d.public[keys[0]].speaker == 'USER'),
                                bool(AFFIRM.search(user)), bool(REJECT.search(user)), bool(TAXI.search(t.user)),
                                bool(TAXI.search(t.system)), t.taxi_seen, bool(i >= 3 and example.hints[i-3] is not None)))
        last_named.append(tuple(remembered))
        labels.append(tuple(not ('' in options) for options in t.reference))
    return np.asarray(signals, dtype=np.float32), np.asarray(last_named), np.asarray(labels)


def slot_matrix(raw, context, index, signal, slot):
    return sparse.hstack((context, raw[index[:, slot]]*.65, sparse.csr_matrix(signal[:, slot])), format='csr')


def fit_activity(raw, context, examples):
    signal, recent, labels = activity_signals(examples)
    heads = []
    for i in range(len(SLOTS)):
        matrix = slot_matrix(raw, context, recent, signal, i)
        model = SGDClassifier(loss='log_loss', alpha=.00005, max_iter=18, tol=None, average=True, random_state=67)
        model.fit(matrix, labels[:, i])
        heads.append(model)
    return heads


def activity_probabilities(raw, context, examples, heads):
    signal, recent, _ = activity_signals(examples)
    return np.column_stack([head.predict_proba(slot_matrix(raw, context, recent, signal, i))[:, 1]
                            for i, head in enumerate(heads)])


def fit_transitions(raw, context, examples):
    signal, recent, labels = activity_signals(examples)
    previous = np.vstack((np.zeros((1, len(SLOTS)), dtype=bool), labels[:-1]))
    for i, example in enumerate(examples):
        if i == 0 or example.dialogue.key != examples[i-1].dialogue.key:
            previous[i] = False
    transitions = []
    for i in range(len(SLOTS)):
        matrix = slot_matrix(raw, context, recent, signal, i)
        heads = []
        for before in (False, True):
            keep = previous[:, i] == before
            targets = labels[keep, i]
            if targets.any() and not targets.all():
                head = SGDClassifier(loss='log_loss', alpha=.00005, max_iter=18, tol=None, average=True, random_state=81)
                head.fit(matrix[keep], targets)
            else:
                head = float(targets[0] if targets.size else before)
            heads.append(head)
        transitions.append(heads)
    return transitions


def filtered_presence(raw, context, examples, transitions):
    signal, recent, _ = activity_signals(examples)
    probabilities = []
    for i, heads in enumerate(transitions):
        matrix = slot_matrix(raw, context, recent, signal, i)
        probabilities.append(np.column_stack([np.full(matrix.shape[0], head) if isinstance(head, float)
                                              else head.predict_proba(matrix)[:, 1] for head in heads]))
    conditionals = np.stack(probabilities, axis=1)
    posterior = np.zeros(conditionals.shape[:2])
    for i, example in enumerate(examples):
        earlier = posterior[i-1] if i and example.dialogue.key == examples[i-1].dialogue.key else 0.
        posterior[i] = (1.-earlier)*conditionals[i, :, 0]+earlier*conditionals[i, :, 1]
    return posterior


def revise(programs, eligibility, thresholds):
    boundary = thresholds.array()
    last, earlier = None, (None,)*len(SLOTS)
    for (d, t, original, ops, _), p in zip(programs, eligibility, strict=True):
        if d.key != last:
            last, earlier = d.key, (None,)*len(SLOTS)
        permitted = p >= boundary
        updated = tuple(value if on else None for value, on in zip(original, permitted, strict=True))
        modal = tuple(op if on else CLEAR for op, on in zip(ops, permitted, strict=True))
        edits = tuple(Assignment(i, new) for i, (prev, new) in enumerate(zip(earlier, updated, strict=True)) if prev != new)
        yield d, t, updated, modal, edits
        earlier = updated
