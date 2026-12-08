"""Causal text and read evidence for ranking the existing closed SGD states."""

import numpy as np

from .edit_closure_dialogue import TOKEN, mentions


FEATURES = ('user_support', 'user_conflict', 'system_support', 'system_conflict', 'paid_user_support',
            'unpaid_user_support', 'unpaid_user_conflict', 'new_user_support', 'new_user_conflict',
            'negated_value', 'read_increment', 'read_increment_reliability', 'read_increment_age',
            'unread_log_confidence', 'minimum_unread_log_confidence')
NEGATION = (('not',), ('not', 'the'), ('instead', 'of'), ('rather', 'than'), ('except',))


def negatively_mentioned(words, index):
    return any(index >= len(pattern) and words[index - len(pattern):index] == pattern for pattern in NEGATION)


def public_evidence(dialogue, turn):
    """Record the latest unique value on each side and later explicit rejections."""
    lines = [tuple(tuple(TOKEN.findall(text.casefold())) for text in (r.user, r.system))
             for r in dialogue.turns[:turn + 1]]
    evidence = []
    for domain in dialogue.domains:
        confirmed = [None, None]
        negative = np.zeros(len(domain), dtype=float)
        for time, sides in enumerate(lines):
            recency = 1. / (1. + turn - time)
            for speaker, words in enumerate(sides):
                positive = []
                for value, label in enumerate(domain[2:], 2):
                    at = mentions(words, label)
                    if not at:
                        continue
                    if not speaker and negatively_mentioned(words, at[-1]):
                        negative[value] = recency
                    else:
                        if not speaker:
                            negative[value] = 0.
                        positive.append(value)
                if len(positive) == 1:
                    confirmed[speaker] = positive[0], recency
                elif positive:
                    confirmed[speaker] = None
        features = np.zeros((len(domain), 5), dtype=float)
        for side, item in enumerate(confirmed):
            if item is None:
                continue
            label, weight = item
            if side == 0 and negative[label] >= weight:
                continue
            features[:, 2 * side + 1] = weight
            features[label, 2 * side] = weight
            features[label, 2 * side + 1] = 0.
        features[:, -1] = negative
        evidence.append(features)
    return tuple(evidence)


def state_features(prefix, event, evidence):
    states = event.states
    paid = event.paid_slot
    chosen = np.stack([slot[states[:, i]] for i, slot in enumerate(evidence)], axis=1)
    averaged = chosen.mean(axis=1)
    unpaid = np.arange(states.shape[1]) != paid
    other = chosen[:, unpaid].mean(axis=1) if unpaid.any() else np.zeros_like(averaged)
    edits = states != states[0]
    updates = (chosen * edits[:, :, None]).mean(axis=1)
    actual = states[:, paid]
    odds = np.log(event.beliefs[paid][actual]) - np.log(np.maximum(prefix.posterior[paid][actual], 1e-15))
    age = prefix.turn - prefix.anchors[event.field][1][0]
    if age < 0:
        raise ValueError('Read evidence cannot use a future address')
    if unpaid.any():
        log_other = np.column_stack([np.log(p[states[:, i]]) for i, p in enumerate(event.beliefs) if i != paid])
        mean_log, min_log = log_other.mean(axis=1), log_other.min(axis=1)
    else:
        mean_log = min_log = np.zeros(len(states))
    x = np.column_stack((averaged[:, :4], chosen[:, paid, 0], other[:, :2], updates[:, :2], averaged[:, 4],
                         odds, odds * event.reliability, odds * age / (1. + age), mean_log, min_log))
    if x.shape[1] != len(FEATURES):
        raise ValueError('Unexpected state evidence shape')
    return x - x[0]
