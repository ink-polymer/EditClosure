"""Joint pickup/drop-off source decoding over a frozen text representation."""

from dataclasses import dataclass
import re

import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier

from .edit_closure_entities import (
    Assignment, CLEAR, COPY, DIRECTION, KEEP, SLOTS, TAXI, VENUE_REFERENCES, VENUES, assign_slot,
    canonical, explicit_reference, matcher, training_labels, viable_actions,
)


WIDTH = COPY+len(VENUES)


@dataclass(frozen=True)
class RouteEvidence:
    directions: tuple
    current_taxi: bool


@dataclass(frozen=True)
class RoutePolicy:
    pair_weight: float
    cue_weight: float
    collision_cost: float
    emission_weight: float = .85


def directed_domains(text, domain_patterns):
    text = canonical(text)
    cues = sorted((m.end(), i) for i, pattern in enumerate(DIRECTION) for m in pattern.finditer(text))
    choices = [set(), set()]
    for i, pattern in enumerate(domain_patterns):
        for m in pattern.finditer(text):
            preceding = next(((end, direction) for end, direction in reversed(cues) if end <= m.start()), None)
            if preceding is not None and m.start()-preceding[0] <= 29:
                intervening = text[preceding[0]:m.start()].split()
                if len(intervening) <= 4 and not {'dont', 'not', 'before', 'after'}.intersection(intervening):
                    choices[preceding[1]].add(i)
    return tuple(next(iter(c)) if len(c) == 1 else None for c in choices)


def lexical_context(dialogues, vocabulary):
    venue_matches = [re.compile(fr'(?:{matcher(names).pattern})|(?:{references.pattern})')
                     for names, references in zip(vocabulary, VENUE_REFERENCES, strict=True)]
    features, evidence = [], []
    for d in dialogues:
        previous = ''
        recent_use = [-100]*len(VENUES)
        for t in d.prefixes:
            user = canonical(t.user)
            system = canonical(t.system)
            exact = tuple(explicit_reference(user, direction) for direction in range(2))
            local = directed_domains(user, venue_matches)
            hints = tuple(a if a is not None else b for a, b in zip(exact, local, strict=True))
            textual_taxi = bool(TAXI.search(t.user))
            system_taxi = bool(TAXI.search(t.system))
            last_taxi = bool(TAXI.search(previous))
            moving = textual_taxi or system_taxi or (t.taxi_seen and last_taxi and any(x is not None for x in hints))
            evidence.append(RouteEvidence(hints, moving))
            f = {'userTaxi': float(textual_taxi), 'systemTaxi': float(system_taxi), 'priorTaxi': float(last_taxi),
                 'visible': .25*sum(map(len, t.log_keys)), 'between': float('between' in user.split()),
                 'correction': float(bool(re.search(r'\b(?:instead|actually|rather|wrong|change)\b', user)))}
            for role, (strong, weak) in enumerate(zip(exact, local, strict=True)):
                f[f'role{role}:strong:{strong}'] = 1.
                f[f'role{role}:weak:{weak}'] = 1.
                if hints[role] is not None and moving:
                    f[f'rideRole{role}:{hints[role]}'] = 2.
            f[f'typedRoute:{hints}'] = 1.
            if textual_taxi or system_taxi or t.taxi_seen:
                for kind, words in (('previous', canonical(previous).split()), ('system', system.split())):
                    f.update({f'{kind}:{w}': .7 for w in words})
                    f.update({f'{kind}:{a} {b}': .8 for a, b in zip(words, words[1:])})
            for i, keys in enumerate(t.log_keys):
                f[f'log:{i}:available'] = float(bool(keys))
                if keys:
                    age = t.timestamp-keys[0][1]
                    f[f'log:{i}:age'] = 1./(1.+age)
                for kind, sentence in (('user', user), ('system', system)):
                    matches = tuple(venue_matches[i].finditer(sentence))
                    f[f'{kind}:domain:{i}'] = float(bool(matches))
                    if kind == 'user' and matches:
                        recent_use[i] = t.timestamp
                f[f'domain:{i}:recent'] = 1./(1.+t.timestamp-recent_use[i])
            if any(key for key in t.log_keys):
                ordering = tuple(i for _, i in sorted((keys[0][1], i) for i, keys in enumerate(t.log_keys) if keys))
                f[f'historicalDomainOrder:{ordering}'] = 1.
            features.append(f)
            previous = t.user
    hashed = FeatureHasher(n_features=2**14, dtype=np.float32).transform(features)
    return hashed, evidence


def route_matrix(dialogues, matrix, vocabulary):
    context, evidence = lexical_context(dialogues, vocabulary)
    return sparse.hstack((matrix, context), format='csr'), evidence


def fit_pair_heads(dialogues, matrix):
    labels = training_labels(dialogues)[:, -2:]
    reference = np.asarray([['' in t.reference[-2], '' in t.reference[-1]] for d in dialogues for t in d.prefixes])
    # Unsupported nonempty literals in the legacy labels received CLEAR as a fallback.
    valid = ~((labels == CLEAR) & ~reference)
    update = np.any(labels != KEEP, axis=1)
    weights = np.where(update, 2.5, 1.)
    def fit(target, use):
        return SGDClassifier(loss='log_loss', alpha=.000035, max_iter=24, tol=None, average=True,
                             random_state=47).fit(matrix[use], target[use], sample_weight=weights[use])

    single = [fit(labels[:, i], valid[:, i]) for i in range(2)]
    pair = fit(labels[:, 0]*WIDTH+labels[:, 1], valid.all(axis=1))
    return (*single, pair), {'endpoint_labels': valid.sum(axis=0).tolist(), 'pair_labels': int(valid.all(axis=1).sum()),
                             'pair_classes': len(pair.classes_), 'non_keep_frames': int(update.sum())}


def probabilities(head, features, width):
    p = np.zeros((features.shape[0], width), dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        columns = head.predict_proba(features)
    unstable = ~np.isfinite(columns).all(axis=1)
    if np.any(unstable):
        logits = np.asarray(head.decision_function(features[unstable]), dtype=np.float64)
        if logits.ndim != 2 or not np.isfinite(logits).all():
            raise ValueError('Route head returned invalid decision scores')
        # OvR sigmoid values can all underflow before normalization on a new corpus.
        columns[unstable] = softmax(-np.logaddexp(0., -logits), axis=1)
    p[:, head.classes_] = columns
    return p


def select_pair(options, local, pair, evidence, policy):
    """Enumerate feasible role/source combinations and score them together."""
    def score(a, b):
        p = (1.-policy.pair_weight)*local[0, a]*local[1, b]+policy.pair_weight*pair[a, b]
        result = np.log(max(p, 1e-12))
        for action, source in zip((a, b), evidence.directions, strict=True):
            if evidence.current_taxi and source is not None and action == COPY+source:
                result += policy.cue_weight
        if options[0][a] is not None and options[0][a] == options[1][b] and (a, b) != (KEEP, KEEP):
            result -= policy.collision_cost
        return result

    return max(((a, b) for a in options[0] for b in options[1]), key=lambda ab: score(*ab))


def paired_programs(dialogues, features, original_heads, augmented, fitted, route_evidence, policy, venue_policy):
    base = np.stack([probabilities(head, features, WIDTH) for head in original_heads], axis=1)
    local = np.stack([probabilities(head, augmented, WIDTH) for head in fitted[:2]], axis=1)
    pair = probabilities(fitted[2], augmented, WIDTH**2).reshape(-1, WIDTH, WIDTH)
    local = policy.emission_weight*local+(1.-policy.emission_weight)*base[:, len(VENUES):]
    row = 0
    for d in dialogues:
        state = [None]*len(SLOTS)
        for turn in d.prefixes:
            operations, program = [], []
            for i in range(len(VENUES)):
                choices = viable_actions(i, turn, state)
                action = max(choices, key=lambda a: base[row, i, a])
                cmd = assign_slot(i, action, choices, d, turn, state, venue_policy)
                before = state[i]
                cmd.apply(state)
                if state[i] != before:
                    program.append(cmd)
                operations.append(action)
            options = tuple(viable_actions(i, turn, state) for i in range(len(VENUES), len(SLOTS)))
            actions = select_pair(options, local[row], pair[row], route_evidence[row], policy)
            for i, (action, choices) in enumerate(zip(actions, options, strict=True), len(VENUES)):
                source = action-COPY if action >= COPY and state[action-COPY] is not None else None
                cmd = Assignment(i, choices[action], source)
                before = state[i]
                cmd.apply(state)
                if state[i] != before:
                    program.append(cmd)
                operations.append(action)
            yield d, turn, tuple(state), tuple(operations), tuple(program)
            row += 1
    if row != features.shape[0]:
        raise ValueError('Expected a paired route plan for every scoring prefix')
