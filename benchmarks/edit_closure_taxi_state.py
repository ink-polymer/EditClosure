"""Direct causal prediction of persistent taxi source states."""

from dataclasses import dataclass
from math import log1p

import numpy as np
from scipy import sparse
from sklearn.linear_model import SGDClassifier

from .benchmark_edit_closure_entities import POLICIES, prior
from .edit_closure_entities import Assignment, CLEAR, COPY, KEEP, SLOTS, TAXI, canonical
from .edit_closure_entity_belief import Case, World, calibrate
from .edit_closure_entity_context import AFFIRM, REJECT, history_features
from .edit_closure_taxi_pairs import paired_programs, probabilities


ABSENT, LITERAL, PLACE = 0, 1, 2
SIZE = 5


@dataclass(frozen=True)
class StatePolicy:
    pair_weight: float
    direction_weight: float
    bind_missing_source: bool = False


@dataclass(frozen=True)
class PrefixState:
    dialogue: object
    turn: object
    venue_cases: tuple
    literals: tuple
    hints: tuple


def relation_targets(dialogues):
    answers = []
    for d in dialogues:
        earlier = ['', '']
        origins = [ABSENT, ABSENT]
        for t in d.prefixes:
            row = []
            for j in range(2):
                i = 3+j
                wanted = t.reference[i]
                origin = t.explicit[i]
                if '' in wanted:
                    tag = ABSENT
                elif origin in SLOTS[:3]:
                    tag = PLACE+SLOTS.index(origin)
                elif earlier[j] in wanted and earlier[j]:
                    tag = origins[j]
                else:
                    overlap = [k for k in range(3) if wanted & (t.reference[k]-{''})]
                    tag = PLACE+overlap[0] if len(overlap) == 1 else LITERAL
                row.append(tag)
                earlier[j] = min(wanted)
                origins[j] = tag
            answers.append(row)
    return np.asarray(answers)


def context_matrix(dialogues, features, evidence):
    last, index = [], 0
    for d in dialogues:
        focus = index
        for turn in d.prefixes:
            if TAXI.search(turn.user) or (evidence[index].current_taxi and any(v is not None for v in evidence[index].directions)):
                focus = index
            last.append(focus)
            index += 1
    if index != features.shape[0]:
        raise ValueError('Persistent state inputs do not match user turns')
    return sparse.hstack((features, features[np.asarray(last)]*.85), format='csr')


def venue_example(dialogue, turn, slot, options, old, priors, history):
    weights, features = [], []
    current = turn.log_keys[slot]
    for option in options:
        value = priors[option][0][priors[option][1].argmax()] if isinstance(option, tuple) else (option or '')
        is_field = isinstance(option, tuple)
        strengths = history_features(value, slot, history)
        features.append([int(bool(value)), int(option == old), len(current)/3, log1p(turn.timestamp),
                         int(is_field), int(is_field and dialogue.public[option].speaker == 'USER'),
                         int(bool(current) and option == current[0]), int(option in current),
                         1./(1.+turn.timestamp-option[1]) if is_field else 0.,
                         int(is_field and value in dialogue.public[option].text_mentions),
                         int(value == turn.user_values[slot]), int(value == turn.system_values[slot]),
                         *strengths])
        weights.append(World((value,), (), (option,), 1.5 if option == old else 1.))
    return Case(dialogue.key, turn.timestamp, {}, (), tuple(weights), np.asarray(features),
                (turn.reference[slot],), {})


def prepare(dialogues, matrix, augmented, evidence, bundle):
    legacy = paired_programs(dialogues, matrix, bundle['heads'], augmented, bundle['fitted'], evidence,
                             bundle['joint'], POLICIES['earlier_edit'])
    cached = {}
    for row, (d, t, state, _, _) in enumerate(legacy):
        if d.key not in cached:
            priors = {h: prior(f, bundle['vocab'][h[0]], .9) for h, f in d.public.items()}
            cached = {d.key: (priors, [], [None]*3, [None]*3, [None]*2, [None]*2)}
        priors, history, last_user, last_system, current, older_hints = cached[d.key]
        u, s = ' '+canonical(t.user)+' ', ' '+canonical(t.system)+' '
        taxi = bool(TAXI.search(t.user) or TAXI.search(t.system))
        history.append((t.timestamp, u, s, bool(AFFIRM.search(u)), bool(REJECT.search(u)), taxi))
        examples = []
        for i in range(3):
            last_user[i] = t.user_values[i] or last_user[i]
            last_system[i] = t.system_values[i] or last_system[i]
            options = tuple(dict.fromkeys((state[i], None, *t.log_keys[i], last_user[i], last_system[i])))
            examples.append(venue_example(d, t, i, options, state[i], priors, history))
        for j, hint in enumerate(evidence[row].directions):
            if taxi or evidence[row].current_taxi:
                current[j] = t.user_values[3+j] or current[j]
                if hint is not None:
                    older_hints[j] = hint
        yield PrefixState(d, t, tuple(examples), tuple(current), tuple(older_hints))


def fit(dialogues, features, examples):
    targets = relation_targets(dialogues)
    paid = np.asarray([t.taxi_seen for d in dialogues for t in d.prefixes])
    weights = np.where(paid, 2.5, 1.)
    def classifier(y):
        return SGDClassifier(loss='log_loss', alpha=.000035, max_iter=22, tol=None, average=True,
                             random_state=59).fit(features, y, sample_weight=weights)
    models = [classifier(targets[:, i]) for i in range(2)]
    models.append(classifier(SIZE*targets[:, 0]+targets[:, 1]))
    venues = [calibrate([p.venue_cases[i] for p in examples], .075) for i in range(3)]
    return models, venues


def persistent_programs(features, examples, fitted, policy):
    heads, venues = fitted
    local = np.stack([probabilities(m, features, SIZE) for m in heads[:2]], axis=1)
    paired = probabilities(heads[2], features, SIZE**2).reshape(-1, SIZE, SIZE)
    current = None
    for row, example in enumerate(examples):
        d, turn = example.dialogue, example.turn
        if d.key != current:
            current = d.key
            state = [None]*5
            previous = [ABSENT, ABSENT]
        commands, plan = [], []
        for i, (condition, model) in enumerate(zip(example.venue_cases, venues, strict=True)):
            option = condition.worlds[model.world_probabilities(condition).argmax()].plan[0]
            if option != state[i]:
                command = Assignment(i, option)
                command.apply(state)
                commands.append(command)
            plan.append(KEEP)
        by_role = []
        for j in range(2):
            options = {ABSENT: None}
            if example.literals[j] is not None:
                options[LITERAL] = example.literals[j]
            for src in range(3):
                if state[src] is not None:
                    options[PLACE+src] = state[src]
                elif turn.log_keys[src]:
                    options[PLACE+src] = turn.log_keys[src][0]
            by_role.append(options)

        def objective(a, b):
            joint = policy.pair_weight*paired[row, a, b]+(1.-policy.pair_weight)*local[row, 0, a]*local[row, 1, b]
            evidence = sum(src is not None and action == PLACE+src for action, src in zip((a, b), example.hints, strict=True))
            value = np.log(max(joint, 1e-14))+policy.direction_weight*evidence
            if by_role[0][a] is not None and by_role[0][a] == by_role[1][b]:
                value -= 1.8
            return value

        actions = max(((a, b) for a in by_role[0] for b in by_role[1]), key=lambda pair: objective(*pair))
        for j, action in enumerate(actions):
            value = by_role[j][action]
            if action >= PLACE:
                src, i = action-PLACE, j+3
                if state[src] is None and policy.bind_missing_source:
                    attach = Assignment(src, value)
                    attach.apply(state)
                    commands.append(attach)
                if action == previous[j] and state[i] is not None and not TAXI.search(turn.user) and example.hints[j] == src:
                    value = state[i]
                operation = COPY+src
            else:
                operation = CLEAR if action == ABSENT else KEEP
            if value != state[j+3]:
                assign = Assignment(j+3, value)
                assign.apply(state)
                commands.append(assign)
            plan.append(operation)
            previous[j] = action
        yield d, turn, tuple(state), tuple(plan), tuple(commands)
