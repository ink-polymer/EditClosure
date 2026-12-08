"""Learn which closed plan to commit after purchasing one historical field."""

from dataclasses import dataclass
from math import log1p

import numpy as np
from sklearn.linear_model import LogisticRegression

from .edit_closure_entities import canonical, explicit_reference
from .edit_closure_entity_context import named_role
from .edit_closure_open_replan import materialize, opening, read_heads, replan_open, response_channel
from .edit_closure_replan import slot_source


@dataclass(frozen=True)
class RankFrame:
    case: object
    turn: object
    prior: np.ndarray
    start: int
    previous: dict
    allowed_names: dict


@dataclass(frozen=True)
class RankRead:
    key: tuple
    names: tuple
    emission: np.ndarray
    buckets: dict
    features: np.ndarray
    allowed: np.ndarray
    pending: np.ndarray
    source_delta: np.ndarray


@dataclass(frozen=True)
class Reranker:
    scale: np.ndarray
    weights: np.ndarray

    def score(self, feature):
        return (feature/self.scale)@self.weights


@dataclass(frozen=True)
class UtilityModel:
    scale: np.ndarray
    weights: np.ndarray

    def score(self, rows):
        return np.asarray(rows)/self.scale @ self.weights


def frame_view(case, turn, frozen, rate):
    start, previous = replan_open(case, frozen['prior'], rate, frozen['trust'], frozen['guard'])
    return RankFrame(case, turn, frozen['prior'].world_probabilities(case), start, previous, read_heads(case))


def read_view(frame, q, rate, trust):
    case, before = frame.case, frame.case.worlds[frame.start]
    names, lexical = case.priors[q]
    assignments = [dict(w.assignment).get(q) for w in case.worlds]
    conditional, mapping = response_channel(names, lexical, frame.allowed_names[q], assignments, rate, trust)
    pending = np.asarray([opening(w) == q for w in case.worlds])
    allowed = np.asarray([opening(w) is None or opening(w) == q for w in case.worlds])
    new = np.asarray([[int(w.plan[i] == q) for i in range(5)] for w in case.worlds])
    sources_before = [slot_source(v) for v in before.plan[3:]]
    changed = np.asarray([[slot_source(v) != old for v, old in zip(w.plan[3:], sources_before, strict=True)]
                          for w in case.worlds])
    old = np.asarray([int(v == q) for v in before.plan])
    changes = np.asarray([[a != b for a, b in zip(w.plan, before.plan, strict=True)] for w in case.worlds])
    features = np.column_stack((case.features, np.log(np.maximum(frame.prior, 1e-14)),
                                np.broadcast_to(old, new.shape), new, changes, changed, pending,
                                new.sum(axis=1), changed.sum(axis=1)))
    return RankRead(q, names, conditional, dict(zip((*names, None), mapping, strict=True)),
                    features, allowed, pending, changed)


def witness(turn, value):
    user, system = ' '+canonical(turn.user)+' ', ' '+canonical(turn.system)+' '
    return witness_text(user, system, value)


def witness_text(user, system, value):
    if not value:
        return False, False, False, False
    token = ' '+value+' '
    mention = token in user
    return mention, token in system, mention and named_role(user, token, 0), mention and named_role(user, token, 1)


def context_features(frame, read, value, evidence=None):
    k = read.buckets.get(value, read.buckets[None])
    observed = read.emission[k]
    mark = value not in frame.allowed_names[read.key]
    allowed = read.allowed & (~read.pending | mark)
    evidence = witness(frame.turn, value) if evidence is None else evidence
    mention, system, pickup, dropoff = evidence
    coupled = read.features[:, -2]
    post = np.column_stack((np.log(np.maximum(observed, 1e-14)), observed, read.pending*mention,
                            read.pending*system, read.pending*pickup, read.pending*dropoff,
                            coupled*mention, coupled*system,
                            read.source_delta[:, 0]*pickup, read.source_delta[:, 1]*dropoff,
                            read.pending*(value not in read.buckets)))
    return np.column_stack((read.features, post)), allowed


def training_reward(frame, read, value, source_weight):
    case = frame.case
    label = np.asarray(case.sources)
    targets = case.reference
    reward = []
    for i, world in enumerate(case.worlds):
        if not read.allowed[i]:
            reward.append(-1.)
            continue
        outcome = materialize(world, read.key, value)
        match = [v in ref for v, ref in zip(outcome, targets, strict=True)]
        correct_source = sum(gold >= 0 and slot_source(k) == gold for gold, k in zip(label, world.plan[3:], strict=True))
        reward.append(float(all(match))+.08*sum(match)+source_weight*correct_source)
    return np.asarray(reward)


def fit_reranker(frames, trust, rate):
    pairs, weights = [], []
    rng = np.random.default_rng(3421)
    for frame in frames:
        for q in frame.case.fields:
            read = read_view(frame, q, rate, trust)
            actual = frame.case.hidden[q]
            synthetic = read.names[rng.integers(len(read.names))]
            for value, mixture in ((actual, 1.-rate), (synthetic, rate)):
                x, allowed = context_features(frame, read, value)
                reward = training_reward(frame, read, value, .22)
                feasible = np.flatnonzero(allowed)
                best = reward[feasible].max()
                if best == reward[feasible].min():
                    continue
                likelihood = frame.prior*read.emission[read.buckets.get(value, read.buckets[None])]
                winners = feasible[reward[feasible] == best]
                winners = sorted(winners, key=lambda i: -likelihood[i])[:2]
                losers = feasible[reward[feasible] < best]
                losers = sorted(losers, key=lambda i: -likelihood[i])[:3]
                strength = mixture/max(1, len(winners)*len(losers)*len(frame.case.fields))
                for win in winners:
                    for lose in losers:
                        diff = x[win]-x[lose]
                        weight = strength*(reward[win]-reward[lose])
                        pairs.extend((diff, -diff))
                        weights.extend((weight, weight))
    matrix = np.asarray(pairs)
    scale = np.maximum(matrix.std(axis=0), .20)
    targets = np.tile([1, 0], len(matrix)//2)
    model = LogisticRegression(C=1.5, max_iter=350, fit_intercept=False).fit(matrix/scale, targets, sample_weight=weights)
    return Reranker(scale, model.coef_[0]), len(matrix)//2


def rank_after_read(frame, read, value, reranker, blend, local=False, evidence=None, fixed=False, source_penalty=0.):
    """Decide once given the single paid response and the public prefix."""
    x, eligible = context_features(frame, read, value, evidence)
    if fixed:
        start = frame.case.worlds[frame.start].plan
        eligible &= np.asarray([w.plan == start for w in frame.case.worlds])
    if local:
        before = frame.case.worlds[frame.start].answer
        for i in np.flatnonzero(eligible):
            output = materialize(frame.case.worlds[i], read.key, value)
            eligible[i] = sum(a != b for a, b in zip(before, output, strict=True)) <= 1
    score = np.log(np.maximum(frame.prior, 1e-14))+x[:, -11]+blend*reranker.score(x)
    if source_penalty:
        current = witness(frame.turn, value) if evidence is None else evidence
        unsupported = read.source_delta.copy()
        for role in range(2):
            if current[role+2] or explicit_reference(frame.turn.user, role) == read.key[0]:
                unsupported[:, role] &= np.asarray([w.plan[role+3] != read.key for w in frame.case.worlds])
        score -= source_penalty*unsupported.sum(axis=1)
    return int(np.where(eligible, score, -np.inf).argmax())


def read_forecast(frame, read, reranker, blend):
    """Forecast the new decoder from hypothetical public response buckets."""
    answers = [w.answer for w in frame.case.worlds]
    base = frame.case.worlds[frame.start]
    representatives = {read.buckets[None]: ''}
    for name in read.names:
        representatives.setdefault(read.buckets[name], name)
    mass = read.emission@frame.prior
    expected, opened, linked, rerouted, covered = 0., 0., 0., 0., 0.
    for k, name in representatives.items():
        if not mass[k]:
            continue
        i = rank_after_read(frame, read, name, reranker, blend)
        plan = frame.case.worlds[i]
        posterior = frame.prior*read.emission[k]
        expected += sum(p for p, answer in zip(posterior, answers, strict=True) if answer == plan.answer)
        opened += mass[k]*read.pending[i]
        linked += mass[k]*sum(s == read.key for s in plan.plan)
        rerouted += mass[k]*int(any(slot_source(x) != slot_source(y) for x, y in zip(base.plan[3:], plan.plan[3:], strict=True)))
        covered += mass[k]*int(plan.answer != base.answer)
    return [expected, opened, linked, rerouted, covered]


def query_features(frame, q, reranker=None, blend=None, trust=None):
    case = frame.case
    names, prior = case.priors[q]
    best = names[int(prior.argmax())]
    before = case.worlds[frame.start]
    shares = [int(h == q) for h in before.plan]
    times = frame.turn.log_keys[q[0]]
    hosted = frame.previous[q]
    p = frame.prior
    downstream = np.asarray([sum(h == q for h in world.plan[3:]) for world in case.worlds])
    consumers = np.asarray([sum(h == q for h in world.plan) for world in case.worlds])
    open_here = np.asarray([opening(world) == q for world in case.worlds])
    base = [*hosted.scores, *shares, *(q[0] == i for i in range(3)), log1p(case.turn-q[1]),
            int(q == times[0]), len(times), float(prior.max()), float(prior@prior), *witness(frame.turn, best),
            float(p@consumers), float(p@downstream), float(p@open_here), float(p@(consumers > 1))]
    if reranker is not None:
        base += read_forecast(frame, read_view(frame, q, .25, trust), reranker, blend)
    return base
