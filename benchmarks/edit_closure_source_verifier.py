"""Verify a single proposed taxi source switch against preserving the current sources."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge

from .edit_closure_copy_rank import context_features, read_view, witness_text
from .edit_closure_entities import canonical, explicit_reference
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize, opening
from .edit_closure_replan import slot_source


@dataclass(frozen=True)
class VerifyFrame:
    rank: object
    history: tuple

    @property
    def case(self):
        return self.rank.case


@dataclass(frozen=True)
class Proposed:
    index: int
    role: int
    features: np.ndarray


@dataclass(frozen=True)
class Verifier:
    scale: np.ndarray
    intercept: np.ndarray
    coefficients: np.ndarray

    def gains(self, features):
        return np.clip(features/self.scale @ self.coefficients + self.intercept, -1., 1.)


def response_evidence(frame, field, value):
    """Only the paid name and the visible prefix may support an endpoint switch."""
    mentions = []
    current = frame.case.turn
    for stamp, user, system, directions in frame.history:
        evidence = witness_text(user, system, value)
        mentions.append((current-stamp, evidence, directions))
    latest = min((age for age, info, _ in mentions if info[0] or info[1]), default=None)
    return tuple((
        0. if latest is None else 1./(1.+latest),
        max((1./(1.+age) for age, info, _ in mentions if info[role+2]), default=0.),
        max((1./(1.+age) for age, _, typed in mentions if typed[role] == field[0]), default=0.),
        max((1./(1.+age) for age, _, typed in mentions if typed[role] is not None and typed[role] != field[0]), default=0.),
    ) for role in range(2))


def public_history(prefixes):
    return tuple((p.timestamp, ' '+canonical(p.user)+' ', ' '+canonical(p.system)+' ',
                  tuple(explicit_reference(p.user, i) for i in range(2))) for p in prefixes[-7:])


def score_candidates(frame, read, value, old, local=False, fixed=False, evidence=None):
    rank = frame.rank
    case = frame.case
    features, eligible = context_features(rank, read, value, evidence)
    before = case.worlds[rank.start]
    if fixed:
        eligible &= np.asarray([w.plan == before.plan for w in case.worlds])
    if local:
        for i in np.flatnonzero(eligible):
            after = materialize(case.worlds[i], read.key, value)
            eligible[i] = sum(a != b for a, b in zip(before.answer, after, strict=True)) <= 1
    likelihood = read.emission[read.buckets.get(value, read.buckets[None])]
    scores = np.log(np.maximum(rank.prior, 1e-14))+np.log(np.maximum(likelihood, 1e-14))+old['blend']*old['ranker'].score(features)
    return scores, features, eligible


def candidates(frame, read, value, old, local=False, fixed=False, observed=None):
    case = frame.case
    scores, features, admissible = score_candidates(frame, read, value, old, local, fixed, observed)
    keep = admissible & ~read.source_delta.any(axis=1)
    anchor = int(np.where(keep, scores, -np.inf).argmax())
    if fixed:
        return anchor, []
    witness = response_evidence(frame, read.key, value)
    output = []
    for role in range(2):
        to_field = np.asarray([w.plan[3+role] == read.key for w in case.worlds])
        fit = admissible & to_field & read.source_delta[:, role] & ~read.source_delta[:, 1-role]
        if not np.any(fit):
            continue
        idx = int(np.where(fit, scores, -np.inf).argmax())
        alternative, original = case.worlds[idx], case.worlds[anchor]
        before = materialize(original, read.key, value)
        after = materialize(alternative, read.key, value)
        changed_slots = [a != b for a, b in zip(before, after, strict=True)]
        info = np.r_[features[idx]-features[anchor], scores[idx]-scores[anchor], float(role),
                     *witness[role], *witness[1-role], *changed_slots, opening(alternative) == read.key,
                     *[slot_source(original.plan[role+3]) == i for i in range(-1, 3)]]
        output.append(Proposed(idx, role, info))
    return anchor, output


def fit_verifier(frames, old, trust, rate):
    rows, exact, sources, weights = [], [], [], []
    rng = np.random.default_rng(4723)
    for frame in frames:
        for q in frame.case.fields:
            read = read_view(frame.rank, q, rate, trust)
            actual = frame.case.hidden[q]
            noise = read.names[rng.integers(len(read.names))]
            for value, probability in ((actual, 1.-rate), (noise, rate)):
                anchor, options = candidates(frame, read, value, old)
                if not options:
                    continue
                base = frame.case.worlds[anchor]
                targets = frame.case.reference
                exact_base = int(valid(materialize(base, q, value), targets))
                for prop in options:
                    choice = frame.case.worlds[prop.index]
                    row = prop.features
                    exact_delta = int(valid(materialize(choice, q, value), targets))-exact_base
                    endpoint = frame.case.sources[prop.role]
                    source_delta = (int(slot_source(choice.plan[3+prop.role]) == endpoint)
                                    - int(slot_source(base.plan[3+prop.role]) == endpoint)) if endpoint >= 0 else np.nan
                    rows.append(row)
                    exact.append(exact_delta)
                    sources.append(source_delta)
                    weights.append(probability/(len(frame.case.fields)*len(options)))
    x, exact, sources, weights = map(np.asarray, (rows, exact, sources, weights))
    labeled = np.isfinite(sources)
    if not labeled.any():
        raise ValueError('The verifier needs historical source annotations on the training split')
    scale = np.maximum(.15, x.std(axis=0))
    a = Ridge(alpha=2.5).fit(x/scale, exact, sample_weight=weights)
    b = Ridge(alpha=2.5).fit(x[labeled]/scale, sources[labeled], sample_weight=weights[labeled])
    model = Verifier(scale, np.asarray([a.intercept_, b.intercept_]), np.column_stack((a.coef_, b.coef_)))
    counts = {'pairs': len(x), 'source_pairs': int(labeled.sum()), 'exact_wins': int((exact > 0).sum()),
              'exact_losses': int((exact < 0).sum()), 'source_wins': int((sources > 0).sum()), 'source_losses': int((sources < 0).sum())}
    return model, counts


def verified_choice(anchor, options, verifier, source_floor, gain_floor):
    best, gain = anchor, gain_floor
    for proposed in options:
        exact, source = verifier.gains(proposed.features)
        joint = exact+.25*source
        if source >= source_floor and joint > gain:
            best, gain = proposed.index, joint
    return best
