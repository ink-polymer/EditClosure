"""Finite beliefs over closed venue/route programs and their field values."""

from collections import defaultdict
from dataclasses import dataclass
from math import log

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax, xlogy

from .benchmark_edit_closure_entities import prior
from .edit_closure_entities import SLOTS, BindingPolicy, canonical
from .edit_closure_taxi_pairs import RoutePolicy, paired_programs


PLANS = ((RoutePolicy(.7, 1.4, 1.5), True, True), (RoutePolicy(.7, 1.4, 1.5), True, False),
         (RoutePolicy(0., 1.4, 0.), True, True), (RoutePolicy(0., 1.4, 0.), True, False),
         (RoutePolicy(.8, 3., 3.), True, True), (RoutePolicy(.3, .2, 0.), True, True),
         (RoutePolicy(1., 0., 3.), True, True), (RoutePolicy(.65, 2.3, 2.), True, True))
VALUES_PER_FIELD = 4
WORLDS_PER_PLAN = 9


@dataclass(frozen=True)
class World:
    answer: tuple
    assignment: tuple
    plan: tuple
    proposal_mass: float


@dataclass(frozen=True)
class Case:
    dialogue: str
    turn: int
    priors: dict
    fields: tuple
    worlds: tuple
    features: np.ndarray
    reference: tuple
    hidden: dict


def valid(answer, reference):
    return all(value in targets for value, targets in zip(answer, reference, strict=True))


def completions(plan, prior_values, votes, limit=WORLDS_PER_PLAN):
    """First bound the candidate world set, then use exact inference on that set."""
    fields = sorted({h for h in plan if isinstance(h, tuple)})
    beam = [({}, 1.)]
    for field in fields:
        values, probabilities = prior_values[field]
        best = np.argsort(-probabilities, kind='stable')[:VALUES_PER_FIELD]
        expanded = [({**current, field: values[j]}, weight*probabilities[j])
                    for current, weight in beam for j in best]
        beam = sorted(expanded, key=lambda item: -item[1])[:limit]
    total = sum(w for _, w in beam)
    return [World(tuple(assignment[h] if isinstance(h, tuple) else (h or '') for h in plan),
                  tuple(sorted(assignment.items())), plan, votes*weight/total) for assignment, weight in beam]


def represents(world, turn, priors, votes, directions, alternative_count):
    text, system = ' '+canonical(turn.user)+' ', ' '+canonical(turn.system)+' '
    part = [len(votes)/len(PLANS), int(0 in votes), log(1.+alternative_count), log(1.+turn.timestamp),
            sum(isinstance(h, tuple) for h in world.plan), len(world.assignment),
            log(max(world.proposal_mass, 1e-10)), *(int(i in votes) for i in range(len(PLANS)))]
    for i, (value, binding) in enumerate(zip(world.answer, world.plan, strict=True)):
        part.extend((bool(value), bool(value and ' '+value+' ' in text), bool(value and ' '+value+' ' in system)))
        if isinstance(binding, tuple):
            names, p = priors[binding]
            index = names.index(value)
            part.extend((1., log(1.+turn.timestamp-binding[1]), float(p[index]), int(index == p.argmax())))
        else:
            part.extend((0., 0., 0., 0.))
        if i >= 3:
            source = directions[i-3]
            matches = [j for j, ref in enumerate(world.plan[:3]) if binding is not None and binding == ref]
            part.extend((len(matches), int(source in matches), int(source is not None and source not in matches)))
    part.append(int(bool(world.answer[-2]) and world.answer[-2] == world.answer[-1]))
    return part


def alternative_venue_bindings(plans, turn, public):
    """Propose causal rewrites using only reported field identities and prior plans."""
    alternatives = []
    for i, keys in enumerate(turn.log_keys):
        acknowledged = next((h for h in keys if public[h].speaker == 'USER'), None)
        options = [*(p[i] for p in plans), acknowledged, keys[0] if keys else None, None]
        alternatives.append(tuple(dict.fromkeys(options)))
    repairs = {}
    for plan, votes in plans.items():
        for i, options in enumerate(alternatives):
            current = plan[i]
            for value in options:
                if value == current:
                    continue
                modified = list(plan)
                modified[i] = value
                score = .55*len(votes) if value is not None else .4*len(votes)
                candidates = [tuple(modified)]
                # Preserve the captured binding as a distinct hypothesis when rescoping a COPY.
                if current is not None and value is not None:
                    for j in (3, 4):
                        if plan[j] == current:
                            modified[j] = value
                    candidates.append(tuple(modified))
                for choice in candidates:
                    if choice not in plans and (choice not in repairs or score > repairs[choice][1]):
                        repairs[choice] = (votes, score)
    return sorted(repairs.items(), key=lambda pair: -pair[1][1])[:20]


def extended_features(world, turn, public, generated):
    out = [int(generated)]
    for i, value in enumerate(world.answer[:3]):
        keys = turn.log_keys[i]
        field = world.plan[i]
        out.extend((int(bool(keys)), int(bool(value) and not keys), int(field in keys),
                    int(bool(keys) and field == keys[0]),
                    int(isinstance(field, tuple) and public[field].speaker == 'USER'),
                    int(isinstance(field, tuple) and value in public[field].text_mentions),
                    sum(value in public[h].text_mentions for h in keys)/max(1, len(keys))))
    for binding in world.plan[3:]:
        out.extend((int(isinstance(binding, tuple) and public[binding].speaker == 'USER'),
                    int(isinstance(binding, tuple) and binding in turn.log_keys[binding[0]])))
    return out


def form_cases(dialogues, matrix, augmented, evidence, bundle, expanded=False):
    streams = [paired_programs(dialogues, matrix, bundle['heads'], augmented, bundle['fitted'], evidence,
                                policy, BindingPolicy(align=align, fill=fill)) for policy, align, fill in PLANS]
    hand = {}
    for row, variants in enumerate(zip(*streams, strict=True)):
        dialogue, turn, _, _, _ = variants[0]
        available = tuple(h for group in turn.log_keys for h in group)
        if not turn.taxi_seen or len(available) < 2:
            continue
        if any((d.key, t.timestamp) != (dialogue.key, turn.timestamp) for d, t, *_ in variants):
            raise ValueError('Plan variants disagree on chronological order')
        if any(h[1] >= turn.timestamp for h in available):
            raise ValueError('A historical field is visible too early')
        if dialogue.key not in hand:
            hand = {dialogue.key: {h: prior(f, bundle['vocab'][h[0]], .9) for h, f in dialogue.public.items()}}
        local = hand[dialogue.key]
        plans = defaultdict(list)
        for i, (_, _, plan, _, _) in enumerate(variants):
            plans[plan].append(i)
        worlds, features = [], []
        candidates = [(p, v, len(v), False) for p, v in plans.items()]
        if expanded:
            candidates.extend((p, v, w, True) for p, (v, w) in alternative_venue_bindings(plans, turn, dialogue.public))
        for plan, votes, weight, generated in candidates:
            for proposal in completions(plan, local, weight, 3 if generated else WORLDS_PER_PLAN):
                worlds.append(proposal)
                feats = represents(proposal, turn, local, votes, evidence[row].directions, len(plans))
                if expanded:
                    feats += extended_features(proposal, turn, dialogue.public, generated)
                features.append(feats)
        yield Case(dialogue.key, turn.timestamp, {h: local[h] for h in available}, available, tuple(worlds),
                   np.asarray(features, dtype=np.float64), turn.reference, {h: dialogue.hidden[h] for h in available})


@dataclass(frozen=True)
class Calibrator:
    mean: np.ndarray
    spread: np.ndarray
    weight: np.ndarray

    def world_probabilities(self, case):
        x = (case.features-self.mean)/self.spread
        return softmax(x@self.weight+np.log([w.proposal_mass for w in case.worlds]))


def calibrate(cases, l2, partial=0.):
    data = []
    for c in cases:
        slot = np.asarray([[y in g for y, g in zip(w.answer, c.reference, strict=True)] for w in c.worlds]).T
        complete = slot.all(axis=0)
        masks = np.vstack((complete, slot)) if partial else complete[None]
        strength = np.array([1., *([partial/len(SLOTS)]*len(SLOTS))]) if partial else np.ones(1)
        use = masks.any(axis=1) & ~masks.all(axis=1)
        if use.any():
            data.append((c, masks[use], strength[use]))
    if not data:
        raise ValueError('No calibration case has its reference among the closed worlds')
    X = np.concatenate([c.features for c, _, _ in data])
    center = X.mean(axis=0)
    scale = np.maximum(X.std(axis=0), .2)
    inputs = [((c.features-center)/scale, np.log([w.proposal_mass for w in c.worlds]), masks, weights)
              for c, masks, weights in data]

    def objective(coef):
        loss = .5*l2*(coef@coef)
        gradient = l2*coef
        for x, base, masks, weights in inputs:
            confidence = x@coef+base
            log_prob = confidence-logsumexp(confidence)
            selected = np.where(masks, log_prob[None], -np.inf)
            scores = logsumexp(selected, axis=1)
            loss -= float(weights@scores)/len(inputs)
            conditioned = np.exp(selected-scores[:, None])
            gradient += x.T@(weights.sum()*np.exp(log_prob)-weights@conditioned)/len(inputs)
        return loss, gradient

    result = minimize(objective, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success:
        raise ValueError(f'Belief calibration failed: {result.message}')
    return Calibrator(center, scale, result.x)


def joint_table(case, field, labels, classes, probability, rate):
    names, background = case.priors[field]
    where = {name: i for i, name in enumerate(names)}
    universe = np.bincount(classes, weights=probability, minlength=len(labels))
    anonymous = np.zeros(len(labels))
    specified = np.zeros((len(names), len(labels)))
    for world, column, weight in zip(case.worlds, classes, probability, strict=True):
        associated = dict(world.assignment).get(field)
        if associated is None:
            anonymous[column] += weight
        else:
            specified[where[associated], column] += weight
    table = rate/len(names)*universe[None]+(1.-rate)*(specified+np.outer(background, anonymous))
    return table


def candidate_predictions(case, model, rate):
    p = model.world_probabilities(case)
    labels = tuple(dict.fromkeys(w.answer for w in case.worlds))
    index = {key: i for i, key in enumerate(labels)}
    classes = np.array([index[w.answer] for w in case.worlds])
    probabilities = np.bincount(classes, weights=p, minlength=len(labels))
    initial = labels[probabilities.argmax()]
    diffs = np.asarray([[a != b for a, b in zip(label, initial, strict=True)] for label in labels])
    one_slot = [(~np.delete(diffs, i, axis=1).any(axis=1)).nonzero()[0] for i in range(len(SLOTS))]
    concepts = {}
    for field in case.fields:
        table = joint_table(case, field, labels, classes, p, rate)
        outcomes = table.argmax(axis=1)
        exact = float(table.max(axis=1).sum())
        masses = table.sum(axis=1)
        ec2 = -.5*float(masses@(masses**2-np.sum(table**2, axis=1)))
        information = float(xlogy(table, table).sum()-xlogy(masses, masses).sum()-xlogy(probabilities, probabilities).sum())
        best = max(one_slot, key=lambda cols: table[:, cols].max(axis=1).sum())
        restricted = table[:, best]
        local = best[restricted.argmax(axis=1)]
        concepts[field] = ((exact, ec2, information, float(restricted.max(axis=1).sum())),
                           [labels[i] for i in outcomes], [labels[i] for i in local])
    return initial, concepts
