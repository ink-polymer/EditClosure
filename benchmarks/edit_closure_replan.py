"""Use a single historical response to select a complete immutable COPY plan."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from math import log, log1p

import numpy as np
from scipy.special import xlogy

from .benchmark_edit_closure_entities import prior
from .edit_closure_entities import SLOTS, TAXI, VENUES, canonical
from .edit_closure_entity_belief import Case, completions
from .edit_closure_entity_context import named_role
from .edit_closure_taxi_activity import revise
from .edit_closure_taxi_pairs import probabilities
from .edit_closure_taxi_state import ABSENT, LITERAL, PLACE, SIZE, persistent_programs


def mode_name(binding, priors):
    if not isinstance(binding, tuple):
        return binding or ''
    names, p = priors[binding]
    return names[int(p.argmax())]


def slot_source(binding):
    return binding[0] if isinstance(binding, tuple) else -1


def rank(mapping, limit):
    return sorted(mapping, key=mapping.__getitem__, reverse=True)[:limit]


def venue_options(example, venue_heads, alive):
    options = []
    for i, (case, model) in enumerate(zip(example.venue_cases, venue_heads, strict=True)):
        mass = model.world_probabilities(case)
        raw = {w.plan[0]: float(p) for w, p in zip(case.worlds, mass, strict=True) if w.plan[0] is not None}
        total = max(sum(raw.values()), 1e-10)
        choices = {key: max(1e-8, alive[i]*weight/total) for key, weight in raw.items()}
        choices[None] = max(1e-8, 1.-alive[i]) if raw else 1.
        options.append({k: choices[k] for k in rank(choices, 3)})
    return options


def endpoint_options(example, priors, anchor, local, gated, role):
    t = example.turn
    raw = {None: max(1e-8, 1.-gated)}
    literal = example.literals[role]
    if literal:
        raw[literal] = max(1e-8, gated*local[LITERAL])
    user = ' '+canonical(t.user)+' '
    for source, keys in enumerate(t.log_keys):
        choices = {h: (.78**index)*(1.6 if example.dialogue.public[h].speaker == 'USER' else 1.)
                   for index, h in enumerate(keys)}
        fixed = anchor[3+role]
        if isinstance(fixed, tuple) and fixed[0] == source:
            choices[fixed] = max(choices.get(fixed, 0.), 1.15)
        for key in choices:
            name = mode_name(key, priors)
            if TAXI.search(t.user) and named_role(user, ' '+name+' ', role):
                choices[key] *= 3.
        common = 1.8 if example.hints[role] == source else 1.
        total = max(sum(choices.values()), 1e-10)
        for key in rank(choices, 2):
            raw[key] = max(1e-8, gated*local[PLACE+source]*common*choices[key]/total)
    fixed = anchor[3+role]
    if fixed is not None and fixed not in raw:
        raw[fixed] = max(1e-8, gated*local[LITERAL])
    return raw


def role_tag(binding):
    return PLACE+binding[0] if isinstance(binding, tuple) else (LITERAL if binding else ABSENT)


def proposal_plans(options, pair, local, anchor):
    venues, endpoints = options[:3], options[3:]
    starts = {v: sum(log(p[k]) for k, p in zip(v, venues, strict=True)) for v in product(*venues)}
    endings = {}
    for a, b in product(*endpoints):
        i, j = role_tag(a), role_tag(b)
        ratio = pair[i, j]/max(local[0, i]*local[1, j], 1e-8)
        value = log(endpoints[0][a])+log(endpoints[1][b])+.6*log(max(.1, min(10., ratio)))
        if a is not None and a == b:
            value -= 2.0
        endings[a, b] = value
    proposals = {}
    for v, taxi in product(rank(starts, 9), rank(endings, 15)):
        agreement = sum(isinstance(k, tuple) and k == v[k[0]] for k in taxi)
        proposals[v+taxi] = starts[v]+endings[taxi]+.35*agreement
    retained = {p: proposals[p] for p in rank(proposals, 32)}
    for taxi in rank(endings, 9):
        key = max((p for p in proposals if p[3:] == taxi), key=proposals.__getitem__)
        retained[key] = proposals[key]
    high = max(retained.values())
    retained.setdefault(anchor, high-.8)
    return {key: float(np.exp(max(-12., value-high))) for key, value in retained.items()}


def plan_features(world, example, priors, anchor, alive, local):
    t = example.turn
    user, system = ' '+canonical(t.user)+' ', ' '+canonical(t.system)+' '
    data = [log1p(t.timestamp), world.plan == anchor, log(world.proposal_mass),
            len(world.assignment), sum(a == b for a, b in zip(world.plan, anchor, strict=True))]
    for i, (key, value) in enumerate(zip(world.plan, world.answer, strict=True)):
        is_field = isinstance(key, tuple)
        data.extend((bool(value), key == anchor[i], is_field, alive[i] if value else 1.-alive[i],
                     bool(value and ' '+value+' ' in user), bool(value and ' '+value+' ' in system),
                     is_field and key in tuple(h for g in t.log_keys for h in g),
                     1./(1.+t.timestamp-key[1]) if is_field else 0.,
                     is_field and example.dialogue.public[key].speaker == 'USER',
                     is_field and value in example.dialogue.public[key].text_mentions,
                     is_field and value == mode_name(key, priors)))
        if i >= 3:
            tag = role_tag(key)
            data.extend((float(local[i-3, tag]), *(tag == j for j in range(SIZE)),
                         example.hints[i-3] is not None and tag == PLACE+example.hints[i-3],
                         bool(value and named_role(user, ' '+value+' ', i-3)),
                         is_field and key == world.plan[key[0]]))
    data.append(bool(world.answer[3] and world.answer[3] == world.answer[4]))
    return data


@dataclass(frozen=True)
class ReplanCase(Case):
    sources: tuple


def build_cases(context, examples, parser, policy, presence, thresholds, vocabulary, overlay=None):
    route, venues = parser
    local = np.stack([probabilities(model, context, SIZE) for model in route[:2]], axis=1)
    pair = probabilities(route[2], context, SIZE**2).reshape(-1, SIZE, SIZE)
    base = revise(persistent_programs(context, examples, parser, policy), presence, thresholds)
    last = None
    for row, (e, (d, t, anchor, _, _)) in enumerate(zip(examples, base, strict=True)):
        available = tuple(h for group in t.log_keys for h in group)
        if not t.taxi_seen or len(available) < 2:
            continue
        if d.key != last:
            priors = {h: prior(f, vocabulary[h[0]], .9) for h, f in d.public.items()}
            # Proposal enumeration can use the most plausible values while acquisition still
            # evaluates the full fixed corruption alphabet for each query.
            short = {}
            for h, (values, p) in priors.items():
                keep = np.argsort(-p, kind='stable')[:3]
                short[h] = tuple(values[i] for i in keep), p[keep]
            last = d.key
        options = venue_options(e, venues, presence[row])
        options.extend(endpoint_options(e, priors, anchor, local[row, j], presence[row, j+3], j) for j in range(2))
        scenarios = proposal_plans(options, pair[row], local[row], anchor)
        activity, source = presence[row], local[row]
        if overlay is not None:
            scenarios, activity, source = overlay.augment(e, scenarios, available, priors, activity, source)
        worlds = tuple(w for plan, strength in scenarios.items()
                       for w in completions(plan, short, strength, 5 if plan == anchor else 3))
        metadata = np.asarray([plan_features(w, e, priors, anchor, activity, source) for w in worlds])
        sources = tuple(SLOTS.index(v) if v in SLOTS[:len(VENUES)] else -1 for v in t.explicit[3:])
        yield ReplanCase(d.key, t.timestamp, {h: priors[h] for h in available}, available, worlds,
                         metadata, t.reference, {h: d.hidden[h] for h in available}, sources)


@dataclass(frozen=True)
class ReadChoices:
    scores: tuple
    joint: np.ndarray
    independent: np.ndarray
    fixed: np.ndarray


def resolve(plan, assignments):
    return tuple(assignments[k] if isinstance(k, tuple) else (k or '') for k in plan)


def plans_by_answer(case, probability):
    grouped = defaultdict(list)
    for i, w in enumerate(case.worlds):
        grouped[w.answer].append(i)
    answers = tuple(grouped)
    classes = np.empty(len(probability), dtype=int)
    for i, indices in enumerate(grouped.values()):
        classes[indices] = i
    mass = np.bincount(classes, weights=probability, minlength=len(answers))
    return answers, classes, mass


def best_world(columns, per_world, classes):
    return np.where(classes[None, :] == columns[:, None], per_world, -1.).argmax(axis=1)


def replan(case, model, rate, trust):
    p = model.world_probabilities(case)
    answers, classes, mass = plans_by_answer(case, p)
    best = int(mass.argmax())
    start_idx = int(np.where(classes == best, p, -1.).argmax())
    reference = case.worlds[start_idx]
    local = [sum(x != y for x, y in zip(v, reference.answer, strict=True)) <= 1 for v in answers]
    fixed = np.asarray([w.plan == reference.plan for w in case.worlds])
    output = {}
    for q in case.fields:
        names, emission = case.priors[q]
        if q[1] >= case.turn:
            raise ValueError('A purchased field must predate the scored prefix')
        vocab = {name: i for i, name in enumerate(names)}
        tagged = np.asarray([vocab.get(dict(w.assignment).get(q), -1) for w in case.worlds])
        bound = tagged >= 0
        transfer = (1.-rate)*trust
        table = p[None, :]*((1.-rate)*emission[:, None]*(1.-trust*bound[None, :])+rate/len(names))
        table[tagged[bound], np.flatnonzero(bound)] += transfer*p[bound]
        joint = np.zeros((len(names), len(answers)))
        for i, label in enumerate(classes):
            joint[:, label] += table[:, i]
        best_answer = joint.argmax(axis=1)
        selected = best_world(best_answer, table, classes)
        projected = np.where(np.asarray(local)[None], joint, -1.)
        projected_best = projected.argmax(axis=1)
        independent = best_world(projected_best, table, classes)
        within = np.zeros_like(joint)
        for i in np.flatnonzero(fixed):
            within[:, classes[i]] += table[:, i]
        frozen = best_world(within.argmax(axis=1), np.where(fixed[None, :], table, -1.), classes)
        observation_mass = joint.sum(axis=1)
        selected[observation_mass == 0.] = start_idx
        independent[observation_mass == 0.] = start_idx
        frozen[within.sum(axis=1) == 0.] = start_idx
        edge = -.5*float(observation_mass@(observation_mass**2-(joint**2).sum(axis=1)))
        info = float(xlogy(joint, joint).sum()-xlogy(observation_mass, observation_mass).sum()-xlogy(mass, mass).sum())
        scores = (float(joint.max(axis=1).sum()), edge, float(projected.max(axis=1).sum()), info)
        output[q] = ReadChoices(scores, selected, independent, frozen)
    return start_idx, output
