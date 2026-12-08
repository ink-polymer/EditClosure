"""Keep one unresolved historical name in a closed plan until its field is read."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import xlogy

from .edit_closure_entity_belief import World
from .edit_closure_replan import ReadChoices, best_world, plans_by_answer, resolve, slot_source


OPEN = 'paid-name'


def opening(world):
    return next((value[1] for _, value in world.assignment if isinstance(value, tuple)), None)


def read_heads(case):
    used = {q: set() for q in case.fields}
    for world in case.worlds:
        for field, value in world.assignment:
            if field in used and isinstance(value, str):
                used[field].add(value)
    return used


def with_open_fields(case, strength):
    features = [np.append(f, np.zeros(6)) for f in case.features]
    worlds = list(case.worlds)
    best = {}
    for i, world in enumerate(worlds):
        if world.plan not in best or world.proposal_mass > worlds[best[world.plan]].proposal_mass:
            best[world.plan] = i
    for i in best.values():
        world = worlds[i]
        available = tuple(q for q, _ in world.assignment if q in case.priors)
        for q in available:
            values = dict(world.assignment)
            values[q] = (OPEN, q)
            contents = resolve(world.plan, values)
            _, p = case.priors[q]
            share = strength*world.proposal_mass/len(available)
            worlds.append(World(contents, tuple(sorted(values.items())), world.plan, share))
            features.append(np.append(case.features[i], [1., sum(h == q for h in world.plan), q[0],
                                                          sum(h == q for h in world.plan[3:]),
                                                          1./(1.+case.turn-q[1]), float(p.max())]))
    return replace(case, worlds=tuple(worlds), features=np.asarray(features))


def materialize(world, read_field=None, value=None):
    pending = opening(world)
    if pending is None:
        return resolve(world.plan, dict(world.assignment))
    if pending != read_field or value is None:
        raise ValueError('An open name requires a response from its own immutable field')
    values = dict(world.assignment)
    values[pending] = value
    return resolve(world.plan, values)


def supervise_open(case):
    """Use the observed training log only to define supervision for open-plan outcomes."""
    known = read_heads(case)
    worlds = []
    for world in case.worlds:
        pending = opening(world)
        if pending is not None and case.hidden[pending] not in known[pending]:
            world = replace(world, answer=materialize(world, pending, case.hidden[pending]))
        worlds.append(world)
    return replace(case, worlds=tuple(worlds))


@dataclass(frozen=True)
class OpenReadChoices(ReadChoices):
    response_ids: np.ndarray


def response_channel(names, text_prior, head, tagged, rate, trust):
    """A stochastic kernel with explicit names, a known tail and an unseen-name bucket."""
    selected = {name: i for i, name in enumerate(name for name in names if name in head)}
    tail = len(selected)
    raw_to_bucket = np.array([selected.get(name, tail) for name in names], dtype=int)
    uniform = np.bincount(raw_to_bucket, minlength=tail+2)/len(names)
    base = .82*np.bincount(raw_to_bucket, weights=text_prior, minlength=tail+2)
    base[-1] = .18
    conditional = np.broadcast_to(base[:, None], (tail+2, len(tagged))).copy()
    for i, value in enumerate(tagged):
        if value is None:
            continue
        conditional[:, i] *= 1.-trust
        if isinstance(value, tuple):
            remainder = base[-2:]/base[-2:].sum()
            conditional[-2:, i] += trust*remainder
        else:
            conditional[selected[value], i] += trust
    return (1.-rate)*conditional+rate*uniform[:, None], np.append(raw_to_bucket, tail+1)


def permitted_change(original, revised, field, mode):
    if mode == 'any':
        return True
    for i, (before, after) in enumerate(zip(original, revised, strict=True)):
        if before == after:
            continue
        if mode == 'new_source' and i >= 3 and slot_source(before) != slot_source(after):
            if after != field:
                return False
        elif field not in (before, after):
            return False
    return True


def replan_open(case, model, rate, trust, guard=('any', 0.)):
    probability = model.world_probabilities(case)
    answers, labels, mass = plans_by_answer(case, probability)
    anchors = [opening(w) for w in case.worlds]
    closed = np.asarray([h is None for h in anchors])
    closed_by_answer = np.bincount(labels[closed], weights=probability[closed], minlength=len(answers))
    best = int(closed_by_answer.argmax())
    index = int(np.where((labels == best) & closed, probability, -1.).argmax())
    before = case.worlds[index]
    fixed_plan = np.asarray([w.plan == before.plan for w in case.worlds])
    switches = np.asarray([sum(a != b for a, b in zip(w.plan, before.plan, strict=True)) for w in case.worlds])
    price = np.exp(-guard[1]*switches)
    one_slot = np.asarray([sum(x != y for x, y in zip(v, before.answer, strict=True)) <= 1 for v in answers])
    heads = read_heads(case)
    table_by_read = {}
    for field in case.fields:
        if field[1] >= case.turn:
            raise ValueError('Historical response must precede the evaluated prefix')
        names, textual = case.priors[field]
        tagged = [dict(w.assignment).get(field) for w in case.worlds]
        emission, response_ids = response_channel(names, textual, heads[field], tagged, rate, trust)
        table = emission*probability[None, :]
        symbolic = np.zeros((len(emission), len(answers)))
        for i, j in enumerate(labels):
            symbolic[:, j] += table[:, i]
        feasible = np.broadcast_to(closed, table.shape).copy()
        feasible[-2:] |= np.asarray([h == field for h in anchors])
        feasible &= np.asarray([permitted_change(before.plan, w.plan, field, guard[0]) for w in case.worlds])

        def project(allowed):
            columns = np.where(allowed, table, 0.)
            result = np.zeros_like(symbolic)
            weighted = columns*price[None, :]
            for i, j in enumerate(labels):
                result[:, j] += weighted[:, i]
            chosen = result.argmax(axis=1)
            decisions = best_world(chosen, np.where(allowed, weighted, -1.), labels)
            decisions[result.max(axis=1) == 0.] = index
            return decisions, float(np.where(labels[None, :] == labels[decisions, None], columns, 0.).sum())

        joint, success = project(feasible)
        independent, local = project(feasible & one_slot[labels][None, :])
        fixed, _ = project(feasible & fixed_plan[None, :])
        observed = symbolic.sum(axis=1)
        ec2 = -.5*float(observed@(observed**2-(symbolic**2).sum(axis=1)))
        information = float(xlogy(symbolic, symbolic).sum()-xlogy(observed, observed).sum()-xlogy(mass, mass).sum())
        table_by_read[field] = OpenReadChoices((success, ec2, local, information), joint, independent, fixed, response_ids)
    return index, table_by_read
