"""Estimate the frozen joint decoder's pre-read value under its public posterior."""

from collections import defaultdict

import numpy as np

from .edit_closure_open_replan import opening
from .edit_closure_replan import slot_source


def forecast(rank, read, lexical, predictions):
    """Group posterior mass by decoder response bucket and resolved state.

    Only the replacement alphabet enters. Within a bucket, distribute its
    public predictive mass according to lexical and uniform channel weights.
    Use the same admissible world set for the posterior and the final plan.
    """
    if predictions.keys() != set(read.names) or len(read.names) != len(lexical):
        raise ValueError('A public response table must cover the replacement alphabet exactly')
    codes = np.array([read.buckets[v] for v in read.names])
    world_prior = np.where(read.allowed, rank.prior, 0.)
    if not np.isfinite(world_prior.sum()) or not world_prior.sum() > 0.:
        raise ValueError('No admissible posterior mass for the one-read query')
    joint = read.emission * world_prior[None, :]
    response_mass = joint.sum(axis=1)
    weights = .75*np.asarray(lexical) + .25/len(lexical)
    normalizer = np.bincount(codes, weights=weights, minlength=len(response_mass))
    supported = response_mass[normalizer > 0.].sum()
    if not supported > 0.:
        raise ValueError('The replacement alphabet has no predictive mass')
    weights *= response_mass[codes] / normalizer[codes] / supported

    templates, sources = [], []
    for world in rank.case.worlds:
        pending = opening(world) == read.key
        templates.append(tuple(None if pending and atom == read.key else value
                               for atom, value in zip(world.plan, world.answer, strict=True)))
        sources.append(tuple(slot_source(atom) for atom in world.plan[3:]))
    labels = np.asarray(sources)
    bucket_tables = {}
    for bucket in set(codes):
        total = response_mass[bucket]
        closed = defaultdict(float)
        mask = set()
        for i in np.flatnonzero(joint[bucket] > 0.):
            template = templates[i]
            closed[template] += joint[bucket, i] / total
            mask.add(tuple(i for i, value in enumerate(template) if value is None))
        copy_prob = np.array([[sum(joint[bucket, labels[:, i] == g]) / total if total else 0.
                               for g in range(3)] for i in range(2)])
        bucket_tables[bucket] = closed, mask, copy_prob

    value = np.zeros(2)
    for y, bucket, weight in zip(read.names, codes, weights, strict=True):
        state, picked = predictions[y]
        closed, masks, copy_prob = bucket_tables[bucket]
        for mask in masks:
            if all(state[i] == y for i in mask):
                value[0] += weight*closed.get(tuple(None if i in mask else s for i, s in enumerate(state)), 0.)
        value[1] += weight*sum(float(copy_prob[i, g]) for i, g in enumerate(picked) if g >= 0)
    return value


def select(values, incumbent, *, protect_source):
    cost = np.asarray(values)
    use = cost[:, 1] >= cost[incumbent, 1] - 1e-12 if protect_source else np.ones(len(cost), dtype=bool)
    best = int(np.argmax(np.where(use, cost[:, 0], -np.inf)))
    return best if cost[best, 0] > cost[incumbent, 0] + 1e-12 else incumbent
