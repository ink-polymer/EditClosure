"""Linear finite-state closure with local overwrite and typed COPY edits."""

from dataclasses import dataclass

import numpy as np

from .edit_closure_value import advance


@dataclass(frozen=True)
class Anchor:
    coordinate: int
    turn: int
    joint: np.ndarray


def overwrite(tensor, axis, keep, writes):
    shape = [1]*tensor.ndim
    shape[axis] = len(writes)
    return advance(tensor, keep, writes.reshape(shape)*tensor.sum(axis=axis, keepdims=True))


def copy_coordinate(tensor, target, source, first_value):
    """COPY the source into the target, retaining target if the source is unavailable."""
    states = np.moveaxis(tensor, (source, target), (-2, -1))
    values = np.arange(first_value, states.shape[-2])
    copied = np.zeros_like(states)
    copied[..., :first_value, :] = states[..., :first_value, :]
    copied[..., values, values] = states[..., values, :].sum(axis=-1)
    return np.moveaxis(copied, (-2, -1), (source, target))


def update_block(tensor, actions, first_value, copy_scale=1.):
    """Compose slot kernels in schema order on a batch of joint distributions."""
    width = tensor.shape[-1]
    for target, row in enumerate(actions):
        copy = copy_scale*row[1+width:]
        regular = row[:1+width]
        normalizer = regular.sum()+copy.sum()
        if normalizer <= 0 or copy[target]:
            raise ValueError('Expected nonzero action mass and no self-copy')
        after = overwrite(tensor, 1+target, regular[0], regular[1:])
        for source, weight in enumerate(copy):
            if weight:
                after += weight*copy_coordinate(tensor, 1+target, 1+source, first_value)
        tensor = after/normalizer
    return tensor


def open_anchor(prior, coordinate, turn):
    width = prior.shape[coordinate]
    values = np.eye(width).reshape([width, *[width if i == coordinate else 1 for i in range(prior.ndim)]])
    return Anchor(coordinate, turn, prior[None]*values)


def advance_anchors(prior, anchors, actions, first_value, copy_scale):
    together = np.concatenate((prior[None], *(a.joint for a in anchors)))
    after = update_block(together, actions, first_value, copy_scale)
    updated = []
    offset = 1
    for anchor in anchors:
        count = anchor.joint.shape[0]
        updated.append(Anchor(anchor.coordinate, anchor.turn, after[offset:offset+count]))
        offset += count
    return after[0], updated


def observation_joint(anchor, channel):
    """Marginalize the previously anchored value through the observation channel."""
    return (channel.T@anchor.joint.reshape(len(channel), -1)).reshape((channel.shape[1], *anchor.joint.shape[1:]))


def condition_availability(prior, anchors, coordinate, likelihood):
    """Condition all historical rows on the same public presence event."""
    shape = [1]*prior.ndim
    shape[coordinate] = len(likelihood)
    multiplier = likelihood.reshape(shape)
    conditioned = prior*multiplier
    mass = conditioned.sum()
    if not mass:
        raise ValueError('Public availability event has zero probability')
    matched = {i: Anchor(anchor.coordinate, anchor.turn, anchor.joint*multiplier[None]/mass)
               for i, anchor in anchors.items()}
    return conditioned/mass, matched


def independent_edits(marginals, actions, first_value, copy_scale):
    """Independent-slot control with the same copy scores, using source marginals."""
    marginals = list(marginals)
    width = len(marginals[0])
    edits = []
    for target, row in enumerate(actions):
        copy = copy_scale*row[1+width:]
        regular = row[:1+width]
        keep, writes = regular[0], regular[1:].copy()
        total = regular.sum()+copy.sum()
        for source, weight in enumerate(copy):
            if weight:
                valid = marginals[source][first_value:]
                keep += weight*marginals[source][:first_value].sum()
                writes[first_value:] += weight*valid
        edits.append((keep/total, writes/total))
        marginals[target] = advance(marginals[target], *edits[-1])
    return marginals, edits
