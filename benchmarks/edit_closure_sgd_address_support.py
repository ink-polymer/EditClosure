"""Score public single-slot repairs using agreement across simulated reads."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from . import edit_closure_sgd_conditional_joint as joint


LOCAL_WIDTH = 26
PEER_CLOSED_MEAN = LOCAL_WIDTH + 1
MODES = ('local_listwise', 'address_listwise', 'address_conditional', 'address_conditional_guarded')


def supports(addresses):
    """Attach support from public branch predictions without querying another address."""
    maps = []
    for options, prior in addresses:
        if len(options) != len(prior):
            raise ValueError('A predicted return law does not cover its legal responses')
        original, available = defaultdict(float), defaultdict(float)
        for branch, weight in zip(options, prior, strict=True):
            original[int(branch.states[0])] += weight
            for code in branch.states[:-1]:
                available[int(code)] += weight
        maps.append((original, available))
    panels = []
    for q, (options, prior) in enumerate(addresses):
        branches = []
        peers = [other for i, other in enumerate(maps) if i != q]
        for branch in options:
            extra = []
            for code in branch.states:
                probabilities = [original.get(code, 0.) for original, _ in peers]
                reachable = [available.get(code, 0.) for _, available in peers]
                local_mass = maps[q][0].get(code, 0.)
                n = max(1, len(peers))
                extra.append((local_mass, sum(probabilities)/n, max(probabilities, default=0.),
                              sum(reachable)/n, max(reachable, default=0.)))
            if branch.features.shape[1] != LOCAL_WIDTH:
                raise ValueError('The original single-slot feature schema changed')
            branches.append(joint.Options(branch.states, np.column_stack((
                branch.features, np.asarray(extra, dtype=np.float32)))))
        panels.append((branches, prior))
    return panels


@dataclass(frozen=True)
class Conditional:
    scale: np.ndarray
    incumbent: np.ndarray
    bias: float
    alternatives: np.ndarray


def fit_conditional(features, lengths, truth, weights):
    """Fit incumbent correctness and alternatives given that the incumbent is wrong."""
    offsets = np.r_[0, np.cumsum(lengths[:-1])]
    first = features[offsets]
    scale = first.std(axis=0, dtype=np.float64)
    scale[scale < 1e-6] = 1.
    score = LogisticRegression(C=1., max_iter=1000).fit(
        first/scale, truth == 0, sample_weight=weights*(len(weights)/weights.sum()))
    if not np.array_equal(score.classes_, (False, True)):
        raise ValueError('The original split omitted an incumbent outcome')
    wrong = truth != 0
    use = np.repeat(wrong, lengths)
    use[offsets] = False
    theta = joint.fit(features[use], lengths[wrong]-1, truth[wrong]-1, weights[wrong].copy())
    return Conditional(scale, score.coef_[0], float(score.intercept_[0]), theta)


def probabilities(features, lengths, model):
    offsets = np.r_[0, np.cumsum(lengths[:-1])]
    first = expit((features[offsets]/model.scale) @ model.incumbent + model.bias)
    rest = np.ones(len(features), dtype=bool)
    rest[offsets] = False
    alternatives, group, _ = joint.distribution(features[rest], np.r_[0, np.cumsum((lengths-1)[:-1])],
                                                 model.alternatives)
    result = np.empty(len(features), dtype=float)
    result[offsets] = first
    result[rest] = (1.-first[group])*alternatives
    if not np.allclose(np.add.reduceat(result, offsets), 1., atol=1e-12, rtol=0.):
        raise ValueError('The factorized probabilities do not sum to one')
    return result


def decision(features, states, probabilities, *, guarded=False):
    """Retain the previous conservative probability floor and switching margin."""
    chosen = joint.decoded(probabilities, states, conservative=True)
    if guarded and features[chosen, PEER_CLOSED_MEAN] <= features[0, PEER_CLOSED_MEAN]:
        return 0
    return chosen
