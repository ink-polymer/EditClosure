"""Protect clean decoded states across two legal one-read addresses."""

import numpy as np


POLICIES = ('clean_agreement', 'clean_agreement_prior', 'bound_state_dominance')


def common_clean_state(decoded, support):
    """Return a constant on public clean support, treating unobserved support as full."""
    if not len(decoded) or len(decoded) != len(support):
        raise ValueError('Clean support and decode table must use the same nonempty alphabet')
    scope = decoded[support] if np.any(support) else decoded
    return int(scope[0]) if np.all(scope == scope[0]) else None


def choose(picks, supports, prior, credible, baseline, rate, margin):
    if len(picks) != len(supports) or not 0 <= baseline < len(picks) or len(prior) != len(credible):
        raise ValueError('Inconsistent physical read or state support')
    constants = [common_clean_state(answer, mask) for answer, mask in zip(picks, supports, strict=True)]
    state = constants[baseline]
    counts = np.stack([np.bincount(row, minlength=len(prior)) for row in picks])
    sizes = np.asarray([len(row) for row in picks])
    frequency = counts/sizes[:, None]
    delta = rate*(frequency-frequency[baseline])
    agreeing = tuple(i for i, other in enumerate(constants) if i == baseline or state is not None and other == state)
    selected = dict.fromkeys(POLICIES, baseline)
    if state is None:
        return selected, agreeing, constants, delta
    maximum = max(agreeing, key=lambda q: (delta[q, state], q == baseline, -q))
    if delta[maximum, state] > margin:
        selected['clean_agreement'] = maximum
        if state == int(prior.argmax()):
            selected['clean_agreement_prior'] = maximum
    if credible[state]:
        safe = [q for q in agreeing if np.all(counts[q, credible]*sizes[baseline] >= counts[baseline, credible]*sizes[q])]
        best = max(safe, key=lambda q: (delta[q, state], q == baseline, -q))
        if delta[best, state] > margin:
            selected['bound_state_dominance'] = best
    return selected, agreeing, constants, delta
