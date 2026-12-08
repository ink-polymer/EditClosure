"""Forecast the value of one legal read under public terminal and clean-value evidence."""

import numpy as np


FORECASTS = ('original_joint', 'conditioned_joint', 'conditioned_independent',
             'supported_joint', 'supported_independent', 'uniform_joint', 'uniform_independent')
MODES = ('original_forecast', 'conditioned_forecast', 'conditioned_agreement', 'supported_outcome_guard')


def state_payoffs(noisy, decoded, support, rate):
    """Score the same closed decoder with fitted, restricted and uniform clean laws."""
    count, states = noisy.shape
    if count != len(decoded) or count != len(support) or not count:
        raise ValueError('The forecast must use the complete nonempty read alphabet')
    np.testing.assert_allclose(noisy.sum(axis=0), 1., rtol=0., atol=2e-12)
    clean = (noisy-rate/count)/(1.-rate)
    if clean.min() < -2e-12:
        raise ValueError('The supplied channel lost the uniform noise component')
    clean = np.maximum(clean, 0.)
    uniform = clean
    restricted = clean
    if support.any():
        uniform = np.broadcast_to((support/support.sum())[:, None], clean.shape)
        restricted = clean*support[:, None]
        weight = restricted.sum(axis=0)
        np.divide(restricted, weight[None, :], out=restricted, where=weight[None, :] > 0.)
        # A zero-mass conditioning event leaves only the public support available.
        restricted[:, weight == 0.] = uniform[:, weight == 0.]
    response = np.arange(count)
    noise = rate*np.bincount(decoded, minlength=states)/count
    return np.stack([noise+(1.-rate)*np.bincount(decoded, weights=k[response, decoded], minlength=states)
                     for k in (clean, restricted, uniform)])


def expected(noisy, decoded, support, joint, independent, scope, rate):
    values = state_payoffs(noisy, decoded, support, rate)
    credible = np.where(scope, joint, 0.)
    product = np.where(scope, independent, 0.)
    credible /= credible.sum()
    product /= product.sum()
    pair = np.column_stack((credible, product))
    return np.r_[values[0]@joint, (values@pair).ravel()]


def supported_states(decoder, support, scope):
    outputs = decoder[support] if support.any() else decoder
    return frozenset(int(i) for i in outputs if scope[i])


def select(panel, decoded, supports, scope, incumbent, margin):
    if len(panel) != len(decoded) or len(panel) != len(supports):
        raise ValueError('Every forecast needs a legal address and a closed decoder')
    delta = panel-panel[incumbent]
    robust = delta[:, 1:].min(axis=1)
    retained = supported_states(decoded[incumbent], supports[incumbent], scope)
    allowed = [retained <= supported_states(d, s, scope) for d, s in zip(decoded, supports, strict=True)]
    advantages = (delta[:, 0], delta[:, 3], robust, np.where(allowed, robust, -np.inf))
    choices = {}
    for mode, gain in zip(MODES, advantages, strict=True):
        best = int(np.argmax(gain))
        choices[mode] = best if gain[best] > margin else incumbent
    return choices, allowed
