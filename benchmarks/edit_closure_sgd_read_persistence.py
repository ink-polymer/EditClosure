"""Calibrate the equality of a historical reading and its terminal slot."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


EPSILON = 1e-6
RIDGE = .01
FEATURES = ('constant', 'relative_age', 'retention', 'numeric', 'boolean', 'colliding_account_roles',
            'terminal_direct_match', 'terminal_direct_conflict', 'historical_support_match',
            'historical_support_conflict', 'solo_historical_support')
MODES = ('identity_forecast', 'persistence_forecast', 'persistence_guard', 'persistence_agreement_guard')


def design(arity, age, keep, kind, account_pair, binding, support):
    if arity < 1 or support.shape != (arity,) or age < 0:
        raise ValueError('Expected the causal categorical response alphabet')
    terminal = np.arange(2, arity+2)
    return np.column_stack((np.broadcast_to([1., age/(1.+age), keep, kind == 'numeric', kind == 'boolean',
                                              account_pair], (arity, 6)),
                            terminal == binding, (binding is not None) & (terminal != binding), support,
                            support.any() & ~support, support & (support.sum() == 1)))


def fit(probability, features, target, weight):
    offset = logit(np.clip(probability, EPSILON, 1.-EPSILON))
    weight = weight / weight.sum()

    def objective(beta):
        prediction = offset + features @ beta
        error = expit(prediction) - target
        value = weight @ (np.logaddexp(0., prediction) - target*prediction)
        return float(value + .5*RIDGE*(beta @ beta)), features.T @ (weight*error) + RIDGE*beta

    result = minimize(objective, np.zeros(features.shape[1]), jac=True, method='L-BFGS-B',
                      options={'gtol': 1e-10, 'ftol': 1e-13})
    if not result.success:
        raise ValueError(f'Historical reading calibration failed: {result.message}')
    return result.x


def diagonal(clean):
    return clean[np.arange(len(clean)), np.arange(2, len(clean)+2)]


def predicted(probability, features, beta):
    return expit(logit(np.clip(probability, EPSILON, 1.-EPSILON)) + features @ beta)


def response(clean, agree):
    """Preserve the relative probabilities of wrong values and never rewrite a special terminal symbol."""
    n, k = clean.shape
    if n < 1 or k != n+2 or agree.shape != (n,) or (agree < 0.).any() or (agree > 1.).any():
        raise ValueError('The persistence probabilities must match the legal read values')
    if n == 1:
        return clean.copy()
    values = np.arange(n)
    remainder = clean[:, 2:].copy()
    remainder[values, values] = 0.
    mass = remainder.sum(axis=0)
    empty = mass <= 0.
    remainder[:, empty] = (1.-np.eye(n)[:, empty])/(n-1)
    remainder[:, ~empty] /= mass[~empty]
    remainder *= 1.-agree
    remainder[values, values] = agree
    return np.column_stack((clean[:, :2], remainder))


def panel(clean, decoded, states, paid, joint, product, scope, rate):
    """Value the original closed decoder under the new clean law and physical noise."""
    conditional = (1.-rate)*clean + rate/len(clean)
    per_state = np.bincount(decoded, weights=conditional[np.arange(len(decoded)), states[decoded, paid]],
                            minlength=len(states))
    priors = np.column_stack((joint, product))*scope[:, None]
    return per_state @ (priors / priors.sum(axis=0))


def select(identity, fitted, allowed, baseline, margin):
    identity_gain = (identity-identity[baseline]).min(axis=1)
    fitted_gain = (fitted-fitted[baseline]).min(axis=1)
    permitted = np.asarray(allowed, dtype=bool)
    guarded = np.where(permitted, fitted_gain, -np.inf)
    gains = (identity_gain, fitted_gain, guarded, np.minimum(guarded, identity_gain))
    indices = [int(row.argmax()) for row in gains]
    return {m: idx if gain[idx] > margin else baseline for m, gain, idx in zip(MODES, gains, indices, strict=True)}
