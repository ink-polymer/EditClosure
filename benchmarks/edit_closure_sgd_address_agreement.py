"""Score one-read closed plans under competing public state and channel estimates."""

import numpy as np


TOL = 1e-12
MARGIN = .015
ESTIMATES = ('joint', 'product', 'joint_persistent', 'product_persistent', 'joint_witness', 'product_witness')
METHODS = ('joint_expected', 'prior_agreement', 'channel_agreement', 'independent_address', 'independent_agreement')


def forecasts(menu, picks, independent, paid, rate):
    """Re-evaluate a fixed map from responses to terminal states without seeing a read."""
    size = len(picks)
    response = np.arange(size)
    law = menu.noisy_joint / menu.prior
    clean = np.maximum((law-rate/size)/(1.-rate), 0.)
    np.testing.assert_allclose(clean.sum(axis=0), 1., atol=2e-12, rtol=0.)
    slot_values = menu.states[:, paid]-2
    legal = (slot_values >= 0) & (slot_values < size)
    persistent = np.where(legal[None, :], response[:, None] == slot_values, clean)
    witnessed = clean*menu.witnessed[:, None]
    totals = witnessed.sum(axis=0)
    np.divide(witnessed, totals[None, :], out=witnessed, where=totals[None, :] > 0.)
    witnessed[:, totals == 0.] = clean[:, totals == 0.]
    scores = []
    for kernel in (law, (1.-rate)*persistent+rate/size, (1.-rate)*witnessed+rate/size):
        selected = kernel[response, picks]
        scores.extend((selected @ menu.prior[picks], selected @ independent[picks]))
    return np.asarray(scores)


def select(estimates, ec2, independent):
    """Apply the existing predicted-gain margin to each predeclared policy."""
    difference = estimates-estimates[ec2]

    def choose(gain):
        target = int(gain.argmax())
        return target if gain[target] > MARGIN else ec2

    joint = choose(difference[:, 0])
    priors = choose(difference[:, :2].min(axis=1))
    robust = difference.min(axis=1)
    agree = choose(robust)
    restricted = independent if robust[independent] > MARGIN else ec2
    return dict(zip(METHODS, (joint, priors, agree, independent, restricted), strict=True))
