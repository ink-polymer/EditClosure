"""Calibrate the factual report law and preserve the writer channel's association odds."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import benchmark_frames_snapshot_origin as run


def report_design(pub, local, option, assets, ledger):
    owner, slot = option['q']
    tests = option['tests']
    if tests:
        field = next(iter(tests.values()))['c']
    else:
        fold = run.prev.base.run.partition(pub.key[0])
        field = run.prev.identity.field_values(pub, (owner, slot), local, assets[4][fold][0],
                                               assets[5].get(slot, {()}))
    witness = ledger.at(owner, slot, pub.key[1]-1)
    log_prior = np.log(np.maximum(field.background, 1e-15))
    rows = []
    for j, value in enumerate(field.values):
        named = bool(value)
        witness_matches = bool(named and witness and witness.value == value)
        rows.append([log_prior[j], value is None, value == (), j == field.guess,
                     named and value == pub.bank[owner].get(slot),
                     witness_matches, witness_matches and witness.writer != owner,
                     witness_matches / (1 + pub.key[1] - witness.turn) if witness else 0.,
                     named and value == pub.current.get(slot), named and value == pub.recent.get(slot),
                     named and value == pub.mentions.get(slot),
                     sum(v.get(slot) == value for v in pub.bank.values()) / max(1, len(pub.bank))])
    return field, np.array(rows, dtype=float), log_prior


def fit_marginal(samples):
    features, offsets, outcomes = zip(*samples, strict=True)
    widths = np.array([len(s) for s in offsets])
    starts = np.r_[0, np.cumsum(widths)[:-1]]
    group = np.repeat(np.arange(len(samples)), widths)
    x = np.vstack(features)
    offset = np.concatenate(offsets)
    truth = starts + np.array(outcomes)

    def loss(w):
        logits = offset + x @ w
        peaks = np.maximum.reduceat(logits, starts)
        exps = np.exp(logits - peaks[group])
        sums = np.add.reduceat(exps, starts)
        errors = exps / sums[group]
        errors[truth] -= 1.
        return (float(np.sum(peaks + np.log(sums) - logits[truth]) + 2*w@w),
                x.T @ errors + 4*w)

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'ftol': 1e-13, 'maxiter': 500})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def project(clean, prior, marginal):
    """Find the clean joint with the given margins and original positive odds ratios."""
    prior = np.asarray(prior)
    marginal = np.asarray(marginal)
    active = prior > 0
    columns = marginal > 0
    kernel = clean[np.ix_(active, columns)]
    if not np.all(kernel > 0):
        raise ValueError('Writer kernel must support all active report classes.')
    rows, cols = prior[active], marginal[columns]
    joint = kernel * rows[:, None]
    for _ in range(2000):
        joint *= cols / joint.sum(axis=0)
        joint *= (rows / joint.sum(axis=1))[:, None]
        if np.max(np.abs(joint.sum(axis=0)-cols)) < 1e-12:
            full = np.zeros_like(clean)
            full[np.ix_(active, columns)] = joint
            return full
    raise ArithmeticError('Clean report margins did not converge.')


def propose(option, source_head, design, marginal_head, mode):
    field, x, offset = design
    calibrated = softmax(offset + x @ marginal_head)
    probes, laws = {}, {}
    forecast = dict(slot=option['q'][1], links=len(option['tests']), peak=0.,
                    clean_gain=0., noise_gain=0., clean_licenses=0., noise_licenses=0.)
    for i,t in option['tests'].items():
        p = t['p']
        clean = run.route.donor.channel.predict(t['x'],t['h'],source_head)
        if mode == 'calibrated':
            joint = project(clean, p, calibrated)
        elif mode == 'imputer':
            joint = project(clean, p, softmax(offset))
        elif mode == 'writer':
            joint = clean * p[:, None]
        else:
            raise ValueError(mode)
        clean_mass = joint.sum(axis=0)
        laws[i] = clean_mass
        noisy_joint = .75 * joint + .25 * p[:,None] * field.noise
        mass = noisy_joint.sum(axis=0)
        post = np.divide(noisy_joint.T, mass[:,None], out=np.tile(p,(len(mass),1)), where=mass[:,None]>0)
        winner = post.argmax(axis=1)
        y = np.arange(len(winner))
        inc = t['start']
        gap = post[y,winner] - post[:,inc]
        admit = (gap>.25) & (p[winner]-p[inc]<=.25) & t['allowed'][winner,y]
        delta = np.where(admit, gap, 0.)
        ids = np.asarray(t['ids'])
        probes[i] = run.prev.identity.binary.Probe(field,t['ids'],post,np.where(admit,ids[winner],ids[inc]),delta)
        forecast['peak'] = max(forecast['peak'],float(delta.max()))
        forecast['clean_gain'] += float((joint[winner,y]-joint[inc])[admit].sum())
        forecast['noise_gain'] += float((field.noise*(p[winner]-p[inc]))[admit].sum())
        forecast['clean_licenses'] += float(clean_mass[admit].sum())
        forecast['noise_licenses'] += float(field.noise[admit].sum())
        np.testing.assert_allclose(mass @ delta, .75*(joint[winner,y]-joint[inc])[admit].sum()
                                   + .25*(field.noise*(p[winner]-p[inc]))[admit].sum(),atol=3e-12)
    return probes, forecast, laws
