"""Refit SGD one-read selectors on the same slot-calibrated closed decoder."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_calibration_mixture as mixture
from . import benchmark_edit_closure_sgd_clean_risk as risk
from .edit_closure_dialogue import fit_reader, plans, read_split


slot = mixture.previous
repair, temporal, pairs, reward = slot.terminal.repair, risk.temporal, risk.projection, risk.reward
RATE = slot.RATE
MODES = ('slot', 'slot_history')
THRESHOLDS = (0., .01, .03)


@dataclass(frozen=True)
class Frame:
    key: tuple
    history: tuple
    features: tuple
    returns: np.ndarray
    effect: np.ndarray
    policies: dict
    case: int
    wrong_address: int | None


def situation(modes, reference, history, active):
    """Categorize what one corrective edit could fix relative to the text-only answer."""
    wrong = np.flatnonzero(np.asarray(modes) != reference)
    if len(wrong) == 0:
        return 1, None
    if len(wrong) == 1:
        location = next((q for q, (i, _) in enumerate(history) if i == wrong[0] and active[q]), None)
        if location is not None:
            return 2, location
    return 0, None


def collect(trajectories, mode, archive):
    types = {k: v['parameters'] for k, v in archive['calibration']['type'].items() if 'parameters' in v}
    slots = {tuple(k.split('/')): v['parameters'] for k, v in archive['calibration']['slot'].items() if 'parameters' in v}
    for d, edits in trajectories:
        adjusted = slot.calibrated_edits(d, edits, archive['global'], types, slots)
        for public in slot.snapshots(d, adjusted, archive['floor'], history=mode == 'slot_history'):
            x, _, _, _, effect, policies, modes, response = repair.covariates(public)
            common = np.column_stack((x, risk.paired.response_profiles(public)))
            text = np.column_stack((common, temporal.text_witnesses(public, d)))
            history = tuple((i, a[0]) for i, a in public.anchors)
            ref = d.turns[public.turn].reference
            fields = tuple(d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in history)
            labeled = replace(public, reference=ref, fields=fields)
            values = np.asarray(slot.score(labeled, RATE, response))
            outcome, address = situation(modes, ref, history, effect)
            if ((outcome == 0 and np.any(values)) or (outcome == 1 and not np.all(values[~effect] == 1.))
                    or (outcome == 2 and np.any(np.delete(values, address)))):
                raise ValueError('Observed returns violate the single-slot correction structure')
            yield Frame((d.cluster, d.service, public.turn), history, (common, text), values, effect, policies, outcome, address)


def fit_factorized(rows):
    label = np.array([r.case for r in rows])
    if set(label) != {0, 1, 2}:
        raise ValueError('Training fold is missing a correctness pattern')
    frame = risk.classifier().fit(reward.frame_features(rows), label)
    fix = [r for r in rows if r.case == 2]
    candidates = [r.features[1][r.effect] for r in fix]
    lengths = np.asarray([len(x) for x in candidates])
    target = np.concatenate([(np.arange(len(r.effect)) == r.wrong_address)[r.effect] for r in fix])
    location = reward.fit_share(np.concatenate(candidates), target, lengths, np.ones(len(lengths)))
    amplitude = risk.paired.tree(12, 43).fit([r.features[1][r.wrong_address] for r in fix],
                                            [r.returns[r.wrong_address] for r in fix])
    intact = [r for r in rows if r.case == 1]
    hazard = risk.paired.tree(12, 43).fit(np.concatenate([r.features[1] for r in intact]),
                                         np.concatenate([1. - r.returns for r in intact]),
                                         sample_weight=np.concatenate([np.full(len(r.returns), 1. / len(r.returns))
                                                                       for r in intact]))
    return frame, location, amplitude, hazard


def factorized_forecasts(rows, model):
    frame, location, amplitude, hazard = model
    states = frame.predict_proba(reward.frame_features(rows))
    x = np.concatenate([r.features[1] for r in rows])
    boundaries = np.cumsum([len(r.history) for r in rows[:-1]])
    roles = sum(.08 * tree.predict(x) for tree in location)
    strength = np.clip(amplitude.predict(x), 0., 1.)
    loss = np.clip(hazard.predict(x), 0., 1.)
    for r, p, prediction in zip(rows, states, np.split(np.column_stack((roles, strength, loss)), boundaries), strict=True):
        rank, win, harm = prediction.T
        support = np.zeros(len(r.history))
        if np.any(r.effect):
            support[r.effect] = softmax(rank[r.effect])
        gain = p[2] * support * win
        cost = p[1] * harm * r.effect
        yield gain, cost, p


def develop(train, dev, roster, prev_scores, mode):
    if len(dev) != len(roster) or {r.key for r in dev} != roster.keys():
        raise ValueError('The sealed frame roster was changed')
    out = [None] * len(dev)
    splits = GroupKFold(n_splits=5).split(dev, groups=[r.key[0] for r in dev])
    for fold, (fit, held) in enumerate(splits, 1):
        learning = [*train, *(dev[i] for i in fit)]
        validation = [dev[i] for i in held]
        original = pairs.direction_models(validation, pairs.fit(learning))
        structured = factorized_forecasts(validation, fit_factorized(learning))
        for i, r, (directed, point), (repairs, harm, state) in zip(held, validation, original, structured, strict=True):
            old, controls = roster[r.key], prev_scores[r.key]
            if old['history'] != list(map(list, r.history)) or controls['fold'] != fold or old['fixed'] != controls['controls']:
                raise ValueError('The original group fold, addresses or controls have changed')
            np.testing.assert_array_equal(old['modes'][mode][str(RATE)]['values'], r.returns)
            np.testing.assert_equal(old['modes'][mode][str(RATE)]['choices'], r.policies)
            default = old['fixed']['pair_hurdle']
            expected = old['fixed']['expected_reward']
            pred, cost, _ = pairs.estimate(directed, r.effect, expected)
            direct = reward.choose(r, pred[0], cost[0], expected, .5, .05)
            hurdle = reward.choose(r, pred[2], cost[2], expected, .5, .05)
            matching = {**r.policies, 'frozen_pair': default, 'frozen_expected': expected,
                        'refit_direct_pair': direct, 'refit_pair_hurdle': hurdle,
                        'refit_pointwise': int(np.argmax(point)),
                        'guarded_pointwise': reward.choose(r, point / 6., np.zeros_like(point), hurdle, 0., .01)}
            total = repairs - harm
            rules = {'structured': int(total.argmax()),
                     **{f'structured_guard_{x}': reward.choose(r, total, np.zeros_like(total), hurdle, 0., x)
                        for x in THRESHOLDS}}
            out[i] = {'key': r.key, 'fold': fold, 'history': r.history, 'values': r.returns.tolist(),
                      'case': r.case, 'wrong_address': r.wrong_address, 'effect': r.effect.tolist(),
                      'controls': matching, 'choices': rules, 'repair': repairs.tolist(), 'harm': harm.tolist(),
                      'frame_probability': state.tolist()}
        print(mode, 'fold', fold, len(learning), 'fit frames and', len(validation), 'held frames', flush=True)
    return out


def run(args):
    keys = ('archive', 'prior', 'calibrated', 'selection')
    source = {k: sha(getattr(args, k)) for k in keys}
    archive, prior, decoder, controls = (json.loads(getattr(args, k).read_bytes()) for k in keys)
    if (archive['implementation'] != sha(slot.__file__) or decoder['source'] != sha(slot.terminal.__file__)
            or controls['implementation'] != sha(risk.__file__)
            or any(archive['sources'][k] != source[k] for k in keys[1:])):
        raise ValueError('Reproduce the frozen component and selection sources')
    train, dev = [read_split(args.data / s) for s in ('train', 'dev')]
    if [train[2], dev[2]] != prior['datasets'][:2] or {slot.noisy.fingerprint(x) for x in train[0]} & {slot.noisy.fingerprint(x) for x in dev[0]}:
        raise ValueError('Use original non-overlapping training and development trajectories')
    hasher, reader, receipt = fit_reader(train[0])
    if receipt != decoder['training']['reader']:
        raise ValueError('The fixed text reader did not reproduce')
    trajectories = [list(plans(d[0], hasher, reader)) for d in (train, dev)]
    planned = {tuple(r['key']): r for r in archive['records']}
    prior_rows = {tuple(r['key']): r for r in controls['records']}
    result = {}
    for mode in MODES:
        a, b = [list(collect(group, mode, archive)) for group in trajectories]
        if (len(a), len(b)) != (controls['data']['train'], controls['data']['dev']):
            raise ValueError('Training and development supervision disagree with the archive')
        result[mode] = develop(a, b, planned, prior_rows, mode)
    atomic_json(args.output, {'source': sha(__file__), 'inputs': source, 'records': result})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data', 'archive', 'prior', 'calibrated', 'selection', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output path')
    run(args)
