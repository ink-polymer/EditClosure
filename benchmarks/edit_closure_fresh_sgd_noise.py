"""Export the original SGD noise controls and independently score response traces."""

from pathlib import Path

import numpy as np

from . import edit_closure_fresh_dialogue_scores as scoring
from . import edit_closure_noisy_dialogue as original
from .edit_closure_holdout_intake import read


REFERENCE = Path(__file__).resolve().parent/'results/edit_closure_noisy_20261124/final.json'
MATCHED = tuple(m for m in original.METHODS if m != 'none')
FIXED_MATCHED = ('matched_ec2', 'matched_independent', 'matched_mi', 'witness_then_calibrated')
SCENARIOS = {label: (rate, kind) for label, rate, kind in original.SCENARIOS}


def original_fits(data):
    """Reconstruct fitting from the archived train and dev releases before replay."""
    receipt = read(REFERENCE)
    train, _, train_manifest = original.read_split(data/'train')
    dev, _, dev_manifest = original.read_split(data/'dev')
    if (train_manifest != receipt['datasets']['train_single'] or dev_manifest != receipt['datasets']['fit_dev_single']
            or (data/'REVISION').read_text().strip() != receipt['dataset_revision']):
        raise ValueError('Original SGD noise training or calibration data changed')
    hasher, reader, training = original.fit_reader(train)
    if training != receipt['training']:
        raise ValueError('Original SGD noise text reader failed the fitting check')
    fit = original.collect(dev, hasher, reader)
    floor, details = original.fit_floor(fit)
    if details != receipt['prior_floor']:
        raise ValueError('Original SGD noise prior floor failed the fitting check')
    fit = [original.condition(p, floor) for p in fit]
    return hasher, reader, floor, {r: original.fit(fit, r)[:2] for r in sorted({r for r, _ in SCENARIOS.values()})}


def original_arms(prefix, rate, fits):
    """Export response-indexed states without inspecting labels or observed readings."""
    scores, clean, ranks, decoders = original.design(prefix, rate)
    if not ranks:
        raise ValueError('Expected an eligible SGD multiple-field prefix')
    policy, control = fits[rate]
    options = range(len(ranks))
    estimates = np.clip(policy.predict(scores), -1., 1.)
    selected = {
        'random': original.hash_rng('rank-random', prefix.cluster, prefix.service, prefix.turn).randrange(len(ranks)),
        'recent': max(options, key=lambda i: ranks[i][0:2]),
        'entropy': max(options, key=lambda i: ranks[i][1]),
        'ec2': max(options, key=lambda i: ranks[i][2]),
        'analytic': max(options, key=lambda i: ranks[i][3]),
        'calibrated': int(estimates.argmax()),
        'learned_control': int(np.clip(control.predict([original.control_inputs(x) for x in scores]), -1., 1.).argmax()),
        'frozen_clean': int(np.clip(fits[0.][0].predict(clean), -1., 1.).argmax()),
        'blind_decoder': int(estimates.argmax()),
    }
    prediction = [int(p.argmax()) for p in prefix.posterior]
    arms = {'none': {'reads': [], 'state': prediction}}
    for method, idx in selected.items():
        slot, (time, *_) = prefix.anchors[idx]
        values = decoders[idx][method == 'blind_decoder']
        by_state = {}
        for observed, value in enumerate(values[2:], 2):
            terminal = (*prediction[:slot], int(value), *prediction[slot + 1:])
            by_state.setdefault(terminal, []).append(observed)
        arms[method] = {'reads': [[slot, time]], 'branches': [{'responses': y, 'state': x} for x, y in by_state.items()]}
    return arms


def original_controls(args, frozen, cohorts):
    hasher, reader, floor, fits = original_fits(args.sgd)
    specs = read(args.input)
    output = {}
    for group in cohorts:
        path = args.input.parent/specs[group]['input']
        roster = frozen['intake']['groups'][group]['roster']
        selected = {(r['native_id'], f['service'], f['turn']) for r in roster for f in r['frames']}
        trajectories = {k[:2] for k in selected}
        dialogues = [d for d in original.read_split(path, multi=True)[0] if (d.cluster, d.service) in trajectories]
        visible = {}
        for prefix in original.collect(dialogues, hasher, reader):
            key = prefix.cluster, prefix.service, prefix.turn
            if key in selected:
                visible[key] = original.condition(prefix, floor)
        if visible.keys() != selected:
            raise ValueError(f'Original SGD controls did not cover the locked roster in {group}')
        output[group] = {rate: {k: original_arms(prefix, rate, fits) for k, prefix in visible.items()}
                         for rate in fits}
    return output


def sampled_response(address, key, clean, count, rate, kind, seed):
    slot, stamp = address
    dialogue, service, _ = key
    per_field = original.hash_rng('noise', seed, dialogue, service, slot, stamp)
    event = original.hash_rng('burst', seed, dialogue) if kind == 'burst' else per_field
    if not rate or event.random() >= rate:
        return clean
    if kind == 'shift':
        return 2+(clean-2+1) % (count-2)
    return per_field.randrange(2, count)


def arm_score(frame, key, arm, method, rate, kind):
    reads = arm['reads']
    if method == 'none':
        if reads or 'branches' in arm:
            raise ValueError('The no-read reference cannot consume a response')
        (hit,) = scoring.terminal_score(frame, arm)
        return {'expected': float(hit), 'seeds': [hit]*len(original.SEEDS), 'changed': [0]*len(original.SEEDS)}
    if (len(reads) != 1 or not isinstance(reads[0], list) or len(reads[0]) != 2
            or any(type(i) is not int for i in reads[0]) or tuple(reads[0]) not in frame.fields):
        raise ValueError('Expected exactly one eligible SGD historical field')
    address = tuple(reads[0])
    outcomes, clean = scoring.sgd_outcomes(frame, address, arm['branches'])
    samples = [sampled_response(address, key, clean, len(outcomes), rate, kind, seed) for seed in original.SEEDS]
    return {'expected': original.actual_expected(np.asarray(outcomes), clean, rate, kind),
            'seeds': [outcomes[y] for y in samples], 'changed': [int(y != clean) for y in samples]}
