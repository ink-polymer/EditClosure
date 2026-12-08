"""Use one SGD reading to infer terminal state and the applicable closed calibration."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_slot_calibration as previous
from .edit_closure_dialogue import fit_reader, plans, read_split


noisy = previous.noisy
MODES = ('calibration', 'calibration_history')
POLICIES = ('fixed', 'terminal', 'ec2', 'mi', 'maximin_gain')
DECODERS = ('joint', 'marginal', 'frozen_weights')


def joint_read(prefix, q, rate):
    """Return the full-state conditional tensor and read probabilities for one component."""
    slot, (_, prior, keep, writes) = prefix.anchors[q]
    values, mass, _, _ = noisy.joint_readout(prior, keep, writes, rate)
    # When a modeled clean read has zero mass, use the old exact-read contingency.
    conditional = np.tile(writes, (len(prior), 1))
    conditional.flat[::len(prior)+1] += keep
    conditional = np.divide(values, mass[:, None], out=conditional, where=mass[:, None] > 0.)
    block = conditional[2:, :].reshape((-1,) + (1,) * slot + (len(prior),)
                                       + (1,) * (len(prefix.posterior) - slot - 1))
    for j, belief in enumerate(prefix.posterior):
        if j != slot:
            shape = (1,) * (1 + j) + (len(belief),) + (1,) * (len(prefix.posterior) - j - 1)
            block = block * belief.reshape(shape)
    return block, mass[2:]


def decisions(components, q, rate):
    entries = [joint_read(p, q, rate) for p in components]
    conditional, responses = (np.stack(items) for items in zip(*entries, strict=True))
    width = conditional.shape[2:]
    per_component = conditional.reshape(len(components), responses.shape[1], -1)
    likelihood = per_component * responses[:, :, None]
    joint = likelihood.mean(axis=0)
    read_mass = responses.mean(axis=0)
    frozen = per_component.mean(axis=0)
    exact = np.where(read_mass[:, None] > 0., joint, frozen)
    direct = exact.argmax(axis=1)
    tensor = exact.reshape((-1, *width))
    marginal = [tensor.sum(axis=tuple(i + 1 for i in range(len(width)) if i != j)).argmax(axis=1)
                for j in range(len(width))]
    read_index = np.arange(len(direct))
    frozen_index = frozen.argmax(axis=1)
    metrics = (float(joint[read_index, direct].sum()),
               -noisy.ec2_remaining(joint, read_mass, 1.), previous.information(joint, read_mass))
    mapping = [np.column_stack(np.unravel_index(indices, width)) for indices in (direct, frozen_index)]
    answers = dict(zip(DECODERS, (mapping[0], np.column_stack(marginal), mapping[1]), strict=True))
    return answers, metrics, likelihood[:, read_index, direct].sum(axis=1)


def plan(components, rate, anchor):
    profiles = [decisions(components, q, rate) for q in range(len(components[0].anchors))]
    answers, values, component_scores = zip(*profiles, strict=True)
    # Score every legal address before accessing the chosen read. Components share one response.
    gains = (np.asarray(component_scores) - component_scores[anchor]).min(axis=1)
    target = int(np.argmax(gains))
    scores = np.round(np.asarray(values), decimals=14)
    policies = {'fixed': anchor, **dict(zip(POLICIES[1:4], scores.argmax(axis=0).tolist(), strict=True)),
                'maximin_gain': target if gains[target] > 1e-12 else anchor}
    return answers, policies


def evaluate_response(answers, reference, field, rate):
    hits = (answers == reference).all(axis=1)
    return float((1. - rate) * hits[field - 2] + rate * hits.mean())


def evaluate(dialogue, edits, source, floor, common, types, slots):
    params = (({}, {}), (types, {}), (types, slots))
    programs = [previous.calibrated_edits(dialogue, edits, common, t, s) for t, s in params]
    snapshots = [previous.snapshots(dialogue, programs[k % 3], floor, history=k >= 3) for k in range(6)]
    for components in zip(*snapshots, strict=True):
        p = components[0]
        key = (p.cluster, p.service, p.turn)
        old = source.pop(key)
        history = [(i, a[0]) for i, a in p.anchors]
        if old['history'] != list(map(list, history)) or any(c.turn != p.turn or
                [(i, a[0]) for i, a in c.anchors] != history for c in components):
            raise ValueError('Calibration components disagree about the public history')
        fixed = old['fixed']['pair_hurdle']
        planned = {str(rate): {m: plan(cs, rate, fixed) for m, cs in
                              zip(MODES, (components[:3], components), strict=True)} for rate in previous.terminal.NOISE}
        # References and historical values are accessed only to score frozen plans.
        reference = np.asarray(dialogue.turns[p.turn].reference)
        fields = [dialogue.domains[i].index(dialogue.turns[t].earlier_call[dialogue.slots[i]]) for i, t in history]
        if min(fields) < 2:
            raise ValueError('Logged value is outside the observation alphabet')
        scored = {}
        for rate_string, rows in planned.items():
            rate = float(rate_string)
            out = {}
            for mode, (responses, choices) in rows.items():
                scores = {name: [evaluate_response(a[name], reference, f, rate) for a, f in
                                 zip(responses, fields, strict=True)] for name in DECODERS}
                j = history[fixed][0]
                joint = responses[fixed]['joint'][fields[fixed]-2]
                unchanged = responses[fixed]['frozen_weights'][fields[fixed]-2]
                partners = np.arange(len(reference)) != j
                out[mode] = {'choices': choices, 'scores': scores,
                             'changed_partners': int(np.count_nonzero((joint != unchanged) & partners)),
                             'repaired_partners': int(np.count_nonzero((joint == reference) & (unchanged != reference) & partners)),
                             'harmed_partners': int(np.count_nonzero((joint != reference) & (unchanged == reference) & partners))}
            for i, model in enumerate(components):
                _, local = previous.predict(model, rate)
                labeled = replace(model, reference=tuple(reference), fields=tuple(fields))
                outcomes = previous.score(labeled, rate, local)
                np.testing.assert_array_equal(outcomes, old['modes'][previous.MODES[i]][rate_string]['values'])
            scored[rate_string] = out
        yield {'key': key, 'history': history, 'fixed': old['fixed'], 'modes': scored}


def run(args):
    archive, data, decoder = (json.loads(p.read_bytes()) for p in (args.archive, args.prior, args.calibrated))
    if (archive['implementation'] != sha(previous.__file__) or decoder['source'] != sha(previous.terminal.__file__)
            or any(archive['sources'][k] != sha(getattr(args, k)) for k in ('prior', 'calibrated'))):
        raise ValueError('The archived component calibration differs from its source')
    train, dev = [read_split(args.data / split) for split in ('train', 'dev')]
    if [train[2], dev[2]] != data['datasets'][:2] or {noisy.fingerprint(d) for d in train[0]} & {noisy.fingerprint(d) for d in dev[0]}:
        raise ValueError('Use the same disjoint training and development snapshots')
    hasher, reader, receipt = fit_reader(train[0])
    if receipt != decoder['training']['reader']:
        raise ValueError('The fixed text reader differs from its archived fit')
    parameters = archive['calibration']
    types = {k: d['parameters'] for k, d in parameters['type'].items() if 'parameters' in d}
    slots = {tuple(k.split('/')): d['parameters'] for k, d in parameters['slot'].items() if 'parameters' in d}
    previous_rows = {tuple(r['key']): r for r in archive['records']}
    records = [r for d, edits in plans(dev[0], hasher, reader) for r in
               evaluate(d, edits, previous_rows, archive['floor'], archive['global'], types, slots)]
    if previous_rows or len(records) != len(archive['records']):
        raise ValueError('Mixture and frozen components disagree about the development roster')
    print('Replayed six closed components on', len(records), 'development frames', flush=True)
    atomic_json(args.output, {'archive': sha(args.archive), 'source': sha(__file__), 'records': records})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'archive', 'prior', 'calibrated', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output location')
    run(args)
