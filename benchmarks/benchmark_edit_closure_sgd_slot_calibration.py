"""Shrink SGD slot-dependent closed update calibration toward a shared prior."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_terminal_calibration as terminal
from .benchmark_edit_closure_sgd_information import information
from .edit_closure_dialogue import delayed_snapshots, fit_reader, plans, read_split


noisy, local = terminal.noisy, terminal.local
RATE = terminal.repair.RATE
BOUNDS = ((.15, 3.), (-4., 4.), (.15, 3.), (-4., 4.), (-4., 4.))
MODES = ('global', 'type', 'slot', 'global_history', 'type_history', 'slot_history')


def slot_type(domain):
    values = domain[2:]
    if set(values) == {'true', 'false'}:
        return 'boolean'
    if all(value.isdecimal() for value in values):
        return 'numeric'
    return 'enum'


def supported_groups(trajectories, by_slot):
    # query_batches uses this same traversal to assemble its trajectory axis.
    keys = defaultdict(list)
    for dialogue, edits in trajectories:
        for slot, domain in zip(dialogue.slots, dialogue.domains, strict=True):
            label = (slot_type(domain), dialogue.service, slot) if by_slot else slot_type(domain)
            keys[len(edits), len(domain)].append(label)
    batches = defaultdict(list)
    for batch, (_, names) in zip(terminal.query_batches(trajectories), sorted(keys.items()), strict=True):
        if batch[0].shape[1] != len(names):
            raise ValueError('Calibration batches disagree with the type partition')
        columns = defaultdict(list)
        for i, label in enumerate(names):
            columns[label].append(i)
        for label, indices in columns.items():
            batches[label].append(tuple(a[:, indices] for a in batch))
    return batches


def fit_group(batches, floor, parent, penalty, minimum):
    labels = sum(int((batch[-1] >= 2).sum()) for batch in batches)
    if labels < minimum:
        return None, {'eligible_labels': labels}

    def objective(parameters):
        loss, gradient = terminal.query_loss(parameters, batches, floor, 0.)
        delta = parameters - parent
        return loss + penalty * float(delta @ delta), gradient + 2. * penalty * delta

    fit = minimize(objective, parent, jac=True, bounds=BOUNDS, method='L-BFGS-B')
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError(f'Slot calibration failed: {fit.message}')
    return fit.x, {'eligible_labels': labels, 'parent_nll': float(objective(parent)[0]),
                   'calibrated_nll': float(terminal.query_loss(fit.x, batches, floor, 0.)[0]),
                   'parameters': fit.x.tolist()}


def fit(trajectories, floor, global_parameters):
    types, slots, receipt = {}, {}, {'type': {}, 'slot': {}}
    for by_slot, target in ((False, types), (True, slots)):
        for key, group in sorted(supported_groups(trajectories, by_slot).items()):
            parent = types.get(key[0], global_parameters) if by_slot else global_parameters
            parameters, metadata = fit_group(group, floor, parent, .04 if by_slot else .01, 300 if by_slot else 100)
            receipt['slot' if by_slot else 'type']['/'.join(key) if by_slot else key] = metadata
            if parameters is not None:
                target[key] = parameters
    return types, slots, receipt


def calibrated_edits(dialogue, edits, global_parameters, types, slots):
    columns = []
    for i, (slot, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True)):
        key = slot_type(domain)
        parameters = slots.get((key, dialogue.service, slot), types.get(key, global_parameters))
        weights = np.asarray([np.r_[turn[i][0], turn[i][1]] for turn in edits])
        calibrated = local.calibrate(local.action_logits(weights), parameters)
        columns.append([(float(row[0]), row[1:]) for row in calibrated])
    return list(zip(*columns, strict=True))


def snapshots(d, edits, floor, history=False):
    # Both runners only inspect field presence. The common conditioning supplies the
    # original smoothing floor at the latest anchor, after prior public constraints.
    calls = [set(turn.earlier_call) for turn in d.turns]
    select = local.filter_snapshots if history else delayed_snapshots
    for t, anchors, posterior in select(d.slots, d.domains, calls, edits):
        if len(anchors) >= 2:
            blank = noisy.Prefix(d.cluster, d.service, t, tuple(posterior), tuple(sorted(anchors.items())), (), ())
            yield noisy.condition(blank, floor)


def predict(prefix, rate):
    _, _, ranks, decoders = noisy.design(prefix, rate)
    mi = []
    for _, (_, prior, keep, writes) in prefix.anchors:
        joint, responses, _, _ = noisy.joint_readout(prior, keep, writes, rate)
        mi.append(information(joint, responses))
    return {'analytic': max(range(len(ranks)), key=lambda j: ranks[j][3]),
            'ec2': max(range(len(ranks)), key=lambda j: ranks[j][2]), 'mi': int(np.argmax(mi))}, decoders


def score(prefix, rate, decoders):
    _, outcomes, _ = noisy.future_outcomes(prefix, decoders)
    return [noisy.actual_expected(a, v, rate, 'iid') for a, v in zip(outcomes, prefix.fields, strict=True)]


def evaluate(d, edits, floor, common, types, slots, previous):
    programs = (list(local.recalibrate(edits, common)),
                calibrated_edits(d, edits, common, types, {}), calibrated_edits(d, edits, common, types, slots))
    traces = [snapshots(d, programs[k % 3], floor, history=k >= 3) for k in range(len(MODES))]
    for variants in zip(*traces, strict=True):
        base = variants[0]
        key = (d.cluster, d.service, base.turn)
        before = previous.pop(key)
        history = [(j, a[0]) for j, a in base.anchors]
        if list(map(list, history)) != before['history']:
            raise ValueError('Changed legal SGD read budget or history')
        for p in variants:
            if p.turn != base.turn or [(j, a[0]) for j, a in p.anchors] != history:
                raise ValueError('A model changed the eligible frames or read addresses')
        selections = {mode: {str(rate): predict(p, rate) for rate in terminal.NOISE}
                      for mode, p in zip(MODES, variants, strict=True)}
        # Query planning is complete before inspecting either labels or actual historical values.
        fields = tuple(d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in history)
        reference = d.turns[base.turn].reference
        modes = {}
        for mode, prefix in zip(MODES, variants, strict=True):
            p = replace(prefix, fields=fields, reference=reference)
            results = {}
            for rate in terminal.NOISE:
                chosen, decoders = selections[mode][str(rate)]
                values = score(p, rate, decoders)
                if mode == 'global' and rate == RATE:
                    np.testing.assert_array_equal(values, before['values'])
                results[str(rate)] = {'values': values, 'choices': chosen}
            modes[mode] = results
        yield {'key': key, 'history': history, 'fixed': before['controls'], 'modes': modes}


def run(args):
    raw, archived, selection = (json.loads(p.read_bytes()) for p in (args.prior, args.calibrated, args.selection))
    if archived['source'] != sha(terminal.__file__) or any(selection['sources'][k] != sha(getattr(args, k))
                                                          for k in ('prior', 'calibrated')):
        raise ValueError('Expected the frozen terminal calibration and matched selection')
    train, dev = [read_split(args.data / s) for s in ('train', 'dev')]
    if [train[2], dev[2]] != raw['datasets'][:2] or {noisy.fingerprint(d) for d in train[0]} & {noisy.fingerprint(d) for d in dev[0]}:
        raise ValueError('Use the frozen, disjoint training and development cohorts')
    hasher, reader, receipt = fit_reader(train[0])
    if receipt != archived['training']['reader']:
        raise ValueError('The fixed text reader differs from the calibration archive')
    common = np.asarray(archived['arms']['query_likelihood']['parameters'])
    floor = raw['floor']['floor']
    types, slots, calibration = fit(list(plans(train[0], hasher, reader)), floor, common)
    print('Training-only fit:', len(types), 'slot types and', len(slots), 'service-slot groups', flush=True)
    original = {tuple(r['key']): r for r in selection['records']}
    rows = [r for d, edits in plans(dev[0], hasher, reader) for r in evaluate(d, edits, floor, common, types, slots, original)]
    if original or len(rows) != selection['data']['dev']:
        raise ValueError('Missing or duplicated development frames')
    print('Frozen frame roster verified:', len(rows), 'frames', len({r['key'][0] for r in rows}), 'dialogues', flush=True)
    atomic_json(args.output, {'calibration': calibration, 'global': common.tolist(), 'floor': floor, 'records': rows,
                             'implementation': sha(__file__), 'sources': {k: sha(getattr(args, k))
                                                                          for k in ('prior', 'calibrated', 'selection')}})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'prior', 'calibrated', 'selection', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a new output path')
    run(args)
