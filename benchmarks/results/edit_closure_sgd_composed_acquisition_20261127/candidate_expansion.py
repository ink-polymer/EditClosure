"""Add closed single-slot hypotheses to the frozen one-read response branches."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_composed_acquisition_20261127 import replay, verify
from experiments.io import atomic_json, sha


BASE = 'original_decoder'
ARMS = ('joint', 'joint_and_prior')
METHODS = (BASE, *ARMS)


def expand(states, table, posterior, protected):
    """Retain the old state and its single-slot neighbors among the reader's top two."""
    dims = tuple(map(len, posterior))
    strides = np.asarray([int(np.prod(dims[i+1:])) for i in range(len(dims))])
    current = states[table]
    pieces = [table[:, None]]
    for slot, prob in enumerate(posterior):
        if slot in protected:
            continue
        top = np.argsort(-prob, kind='stable')[:2]
        pieces.append(table[:, None]+(top[None, :]-current[:, slot, None])*strides[slot])
    return np.column_stack(pieces)


def branch_choices(menu, options):
    response = menu.noisy_joint.sum(axis=1)
    conditional = menu.noisy_joint/response[:, None]
    local = np.take_along_axis(conditional, options, axis=1)
    before = menu.prior[options]
    gain = local-local[:, :1]
    agreed = np.minimum(gain, before-before[:, :1])
    outcomes = {BASE: options[:, 0]}
    for arm, estimate in zip(ARMS, (gain, agreed), strict=True):
        indices = estimate.argmax(axis=1)
        maximum = estimate[np.arange(len(estimate)), indices]
        outcomes[arm] = options[np.arange(len(estimate)), np.where(maximum > replay.MARGIN, indices, 0)]
    return outcomes


def frame(d, p, fixed, r):
    visible = replay.SCAN.shared.masked(d, p.turn)
    menus = tuple(replay.AUDIT.budget.decode.branches(visible, p, *fixed[:2]))
    states = state_grid(tuple(map(len, visible.domains)))
    carrier = replay.compose.CARRIER.policy.carrier_evidence(visible, p.turn)['committed_replace']
    preference = replay.compose.replay.policy.preference_edits(visible, p.turn)['fill_blank']
    if (carrier, preference) != (replay.previous.cue(r, 'carrier'), replay.previous.cue(r, 'preference')):
        raise ValueError('The explicit carrier and preference updates changed')
    protected = carrier.keys() | preference.keys()
    q = r['incumbent']
    options = [expand(states, np.asarray(table), p.posterior, protected) for table in r['composed']]
    actions = branch_choices(menus[q], options[q])
    for m, opts, original in zip(menus, options, r['composed'], strict=True):
        orig = np.asarray(original)
        np.testing.assert_array_equal(m.states, states)
        np.testing.assert_array_equal(opts[:, 0], orig)
        delta = states[opts] != states[orig, None, :]
        if (np.any(delta.sum(axis=2)>1) or any(delta[:, :, slot].any() for slot in protected)
                or len(opts) != len(m.noisy_joint)):
            raise ValueError('An expanded state changed a frozen field or exceeded one slot edit')

    label, actual = replay.AUDIT.RANK.factual(d, p)
    target = r['target']
    received = [i-2 for i in actual]
    if tuple(states[target]) != label or received != r['observed']:
        raise ValueError('The expanded decoder used a different factual trace')
    scores = {m: replay.score(table, target, received[q]) for m, table in actions.items()}
    if scores[BASE] != r['payoff'][q]:
        raise ValueError('The unchanged arm does not reproduce the locked decoder')
    reachable = [[int(target in opt[y]), int(np.any(opt == target))] for opt, y in zip(options, received, strict=True)]
    if any(c < p[0] or c2 < int(p[1] > 0) for (c, c2), p in zip(reachable, r['payoff'], strict=True)):
        raise ValueError('Adding candidates must preserve every existing reference-state branch')
    return {'key': r['key'], 'scores': scores, 'addresses': r['anchors'],
            'prior': {m: r['payoff'][i] for m, i in r['anchors'].items()},
            'reachable': reachable, 'existing': [[int(c), int(u>0)] for c, u, _ in r['payoff']],
            'changes': {m: int(np.count_nonzero(table != actions[BASE])) for m, table in actions.items()}}


def run(stream, fixed, book):
    rows = []
    for d, p in stream:
        rows.append(frame(d, p, fixed, book.pop((p.cluster, p.service, p.turn))))
    if book:
        raise ValueError('Candidate expansion is missing replay frames')
    return rows


def report(rows):
    incumbents = np.asarray([r['addresses'][replay.BASE] for r in rows])
    coverage = {}
    for m in ('existing', 'reachable'):
        c = [np.asarray(r[m]) for r in rows]
        coverage[m] = {'incumbent': np.stack([x[i] for x, i in zip(c, incumbents, strict=True)]).sum(axis=0).tolist(),
                       'all_legal_addresses': np.stack([x.max(axis=0) for x in c]).sum(axis=0).tolist()}
    measures = {m: np.asarray([r['scores'][m] for r in rows]) for m in METHODS}
    base = measures[BASE]
    effect = {}
    for m, value in measures.items():
        iid = replay.expect(value, 'iid25')
        effect[m] = {'clean_pct': float(100*value[:, 0].mean()), 'iid25_pct': float(100*iid.mean()),
                     'iid25_gain_pp': float(100*(iid-replay.expect(base, 'iid25')).mean()),
                     'clean_fixes': int(np.count_nonzero(value[:, 0] > base[:, 0])),
                     'clean_losses': int(np.count_nonzero(value[:, 0] < base[:, 0])),
                     'changed_response_branches': sum(r['changes'][m] for r in rows)}
    return {'frames': len(rows), 'coverage': coverage, 'effects': effect}


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('run', 'data', 'out'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    read, inputs = replay.AUDIT.read, replay.AUDIT.INPUTS
    root = args.run.resolve()
    train_path, dev_path = (root/f'{part}.jsonl.gz' for part in ('training', 'development'))
    old = read(root/'summary.json')
    lock = read(root/'freeze.json')
    if sha(train_path) != lock['training'] or sha(dev_path) != old['development'] or sha(root/'freeze.json') != old['freeze']:
        raise ValueError('The candidate expansion requires the exact all-address replay')
    dev, fixed, split, _, receipts, identify = replay.AUDIT.load_run(args.data)
    train, _, train_id = replay.AUDIT.RANK.read_split(args.data/'train')
    if receipts != lock['inputs'] or (train_id, identify) != (lock['dataset'], old['dataset']):
        raise ValueError('The frozen encoder or its original dataset changed')
    reader = joblib.load(replay.AUDIT.RESULTS/inputs['reader'])
    rows = run(replay.SCAN.shared.frame_rows(train, reader, read(inputs['calibration'])), fixed,
               replay.indexed(verify.load(train_path)))
    folds = []
    for f in split['folds']:
        sample = [r for r in rows if r['key'][1] in f['services']]
        if len(sample) != f['original_frames']:
            raise ValueError('The original training service fold changed')
        folds.append({'services': f['services'], **report(sample)})
    train_summary = report(rows)
    eligible = [m for m in ARMS if train_summary['effects'][m]['iid25_gain_pp']>replay.EPS
                and train_summary['effects'][m]['clean_losses']==0
                and all(f['effects'][m]['iid25_gain_pp'] >= -replay.EPS for f in folds)]
    winner = max(eligible, key=lambda m: train_summary['effects'][m]['iid25_gain_pp'], default=BASE)
    print('Candidate expansion training', train_summary, 'selected', winner, flush=True)
    dev_rows = run(dev, fixed, replay.indexed(verify.load(dev_path)))
    seen = set(split['seen_services'])
    groups = {'all': dev_rows, 'seen': [r for r in dev_rows if r['key'][1] in seen],
              'unseen': [r for r in dev_rows if r['key'][1] not in seen]}
    family = old['family']+len(groups)*len(replay.noise.SCENARIOS)*len(ARMS)*len(replay.CONTROLS)
    comparisons = [(s, a, b) for s in replay.noise.SCENARIOS for a in ARMS for b in replay.CONTROLS]
    development = {}
    for name, group in groups.items():
        differences = np.column_stack([[replay.expect(np.asarray(r['scores'][a]), s)
                                        - replay.expect(np.asarray(r['prior'][b]), s) for r in group] for s, a, b in comparisons])
        differences[np.abs(differences)<replay.EPS] = 0.
        intervals, _ = replay.AUDIT.REPLAY.archive.intervals(group, differences, family)
        development[name] = {**report(group), 'paired_pp': {f'{s}/{a}/{b}': bounds.tolist()
                                                            for (s, a, b), bounds in zip(comparisons, intervals, strict=True)}}
    atomic_json(args.out, {'scope': 'archived_train_and_development', 'source': sha(__file__), 'one_read': 1,
                           'training_source': sha(train_path), 'development_source': sha(dev_path),
                           'family': family, 'training': train_summary, 'folds': folds, 'selected': winner,
                           'development': development, 'development_rows': dev_rows})


if __name__ == '__main__':
    main()
