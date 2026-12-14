"""Replay the frozen SGD decoder and audit conditional clean-read agreement."""

from argparse import ArgumentParser
from pathlib import Path
import json

import joblib
import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import benchmark_edit_closure_sgd_failure_budget as budget
from benchmarks import edit_closure_sgd_address_agreement as forecast
from benchmarks import edit_closure_sgd_clean_agreement as rule
from benchmarks import edit_closure_sgd_log_witness as evidence
from experiments.io import atomic_json, sha


RESULTS = artifact_path(__file__).parents[1]
ANCHOR = 'edit_closure_sgd_failure_budget_20261125/audit.json'
CONTROL = 'edit_closure_sgd_read_dominance_20261125/strict-development.json'
INPUTS = {
    'energy': 'edit_closure_sgd_state_energy_20261125/complete-development.json',
    'joint': 'edit_closure_sgd_joint_posterior_20261125/development.json',
    'unary': 'edit_closure_sgd_slot_posterior_20261125/development.json',
    'reader': 'edit_closure_sgd_temporal_screen_20261124/model.joblib',
    'reader_freeze': 'edit_closure_sgd_temporal_screen_20261124/freeze.json',
    'calibration': 'edit_closure_sgd_slot_calibration_20261125/development.json',
    'decoder': 'edit_closure_sgd_read_responsibility_20261125/boundary-development.json',
    'calibrated': 'edit_closure_sgd_request_calibration_20261125/development.json',
}
CAL, REPLAY, RANK = budget.calibration, budget.replay, budget.rank
ARMS = ('ec2', 'mi_address', 'independent_address', *rule.POLICIES, 'clean_agreement_upper', 'all_addresses_upper')
COMPARISONS = tuple((a, b) for a in ARMS[3:] for b in ARMS[:3])
FAMILY = 3*len(COMPARISONS)
EPS = 1e-12


def read(path):
    return json.loads((RESULTS/path).read_bytes())


def load_run(data):
    prior = read(ANCHOR)
    assert prior['stage'] == 'oracle_diagnostic' and prior['rate'] == .25 and prior['margin'] == forecast.MARGIN
    receipts = {k: sha(RESULTS/v) for k, v in INPUTS.items()}
    assert all(prior['inputs'][k] == v for k, v in receipts.items())
    e, joint, unary, weights, calibration, cut, reader_lock = (read(INPUTS[key]) for key in
        ('energy', 'joint', 'unary', 'decoder', 'calibration', 'calibrated', 'reader_freeze'))
    frozen = (np.asarray(unary['fit']['weights']), [tuple(x) for x in joint['named_pairs']],
              {k: np.asarray(v['weights']) for k, v in joint['fit']['uncertain'].items()})
    learned = (cut['terms'], {k: np.asarray(cut['fit'][k]) for k in ('pooled', 'context', 'schema')}, list(map(np.asarray, cut['ensemble'])))
    fixed = frozen, np.asarray(e['fit'][1]['weights']), tuple(map(np.asarray, weights['weights'])), learned
    reader = joblib.load(RESULTS/INPUTS['reader'])
    dialogues, _, digest = RANK.read_split(data/'dev')
    if digest != reader_lock['datasets'][1]:
        raise ValueError('The original SGD development release changed')
    stream = CAL.shared.previous.frame_rows(dialogues, reader, calibration)
    return stream, fixed, cut, prior, receipts, digest


def public_decisions(visible, prefix, fixed, baseline):
    frozen, shape, coefficients, learned = fixed
    bindings, _ = CAL.archive.witness.terminal_bindings(visible, prefix.turn, only_requests=True)
    menus = tuple(budget.decode.branches(visible, prefix, frozen, shape))
    if not len(menus) or len(menus) != len(prefix.anchors):
        raise ValueError('Expected the unchanged legal address menu')
    states = menus[0].states
    picks, supports = [], []
    for menu, (slot, (stamp, *_)) in zip(menus, prefix.anchors, strict=True):
        np.testing.assert_array_equal(states, menu.states)
        values, _ = CAL.decisions(visible, prefix, menu, slot, coefficients, bindings, learned)
        picks.append(values[:, REPLAY.INDEXES[1]])
        supports.append(evidence.historical_masks(visible, slot, stamp, prefix.turn)[-1])
    credible = np.ones(len(states), dtype=bool)
    for slot, value in bindings.items():
        credible &= states[:, slot] == value
    chosen, eligible, constants, delta = rule.choose(picks, supports, menus[0].prior, credible, baseline, budget.decode.RATE, forecast.MARGIN)
    return states, credible, picks, supports, chosen, eligible, constants, delta


def evaluate(dialogue, prefix, row, control, fixed):
    history = [[slot, at] for slot, (at, *_) in prefix.anchors]
    baseline, picked = row['current'], control['addresses']
    key = (prefix.cluster, prefix.service, prefix.turn)
    assert list(key) == row['key'] == control['key'] and history == row['history'] == control['history']
    assert baseline == picked['matched_ec2'] and all(t <= prefix.turn for _, t in history)
    public = CAL.shared.previous.masked(dialogue, prefix.turn)
    states, credible, picks, supports, chosen, entitled, constants, delta = public_decisions(public, prefix, fixed, baseline)
    base = {'ec2': baseline, 'mi_address': picked['matched_mi'], 'independent_address': picked['matched_independent']}
    # Recover private measurements only after the actual choices are frozen.
    reference, actual = RANK.factual(dialogue, prefix)
    target, = np.flatnonzero((states == reference).all(axis=1))
    measurements, clean, noise, valid = [], [], [], []
    for q, (p, mask, y) in enumerate(zip(picks, supports, actual, strict=True)):
        y -= 2
        hits = (p == target).astype(int)
        np.testing.assert_array_equal(hits, row['evidence'][q][1])
        assert y == row['evidence'][q][0]
        clean.append(int(hits[y]))
        noise.append(float(hits.mean()))
        measurements.append(.75*clean[-1]+.25*noise[-1])
        valid.append(bool(not mask.any() or mask[y]))
        np.testing.assert_allclose(measurements[-1], row['returns'][q], atol=EPS, rtol=0.)
    for arm, q in chosen.items():
        if valid[baseline] and valid[q] and q != baseline:
            assert clean[q] == clean[baseline]
            if arm == 'bound_state_dominance' and credible[target]:
                assert measurements[q] + EPS >= measurements[baseline]

    def best(menu):
        return max(menu, key=lambda q: (measurements[q], q == baseline, -q))

    addresses = {**base, **chosen, 'clean_agreement_upper': best(entitled), 'all_addresses_upper': best(range(len(history)))}
    return {'key': row['key'], 'history': history, 'addresses': addresses, 'eligible': entitled,
            'clean_outputs': constants, 'actual_support': valid, 'scope_size': [int(m.sum()) for m in supports],
            'clean_agreement_target': bool(constants[baseline] == target), 'binding_target': bool(credible[target]),
            'distinct_clean_target': int(target),
            'scores': {k: measurements[q] for k, q in addresses.items()},
            'clean': {k: clean[q] for k, q in addresses.items()}, 'noise': {k: noise[q] for k, q in addresses.items()},
            'predicted_noise_gain': {k: float(delta[q, constants[baseline]]) if constants[baseline] is not None else 0. for k, q in chosen.items()}}


def summarize(rows, seen):
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen], 'unseen': [r for r in rows if r['key'][1] not in seen]}
    assert [len(v) for v in groups.values()] == [758, 413, 345]
    summary = {}
    for group, seq in groups.items():
        arr = {m: np.asarray([r['scores'][m] for r in seq]) for m in ARMS}
        delta = np.column_stack([arr[a]-arr[b] for a, b in COMPARISONS])
        delta[np.abs(delta) < EPS] = 0.
        limits, clusters = REPLAY.archive.intervals(seq, delta, FAMILY)
        events = {}
        for method in ARMS[3:]:
            edited = [r for r in seq if r['addresses'][method] != r['addresses']['ec2']]
            events[method] = {'switches': len(edited), 'gains': sum(r['scores'][method] > r['scores']['ec2']+EPS for r in edited),
                              'losses': sum(r['scores'][method]+EPS < r['scores']['ec2'] for r in edited),
                              'new_clean_errors': sum(r['clean'][method] < r['clean']['ec2'] for r in edited),
                              'fixed_clean_errors': sum(r['clean'][method] > r['clean']['ec2'] for r in edited),
                              'actual_support_violations': sum(not r['actual_support'][r['addresses'][method]] or
                                                               not r['actual_support'][r['addresses']['ec2']] for r in edited),
                              'shared_clean_target_errors': sum(not r['clean_agreement_target'] for r in edited)}
        summary[group] = {'frames': len(seq), 'dialogues': clusters, 'percent': {m: float(100*v.mean()) for m, v in arr.items()},
                          'paired_pp': {f'{a}/{b}': bounds.tolist() for (a, b), bounds in zip(COMPARISONS, limits, strict=True)},
                          'eligible_frames': sum(len(r['eligible']) > 1 for r in seq), 'events': events}
        print(group, summary[group]['eligible_frames'], summary[group]['percent'], flush=True)
    return summary


def run(paths):
    stream, fixed, cut, prior, receipts, digest = load_run(paths.data)
    controls = read(CONTROL)
    assert controls['rate'] == .25
    matched = {tuple(r['key']): r for r in controls['records']}
    before = {tuple(r['key']): r for r in prior['records']['development']}
    results = []
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        results.append(evaluate(dialogue, prefix, before.pop(key), matched.pop(key), fixed))
    assert not before and not matched
    seen = set(cut['seen_services'])
    report = summarize(results, seen)
    for bucket, name in (('all', 'development'), ('unseen', 'development_unseen')):
        np.testing.assert_allclose([report[bucket]['percent'][m] for m in ('ec2', 'all_addresses_upper')],
                                   prior['summary'][name]['accuracy_ceilings'][:2], rtol=0., atol=1e-10)
    atomic_json(paths.output, {'source': sha(__file__), 'rule': sha(rule.__file__), 'anchor': sha(RESULTS/ANCHOR),
                              'controls': sha(RESULTS/CONTROL), 'inputs': receipts, 'data': digest, 'read_budget': 1,
                              'rate': .25, 'margin': forecast.MARGIN, 'ci_family': FAMILY, 'seen_services': sorted(seen),
                              'stage': 'existing_development_diagnostic', 'summary': report, 'records': results})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
