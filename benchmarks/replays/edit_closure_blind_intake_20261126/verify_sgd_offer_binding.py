"""Reproduce the training-selected binding in the native one-read prediction path."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_fresh_dialogue_scores as scoring
from benchmarks import edit_closure_fresh_sgd_replay as native
from experiments.io import atomic_json, sha
from . import sgd_offer_binding_replay as archived


UPDATE = native.updates
ARM = UPDATE.OFFER_BINDING_REFERENCE
SHARED = ('candidate', *UPDATE.PEERS)


def verify(data, output):
    root = artifact_path(__file__).with_name('sgd-offer-binding')
    lock = gate.pinned_protocol(sgd_candidate=UPDATE.OFFER_BINDING_MODE)
    modes = lock['sgd_prediction']['quantity_revision']
    development = native.read(root/'development.json')
    previous = archived.PARENT/'development.jsonl.gz'
    if (development['training_sha256'] != modes[UPDATE.OFFER_BINDING_MODE]['freeze']
            or development['baseline_sha256'] != sha(previous)):
        raise ValueError('The earlier offer-binding development replay changed')
    rows = archived.frozen.study.SCOPE.parent.load(previous)
    expected = {tuple(row['key']): row for row in rows}
    deltas = {tuple(row['key']): row for row in development['changes'] if row['modes']}
    menu = {key: r['history'] for key, r in expected.items()}
    by_dialogue = defaultdict(dict)
    for (dialogue, service, turn), history in menu.items():
        by_dialogue[dialogue][service, turn] = history
    roster = [{'native_id': d, 'origin': ['sgd_old_dev', d], 'frames': [
        {'service': s, 'turn': turn, 'addresses': addresses} for (s, turn), addresses in frames.items()]}
        for d, frames in by_dialogue.items()]
    dialogues = native.SCREEN.read_split(data/'dev')[0]
    truth = scoring.sgd_frames(dialogues, by_dialogue)
    _, fixed, frozen_split, *_ = archived.frozen.study.AUDIT.load_run(data)
    old_modes = {k: v for k, v in modes.items() if k != UPDATE.OFFER_BINDING_MODE}
    original_choices = {tuple(r['key']): r['original'] for r in native.read(native.INPUTS['joint'])['records']}
    records, stats = [], Counter()
    for dialogue, prefix in archived.frozen.streams(data, False):
        key = (prefix.cluster, prefix.service, prefix.turn)
        visible = archived.frozen.study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        history, peers, _ = native.witness.policies(visible, prefix, *fixed[:3], original_choices.pop(key), calibration=True)
        source = expected[key]
        if history != menu[key]:
            raise ValueError(f'Legal history changed in {key}')
        current = UPDATE.response_states(visible, prefix, fixed, modes, peers)
        parent = UPDATE.response_states(visible, prefix, fixed, old_modes, peers)
        if current.keys() != parent.keys() | {ARM}:
            raise ValueError(f'An inherited method is missing in {key}')
        patch = deltas.pop(key, None)
        states = {arm: native.pack(*value) for arm, value in current.items()}
        for method, (address, values) in parent.items():
            if current[method][0] != address:
                raise ValueError(f'The new decoder changed an inherited address in {key}/{method}')
            if (patch is None or method not in SHARED) and not np.array_equal(current[method][1], values):
                raise ValueError(f'The new decoder changed an inherited branch in {key}/{method}')
        if states[ARM] != native.pack(*parent['candidate']):
            raise ValueError(f'The same-address parent ablation changed in {key}')
        checked = (*SHARED, ARM)
        for method in checked:
            name = 'candidate' if method == ARM else method
            q = history.index(current[method][0])
            payoff = source['expectations'][name]
            if patch is not None and method in SHARED:
                trial = patch['modes'][development['selected']]
                if patch['indices'][method] != q or trial['before'][q] != payoff:
                    raise ValueError(f'The archived read or decoded outcome changed in {key}/{method}')
                payoff = trial['after'][q]
            for condition, (rate, kind) in gate.sgd_noise.SCENARIOS.items():
                measured = gate.sgd_noise.arm_score(truth[key], key, states[method], method, rate, kind)
                expected_score = archived.frozen.study.ORIG.expect(np.asarray(payoff), condition)
                np.testing.assert_allclose(measured['expected'], expected_score, rtol=0., atol=1e-12)
                stats['verified_noise_payoffs'] += 1
            if states[method] != native.pack(*parent[name]):
                stats[f'changed_{method}_frames'] += 1
        records.append({'key': key, 'arms': {m: states[m] for m in checked}})
        stats['verified_update_tables'] += len(states)
    if deltas or original_choices or len(records) != len(rows) or len(records) != 758:
        raise ValueError('The archived development roster was not replayed completely')
    comparisons = {'metrics': ['state'], 'controls': [ARM, *UPDATE.PEERS], 'same_address': [ARM]}
    clusters, points = gate.pair_rows('SGD old development', roster, records, comparisons, truth, ())
    actual = gate.comparisons(clusters, points, comparisons, development['family'])['state']
    if actual != development['views']['all']['iid25']:
        raise ValueError('The original scoring entry point did not reproduce the archived intervals')
    seen = set(frozen_split['seen_services'])
    atomic_json(output, {'stage': 'native_one_read_offer_binding_development', 'source': sha(__file__),
        'training': modes[UPDATE.OFFER_BINDING_MODE]['freeze'], 'model_runtime': lock['sgd_prediction'],
        'archive': sha(root/'development.json'), 'frames': len(records), 'dialogues': len(roster),
        'unseen_frames': sum(r['key'][1] not in seen for r in rows), 'checks': dict(stats), 'iid25': actual})
    print(dict(stats), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    verify(args.data, args.output)
