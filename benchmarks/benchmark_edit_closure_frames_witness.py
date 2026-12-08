"""Freeze the calibrated one-read source witness and compare matched baselines."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames as original
from . import benchmark_edit_closure_frames_confidence as earlier
from . import benchmark_edit_closure_frames_dev as dev
from . import benchmark_edit_closure_frames_lineage as audit
from . import edit_closure_frames_binding as binding
from . import edit_closure_frames_confidence as decode
from . import edit_closure_frames_data as data
from . import edit_closure_frames_lineage as witness
from . import edit_closure_frames_model as models
from . import edit_closure_frames_native as native


def records(inputs, assets, state, gate, likelihood, floor, margins):
    data_by_margin = {m: [] for m in margins}
    for p, h, r in inputs:
        frame = witness.tally(p, h, r, assets, state, gate, likelihood, floor, margins)
        for m in margins:
            data_by_margin[m].append(frame[m])
    return data_by_margin


def comparison(a, b, label, family=audit.FAMILY+4):
    keys = lambda rows: [(tuple(r['key']), r['copy_labels']) for r in rows]
    if keys(a) != keys(b):
        raise ValueError('The new and comparison predictions are not paired')
    rows = [{'key': [(r['key'][0],)], 'endpoints': r['copy_labels']} for r in a]
    values = np.stack((original.points(a)[:, 0], original.points(b)[:, 0]), axis=1)
    return original.stats.comparisons(rows, values, {'metrics': ['state', 'copy_source'], 'controls': [label]}, family)


def activation(rows, field):
    return (100.*np.asarray([r[field] for r in rows]).mean(axis=0)).tolist()


def validate_training(args, corpus, vectors, split):
    (assets, ranker, gate), archived = audit.fixed_inputs()
    folder = args.output
    expected = data.intake.read(audit.PREVIOUS/'split.json')
    if split != expected:
        raise ValueError('The original internal splits must be restored')
    lexicon, chooser, reference, old_trip, vocab = assets
    train = list(earlier.run_cases(corpus, vectors, split['roster']['rank_fit'], assets))
    calibrate = list(earlier.run_cases(corpus, vectors, split['roster']['gate_fit'], assets))
    source_profile = witness.profile(train)
    temp, nll = witness.temperature(calibrate, assets, ranker)
    likelihood = replace(source_profile, temperature=temp)
    select = list(earlier.run_cases(corpus, vectors, split['roster']['select'], assets))
    old_choice = [binding.choose(p, vocab, chooser) for p, _, _ in select]
    lookup = {}
    for floor in (None, *witness.READ_FLOORS):
        scored = records(select, assets, ranker, gate, likelihood, floor, witness.SOURCE_MARGINS)
        for threshold, rows in scored.items():
            p = earlier.point_table(rows)
            gains = (np.asarray(p['candidate'])-p['fixed_plan']).tolist()
            margins = (np.asarray(p['candidate'])-
                       np.maximum(p['fixed_plan'], p['rules_on_independent'])).tolist()
            label = f'{floor}/{threshold}'
            lookup[label] = {'read_floor': floor, 'source_margin': threshold, 'points': p, 'vs_locked': gains,
                             'vs_strongest_screened_control': margins,
                             'activation_percent': activation(rows, 'accepted_response_mass'),
                             'source_exposure_percent': activation(rows, 'source_exposure'),
                             'changed_paid_addresses': sum(a != tuple(r['address'])
                                                           for a, r in zip(old_choice, rows, strict=True))}
    stable = [p for p in lookup.values() if min(p['vs_locked']) >= -1e-12]
    options = stable if stable else list(lookup.values())
    policy = max(options, key=lambda p: (min(p['vs_strongest_screened_control']),
                                         sum(p['vs_strongest_screened_control']),
                                         p['points']['candidate'][0], p['source_margin']))
    samples, train_choices = [], Counter()
    for public, history, turn in train:
        q, _, _, _, _, _, _ = witness.compile_one(public, assets, ranker, likelihood, policy['read_floor'],
                                                   with_trip=False)
        samples.append((public, q, native.read_log(history, q), native.target(turn, public)))
        train_choices[q[1]] += 1
    fitted_trip, trip_stats = decode.fit_trip(samples, vocab, ranker, old_trip, reference, structured=True)
    final = lexicon, chooser, reference, fitted_trip, vocab
    with atomic_binary(folder/'heads.joblib', replace=False) as f:
        joblib.dump((final, ranker, gate, likelihood), f, compress=3)
    atomic_json(folder/'freeze.json', {'stage': 'source_witness_frozen_before_confirmation',
                 'selection': policy, 'candidates': lookup, 'temperature_grid_nll': nll, 'temperature': temp,
                 'training_calibration_examples': likelihood.examples, 'training_address_fields': dict(train_choices),
                 'trip_same_start_fit': trip_stats, 'parent': archived['model_sha'],
                 'heads': sha(folder/'heads.joblib'), 'roster': sha(audit.PREVIOUS/'split.json'),
                 'implementation': sha(witness.__file__), 'runner': sha(__file__), 'family': audit.FAMILY,
                 'budget': 1, 'source_gate_minimum_tested': min(witness.SOURCE_MARGINS),
                 'outer_used_in_selection': False, 'internal_confirmation_used_in_selection': False})
    print('Policy frozen after training-fold selection:', policy, flush=True)


def final_score(args, corpus, vectors, split, parent):
    folder = args.output
    freeze = data.intake.read(folder/'freeze.json')
    if (freeze['heads'] != sha(folder/'heads.joblib') or freeze['implementation'] != sha(witness.__file__)
            or freeze['runner'] != sha(__file__) or freeze['roster'] != sha(audit.PREVIOUS/'split.json')
            or freeze['family'] != audit.FAMILY or freeze['budget'] != 1):
        raise ValueError('The selected policy changed after freezing')
    assets, ranker, gate, likelihood = joblib.load(folder/'heads.joblib')
    phase = args.action
    keys = split['roster']['confirm'] if phase == 'confirm' else parent['roster']['test']
    config = {'roster': {'test': keys}, 'family': audit.FAMILY, 'bootstrap_draws': 500_000}
    policy = freeze['selection']
    cutoff = policy['source_margin']
    print('Frozen source witness on', phase, 'with', len(keys), 'frames', flush=True)
    rows = records(earlier.run_cases(corpus, vectors, keys, assets), assets, ranker, gate, likelihood,
                   policy['read_floor'], (cutoff,))[cutoff]
    base_rows = json.loads(gzip.decompress((audit.PREVIOUS/f'{phase}-gated-paired.json.gz').read_bytes()))
    raw = []
    for row in rows:
        raw.append({**row, 'outcomes': {**row['outcomes'], 'candidate': row['outcomes']['ungated']}})
    report = original.score(rows, config)
    report.pop('factorial_prediction_change_frames')
    report.update({'source_and_state_replan_acceptance_percent': activation(rows, 'accepted_response_mass'),
                   'raw_source_change_and_explicit_cue_exposure_percent': activation(rows, 'source_exposure'),
                   'previous_frozen_model': comparison(rows, base_rows, 'preceding_confidence_pipeline'),
                   'gate_vs_ungated_same_witness': comparison(rows, raw, 'ungated_witness'),
                   'address_changes_against_previous': sum(tuple(a['address']) != tuple(b['address'])
                                                           for a, b in zip(rows, base_rows, strict=True)),
                   'freeze': sha(folder/'freeze.json')})
    dev.write_records(folder/f'{phase}-paired.json.gz', rows)
    atomic_json(folder/f'{phase}-scores.json', report)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('fit', 'confirm', 'outer'))
    for n in ('archive', 'weights', 'cache', 'output'):
        cli.add_argument('--'+n, type=Path, required=True)
    args = cli.parse_args()
    corpus, vectors, old, parent = earlier.load_inputs(args, outer=args.action == 'outer')
    split = earlier.lock_split(old)
    if split != data.intake.read(audit.PREVIOUS/'split.json'):
        raise ValueError('The inner-file audit changed the split')
    if args.action == 'fit':
        validate_training(args, corpus, vectors, split)
    else:
        final_score(args, corpus, vectors, split, parent)


if __name__ == '__main__':
    main()
