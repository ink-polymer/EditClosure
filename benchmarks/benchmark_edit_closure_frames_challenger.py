"""Fit the explicit challenger confirmation policy and score frozen paired comparisons."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames as base
from . import benchmark_edit_closure_frames_confidence as earlier
from . import benchmark_edit_closure_frames_dev as dev
from . import benchmark_edit_closure_frames_lineage as lineage
from . import benchmark_edit_closure_frames_witness as old_run
from . import edit_closure_frames_challenger as new
from . import edit_closure_frames_data as data
from . import edit_closure_frames_model as models
from . import edit_closure_frames_native as native


PREVIOUS = data.RESULTS/'edit_closure_frames_lineage_20261206'
FAMILY = lineage.FAMILY+16


def compare_rows(rows, old, label):
    key = lambda record: (tuple(record['key']), record['copy_labels'])
    if list(map(key, rows)) != list(map(key, old)):
        raise ValueError('Paired source and state denominators changed')
    paired = [{'key': [(r['key'][0],)], 'endpoints': r['copy_labels']} for r in rows]
    values = np.stack((base.points(rows)[:, 0], base.points(old)[:, 0]), axis=1)
    return base.stats.comparisons(paired, values, {'metrics': ['state', 'copy_source'],
                                                    'controls': [label]}, FAMILY+4)


def replay(cases, assets, state, gate, likelihood, probe, minimum, floor, margins):
    paired = {m: [] for m in margins}
    for p, history, turn in cases:
        res = new.tally(p, history, turn, assets, state, gate, likelihood, probe, minimum, floor, margins)
        for m in margins:
            paired[m].append(res[m])
    return paired


def summarize(rows):
    return {'candidate_targeted_read_percent': float(100.*np.mean([r['targeted_challenger'] for r in rows])),
            'observed_confirmation_percent': float(100.*np.mean([r['confirmed_challenger_mass'] for r in rows])),
            'replan_acceptance_percent': old_run.activation(rows, 'accepted_response_mass'),
            'factual_source_rebinds_frames_corrections_regressions':
                np.asarray([r['factual_source_rebind'] for r in rows]).sum(axis=0).tolist()}


def fit_trip(train, assets, state, channel, probe, minimum, floor):
    original, vocab = assets[3:]
    z = original.pca.transform([public.embedding for public, *_ in train])
    features, labels = [], []
    for (public, history, turn), embedding in zip(train, z, strict=True):
        q, _, _, _, _, locks = new.compile_one(public, assets, state, channel, probe, minimum, floor, trip=False)
        response = native.read_log(history, q)
        pool = models.prior_options(public, vocab)
        prepared = new.decode.table(public, pool, q, response, state, original, assets[2])
        pool, scores, *_ = prepared
        start = locks[True][0]
        truth, _ = native.target(turn, public)
        rows = models.gate_rows(public, start, pool, {f'mpnet_{i}': v for i, v in enumerate(embedding)}, scores)
        for (slot, options), row in zip(pool.items(), rows, strict=True):
            wanted = truth.get(slot, native.EMPTY)
            possible = {opt.mode for opt in options if opt.value == wanted}
            if models.materialize(slot, start.get(slot, new.decode.EMPTY), q, response).value == wanted:
                possible.add('keep')
            if possible:
                features.append(row)
                labels.append(next(mode for mode in native.MODES if mode in possible))
    if set(labels) != set(native.MODES):
        raise ValueError('The matched TripPy adaptation needs all five gates')
    gate = models.logit_fit(features, labels, c=8., balance='balanced')
    final = (*assets[:3], replace(original, gate=gate), vocab)
    return final, {'native_route_counts': dict(Counter(labels)), 'iterations': gate[1].n_iter_.tolist()}


def fit(args, corpus, vectors, split):
    previous = data.intake.read(PREVIOUS/'freeze.json')
    if previous['heads'] != sha(PREVIOUS/'heads.joblib'):
        raise ValueError('Previous source and state heads changed')
    assets, state, gate, likelihood = joblib.load(PREVIOUS/'heads.joblib')
    minimum = previous['selection']['read_floor']
    train = list(earlier.run_cases(corpus, vectors, split['roster']['rank_fit'], assets))
    probe, receipt = new.fit(train, assets, state, likelihood, minimum, include_disputed=args.include_disputed)
    print('Fitted the confirming-witness model.', receipt, flush=True)
    calibrate = list(earlier.run_cases(corpus, vectors, split['roster']['select'], assets))
    choices = {}
    for floor in new.FLOORS:
        evaluations = replay(calibrate, assets, state, gate, likelihood, probe, minimum, floor, new.MARGINS)
        for threshold, rows in evaluations.items():
            points = earlier.point_table(rows)
            vs_locked = np.asarray(points['candidate'])-points['fixed_plan']
            versus = np.asarray(points['candidate'])-np.maximum(points['fixed_plan'], points['rules_on_independent'])
            choices[f'{floor}/{threshold}'] = {'read_value_floor': floor, 'source_margin': threshold, 'points': points,
                'vs_locked': vs_locked.tolist(), 'vs_strongest_state_source': versus.tolist(), **summarize(rows)}
    feasible = [x for x in choices.values() if min(x['vs_locked']) >= -1e-10]
    eligible = [x for x in feasible if x['replan_acceptance_percent'][1] > 0.]
    best = max(eligible or feasible or list(choices.values()),
               key=lambda x: (min(x['vs_strongest_state_source']), sum(x['vs_strongest_state_source']),
                              x['points']['candidate'][0], x['source_margin']))
    assets, trip_stats = fit_trip(train, assets, state, likelihood, probe, minimum, best['read_value_floor'])
    with atomic_binary(args.output/'heads.joblib', replace=False) as f:
        joblib.dump((assets, state, gate, likelihood, probe, minimum), f, compress=3)
    atomic_json(args.output/'freeze.json', {'stage': 'challenger_frozen_before_confirmation', 'policy': best,
                'examples': receipt, 'same_start_trippy': trip_stats, 'candidates': choices,
                'previous_freeze': sha(PREVIOUS/'freeze.json'), 'heads': sha(args.output/'heads.joblib'),
                'split': sha(lineage.PREVIOUS/'split.json'), 'implementation': sha(new.__file__),
                'runner': sha(__file__), 'family': FAMILY, 'one_read': True, 'source_gate_minimum': min(new.MARGINS),
                'include_disputed_channels': args.include_disputed,
                'old_holdout_used_in_selection': False, 'internal_confirmation_used_in_selection': False})
    print('Froze challenger confirmation policy:', best, flush=True)


def final(args, corpus, vectors, split, parent):
    freeze = data.intake.read(args.output/'freeze.json')
    if (freeze['heads'] != sha(args.output/'heads.joblib') or freeze['implementation'] != sha(new.__file__)
            or freeze['runner'] != sha(__file__) or freeze['split'] != sha(lineage.PREVIOUS/'split.json')):
        raise ValueError('Frozen challenger configuration changed after selection')
    assets, state, gate, channel, probe, minimum = joblib.load(args.output/'heads.joblib')
    policy = freeze['policy']
    phase = args.action
    keys = split['roster']['confirm'] if phase == 'confirm' else parent['roster']['test']
    print('One-read challenger frozen comparison:', phase, len(keys), 'frames', flush=True)
    m = policy['source_margin']
    rows = replay(earlier.run_cases(corpus, vectors, keys, assets), assets, state, gate, channel, probe,
                  minimum, policy['read_value_floor'], (m,))[m]
    result = base.score(rows, {'roster': {'test': keys}, 'family': FAMILY, 'bootstrap_draws': 500_000})
    result.pop('factorial_prediction_change_frames')
    before = json.loads(gzip.decompress((PREVIOUS/f'{phase}-paired.json.gz').read_bytes()))
    result.update({**summarize(rows), 'vs_previous_frozen': compare_rows(rows, before, 'previous_frozen'),
                   'changed_addresses_against_previous': sum(tuple(a['address']) != tuple(b['address'])
                                                             for a,b in zip(rows,before,strict=True)),
                   'policy': sha(args.output/'freeze.json')})
    dev.write_records(args.output/f'{phase}-paired.json.gz', rows)
    atomic_json(args.output/f'{phase}-scores.json', result)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fit', 'confirm', 'outer'))
    p.add_argument('--include-disputed', action='store_true')
    for name in ('archive', 'weights', 'cache', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    args = p.parse_args()
    corpus, vectors, lock, parent = earlier.load_inputs(args, outer=args.action == 'outer')
    split = earlier.lock_split(lock)
    if split != data.intake.read(lineage.PREVIOUS/'split.json'):
        raise ValueError('Development, gate calibration and confirmation splits changed')
    if args.action == 'fit':
        fit(args, corpus, vectors, split)
    else:
        final(args, corpus, vectors, split, parent)


if __name__ == '__main__':
    main()
