"""Fit and evaluate a gated counterfactual read ranker on Microsoft Frames."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
import gzip
from itertools import groupby
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames_read_rank as prior
from . import edit_closure_frames_read_utility as model


ROOT = prior.data.RESULTS / 'edit_closure_frames_read_rank_20261206'
FAMILY = prior.FAMILY + 16
FLOORS = (.03, .06, .10, .18, .30)
WEIGHTS = (1., 4., 12.)
read_json = prior.data.intake.read
decode = prior.previous
native = prior.native
confidence = prior.confidence


def inputs(args, outer=False):
    corpus, vectors, inner, parent = confidence.load_inputs(args, outer=outer)
    split = confidence.lock_split(inner)
    if split != read_json(prior.lineage.PREVIOUS / 'split.json'):
        raise ValueError('The frozen inner Frames split changed')
    return corpus, vectors, split, parent


def anchor(folder):
    freeze = read_json(ROOT / 'freeze.json')
    archive = folder / 'previous-selector-source' / 'edit_closure_frames_challenger.py'
    if (freeze['heads'] != sha(ROOT / 'heads.joblib') or freeze['decoder'] != sha(archive)
            or freeze['implementation'] != sha(prior.acquire.__file__)):
        raise ValueError('The previous ranker or its archived source changed')
    return joblib.load(ROOT / 'heads.joblib'), freeze


def expected(row):
    clean, uniform = row['outcomes']['candidate']
    return tuple(Fraction(3*a, 4) + Fraction(b, 4*row['alphabet'])
                 for a, b in zip(clean, uniform, strict=True))


def evaluate_address(case, heads, floor, margin, prepared, address):
    public, history, turn = case
    branches = {margin: []}
    row = decode.tally(public, history, turn, *heads, floor, (margin,), prepared=prepared,
                       address=address, trace=branches)[margin]
    q = row['address']
    factual = native.read_log(history, q)
    alpha = set(heads[0][-1].get(q[1], (native.EMPTY,)))
    distribution = defaultdict(Fraction)
    clean = None
    for letters, state, sources in branches[margin]:
        mass = Fraction(3*int(factual in letters), 4) + Fraction(len(letters & alpha), 4*len(alpha))
        distribution[sources] += mass
        if factual in letters:
            values = {s: decode.models.materialize(s, x, q, factual).value for s, x in state.items()}
            clean = {s: v for s, v in values.items() if v}, sources
    if clean is None or sum(distribution.values()) != 1:
        raise ValueError('A counterfactual read must partition its response channel')
    return row, clean, dict(distribution)


def label(cases, heads, freeze, named):
    assets, state, _, channel, probe, minimum = heads
    floor = freeze['selection']['read_floor']
    margin = freeze['source_gate']
    records, diagnosis = [], []
    for case in cases:
        public, history, turn = case
        prepared = decode.before(public, assets, state, channel, minimum, include_disputed=probe.include_disputed)
        fallback, _, _, pending = prepared
        candidates = list(zip(pending, decode.gains(probe, pending), strict=True))
        original, _, options = model.options(fallback, candidates, probe.acquisition, floor, margin)
        if not options:
            continue
        base, clean, dist = evaluate_address(case, heads, floor, margin, prepared, None)
        if base['address'] != original:
            raise ValueError('The training anchor must reproduce the frozen read')
        state_base, source_base = expected(base)
        truth = native.target(turn, public)[1]
        for q, feats in options.items():
            result, factual, other = evaluate_address(case, heads, floor, margin, prepared, q)
            new_state, new_source = expected(result)
            records.append({'key': public.key, 'address': q, 'features': feats,
                            'state_delta': float(new_state - state_base), 'source_delta': float(new_source - source_base),
                            'same_factual_output': factual == clean, 'same_source_distribution': other == dist})
            for item in named.get(public.key, ()):
                if tuple(item['true_address']) == q:
                    diagnosis.append({'key': public.key, 'truth': truth, 'old_address': original, 'audited_address': q,
                                      'old_report': native.read_log(history, original), 'report': native.read_log(history, q),
                                      'old_factual_sources': clean[1], 'new_factual_sources': factual[1],
                                      'factual_state_unchanged': clean[0] == factual[0],
                                      'source_delta': float(new_source - source_base), 'gate_gain': item['gate_gain_if_report_matches']})
    return records, diagnosis


def counts(rows):
    deltas = Counter('positive' if r['source_delta'] > 0 else 'negative' if r['source_delta'] < 0 else 'zero' for r in rows)
    return {'addresses': len(rows), 'frames': len({tuple(r['key']) for r in rows}), **dict(deltas),
            'identical_clean_predictions': sum(r['same_factual_output'] for r in rows),
            'identical_source_response_distribution': sum(r['same_source_distribution'] for r in rows),
            'source_improvable_frames': len({tuple(r['key']) for r in rows if r['source_delta'] > 0})}


def candidate_results(rows, ranker):
    scores = ranker.score([r['features'] for r in rows])
    winners = [max(group, key=lambda p: p[1])
               for _, group in groupby(zip(rows, scores, strict=True), key=lambda p: tuple(p[0]['key']))]
    for floor in FLOORS:
        chosen = [row for row, score in winners if score > floor]
        yield floor, {'read_changes': len(chosen), 'additional_expected_source_hits': sum(r['source_delta'] for r in chosen),
                      'additional_expected_state_hits': sum(r['state_delta'] for r in chosen),
                      'improved_source_frames': sum(r['source_delta'] > 0 for r in chosen),
                      'degraded_source_frames': sum(r['source_delta'] < 0 for r in chosen),
                      'identical_clean_predictions': sum(r['same_factual_output'] for r in chosen)}


def fit(args, corpus, vectors, split):
    folder = args.output
    heads, old = anchor(folder)
    if old['source_gate'] != .25 or old['selection']['read_floor'] < .03:
        raise ValueError('A previous gate was relaxed')
    named = defaultdict(list)
    for row in read_json(ROOT / 'five-errors-before.json')['cases']:
        named[tuple(row['key'])].append(row)
    fit_data, details, receipts = {}, [], {}
    train = None
    for part in ('rank_fit', 'gate_fit', 'select'):
        cases = list(confidence.run_cases(corpus, vectors, split['roster'][part], heads[0]))
        if part == 'rank_fit':
            train = cases
        rows, audited = label(cases, heads, old, named if part == 'select' else {})
        fit_data[part] = rows
        details.extend(audited)
        receipts[part] = {'eligible_frames': len(cases), **counts(rows)}
        print(part, receipts[part], flush=True)
    atomic_json(folder / 'development-attribution.json', details)
    with atomic_binary(folder / 'training-address-outcomes.json.gz') as stream:
        stream.write(gzip.compress(json.dumps(fit_data, separators=(',', ':')).encode(), mtime=0))
    estimates, rankers = [], {}
    for weight in WEIGHTS:
        ranker = model.fit(fit_data['rank_fit'], heads[4].acquisition, old['selection']['read_floor'],
                           old['source_gate'], weight)
        rankers[weight] = ranker
        tuning = [dict(candidate_results(fit_data[part], ranker)) for part in ('gate_fit', 'select')]
        for floor in FLOORS:
            estimates.append({'weight': weight, 'floor': floor, 'gate_fit': tuning[0][floor], 'select': tuning[1][floor]})
    # Prefer settings that preserve state and source counts in both tuning folds.
    active = [r for r in estimates if r['gate_fit']['read_changes'] + r['select']['read_changes']]
    def preserves(r):
        return min(r[fold][m] for fold in ('gate_fit', 'select') for m in
                   ('additional_expected_state_hits', 'additional_expected_source_hits')) >= -1e-10

    feasible = [r for r in active if preserves(r)]
    best = max(feasible or active or estimates, key=lambda r: (
        min(r[s]['additional_expected_source_hits'] for s in ('gate_fit', 'select')),
        sum(r[s]['additional_expected_source_hits'] for s in ('gate_fit', 'select')),
        sum(r[s]['additional_expected_state_hits'] for s in ('gate_fit', 'select')), r['floor']))
    assets, state, gate, channel, probe, minimum = heads
    probe = replace(probe, acquisition=rankers[best['weight']])
    matched, trip = prior.previous_run.fit_trip(train, assets, state, channel, probe, minimum, best['floor'])
    with atomic_binary(folder / 'heads.joblib', replace=False) as stream:
        joblib.dump((matched, state, gate, channel, probe, minimum), stream, compress=3)
    atomic_json(folder / 'freeze.json', {'stage': 'realized_source_read_utility', 'previous': sha(ROOT / 'freeze.json'),
                'split': sha(prior.lineage.PREVIOUS / 'split.json'), 'heads': sha(folder / 'heads.joblib'),
                'training_outcomes': sha(folder / 'training-address-outcomes.json.gz'),
                'implementation': sha(model.__file__), 'runner': sha(__file__), 'decoder': sha(decode.__file__),
                'family': FAMILY, 'source_gate': old['source_gate'], 'state_gate': .02,
                'read_budget': 1, 'holdouts_used_to_choose': False, 'read_floor': best['floor'],
                'selection': best, 'options': estimates, 'training': receipts, 'trippy_gate': trip})
    print('Frozen target and tuning selection', best, flush=True)


def load_frozen(folder):
    lock = read_json(folder / 'freeze.json')
    expected = {'heads': folder / 'heads.joblib', 'implementation': model.__file__, 'runner': __file__,
                'decoder': decode.__file__, 'split': prior.lineage.PREVIOUS / 'split.json',
                'previous': ROOT / 'freeze.json'}
    if any(lock[k] != sha(p) for k, p in expected.items()):
        raise ValueError('The frozen utility policy or an input changed')
    return joblib.load(folder / 'heads.joblib'), lock


def read_pairs(folder, phase):
    return json.loads(gzip.decompress((folder / f'{phase}-paired.json.gz').read_bytes()))


def gain(rows, before):
    key = lambda row: (tuple(row['key']), row['copy_labels'])
    if list(map(key, rows)) != list(map(key, before)):
        raise ValueError('Expected the same paired state and source labels')
    clusters = [{'key': [(r['key'][0],)], 'endpoints': r['copy_labels']} for r in rows]
    outcomes = np.stack((prior.scorer.points(rows)[:, 0], prior.scorer.points(before)[:, 0]), axis=1)
    return prior.scorer.stats.comparisons(clusters, outcomes, {'metrics': ['state', 'copy_source'],
                                          'controls': ['previous_frozen_ranker']}, FAMILY + 2)


def score(args, corpus, vectors, split, parent):
    folder, phase = args.output, args.action
    heads, lock = load_frozen(folder)
    keys = split['roster']['confirm'] if phase == 'confirm' else parent['roster']['test']
    print('Scoring frozen policy', phase, len(keys), 'frames', flush=True)
    margin = lock['source_gate']
    rows = prior.previous_run.replay(confidence.run_cases(corpus, vectors, keys, heads[0]), *heads,
                                     lock['read_floor'], (margin,))[margin]
    raw = prior.scorer.score(rows, {'roster': {'test': keys}, 'family': FAMILY, 'bootstrap_draws': 500_000})
    raw.pop('factorial_prediction_change_frames')
    before = read_pairs(ROOT, phase)
    raw.update(prior.previous_run.summarize(rows), against_previous_ranker=gain(rows, before),
               address_changes=sum(a['address'] != tuple(b['address']) for a, b in zip(rows, before, strict=True)),
               freeze=sha(folder / 'freeze.json'))
    prior.dev.write_records(folder / f'{phase}-paired.json.gz', rows)
    atomic_json(folder / f'{phase}-scores.json', raw)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fit', 'confirm', 'outer'))
    for arg in ('archive', 'weights', 'cache', 'output'):
        p.add_argument('--' + arg, type=Path, required=True)
    args = p.parse_args()
    corpus, vectors, split, parent = inputs(args, outer=args.action == 'outer')
    if args.action == 'fit':
        fit(args, corpus, vectors, split)
    else:
        score(args, corpus, vectors, split, parent)


if __name__ == '__main__':
    main()
