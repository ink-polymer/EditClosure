"""Diagnose acquisition errors and benchmark a one-read witness ranker."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames as scorer
from . import benchmark_edit_closure_frames_challenger as previous_run
from . import benchmark_edit_closure_frames_confidence as confidence
from . import benchmark_edit_closure_frames_dev as dev
from . import benchmark_edit_closure_frames_lineage as lineage
from . import edit_closure_frames_challenger as previous
from . import edit_closure_frames_data as data
from . import edit_closure_frames_native as native
from . import edit_closure_frames_read_rank as acquire


ROOT = data.RESULTS/'edit_closure_frames_challenger_20261206/unfiltered'
FAMILY = 476
READ_FLOORS = (.018, .03, .055, .09, .14, .22, .34)


def load_prior():
    f = data.intake.read(ROOT/'freeze.json')
    if sha(ROOT/'heads.joblib') != f['heads']:
        raise ValueError('The frozen confirming-challenger model changed')
    return joblib.load(ROOT/'heads.joblib'), f


def history_values(rows):
    return {(f['frame_id'], s): value for f in rows for s, value in native.info(f['info']).items()}


def inspect(rows, heads, freeze, ranker=None, active_floor=None):
    assets, state, _, channel, original, minimum = heads
    probe = original if ranker is None else ranker
    floor = freeze['policy']['read_value_floor'] if active_floor is None else active_floor
    found = []
    for public, history, turn in rows:
        fallback, _, locked, pending = previous.before(public, assets, state, channel, minimum, include_disputed=True)
        read, _, _ = previous.select(fallback, pending, probe, floor)
        actual = history_values(history)
        truth = native.target(turn, public)[1]
        incumbent = locked[True][1]
        options = list(zip(pending, previous.gains(original, pending), strict=True))
        if ranker is None or not options:
            order = [c.match_probability*g for c, g in options]
        else:
            order = ranker.acquisition.scores(pending, [g for _, g in options])
        for i, (link, gold, old) in enumerate(zip(public.links, truth, incumbent, strict=True)):
            oracle = lineage.discrimination(link, gold, old, set(public.menu), actual)
            if not oracle:
                continue
            choices = [(a, float(g), float(score)) for (a, g), score in zip(options, order, strict=True)
                       if a.link == i and a.frame == gold and a.address in oracle]
            if choices:
                a, gain, estimate = max(choices, key=lambda x: x[2])
                rank = 1+len({c.address for c, s in zip(pending, order, strict=True) if s > estimate})
                classification = 'bought' if read in oracle and read[0] == gold else (
                    'below_read_floor' if estimate <= floor else 'outranked_or_retained_fallback')
                detail = {'true_address': a.address, 'old_prior_alternative': float(a.features['prior_alternative']),
                          'old_prior_incumbent': float(a.features['prior_incumbent']), 'estimated_report_match': a.match_probability,
                          'gate_gain_if_report_matches': gain, 'acquisition_score': estimate, 'strictly_higher_rank_addresses': rank-1}
            else:
                classification = 'not_in_nomination_pool'
                detail = {}
            found.append({'key': public.key, 'reference_index': i, 'historical_candidates': len(public.frames),
                          'classification': classification, 'paid': read, 'read_incumbent': read in oracle and read[0] == old,
                          **detail})
    return {'cases': found, 'count': len(found), 'by_classification': dict(Counter(x['classification'] for x in found)),
            'scope': 'Development-only oracle uses native labels and both earlier actual values to identify the contrast.'}


def oracle_reads(cases, heads):
    assets, ranker, _, channel, _, minimum = heads
    results = {}
    for public, past, turn in cases:
        _, _, locks, _ = previous.before(public, assets, ranker, channel, minimum, include_disputed=True)
        refs = native.target(turn, public)[1]
        counts = Counter()
        all_fields = history_values(past)
        for link, target, incumbent in zip(public.links, refs, locks[True][1], strict=True):
            for addr in lineage.discrimination(link, target, incumbent, set(public.menu), all_fields):
                if addr[0] == target:
                    counts[addr] += 1
        results[public.key] = dict(counts)
    return results


def estimate_gain(records, before):
    if [(tuple(r['key']), r['copy_labels']) for r in records] != [
            (tuple(r['key']), r['copy_labels']) for r in before]:
        raise ValueError('The paired archived score requires unchanged native evaluation units')
    groups = [{'key': [(r['key'][0],)], 'endpoints': r['copy_labels']} for r in records]
    x = np.stack((scorer.points(records)[:, 0], scorer.points(before)[:, 0]), axis=1)
    return scorer.stats.comparisons(groups, x, {'metrics': ['state', 'copy_source'],
                                                'controls': ['previous_frozen_ranker']}, FAMILY+2)


def fit_ranker(args, corpus, vectors, split):
    heads, old = load_prior()
    assets, state, gate, channel, probe, minimum = heads
    source_margin = old['policy']['source_margin']
    if source_margin < .25:
        raise ValueError('This experiment must not relax the previous source gate')
    subsets = {s: list(confidence.run_cases(corpus, vectors, split['roster'][s], assets))
               for s in ('rank_fit', 'gate_fit', 'select')}
    ranker, receipt = acquire.fit(acquire.training_rows(subsets['rank_fit'], heads),
                                  acquire.training_rows(subsets['gate_fit'], heads),
                                  old['policy']['read_value_floor'])
    print('Trained the strictly discriminating read selector:', receipt, flush=True)
    old_oracle = oracle_reads(subsets['select'], heads)
    probe = replace(probe, acquisition=ranker)
    choices = {}
    for floor in READ_FLOORS:
        scored = previous_run.replay(subsets['select'], assets, state, gate, channel, probe, minimum,
                                     floor, (source_margin,))[source_margin]
        points = confidence.point_table(scored)
        against_locked = np.asarray(points['candidate'])-points['fixed_plan']
        compared = np.asarray(points['candidate'])-np.maximum(points['fixed_plan'], points['rules_on_independent'])
        bought = sum(old_oracle[tuple(r['key'])].get(tuple(r['address']), 0) for r in scored)
        choices[floor] = {'read_floor': floor, 'source_margin': source_margin, 'bought_true_witnesses': bought,
                          'vs_locked': against_locked.tolist(), 'vs_best_control': compared.tolist(),
                          'points': points, **previous_run.summarize(scored)}
        print(f'Development read floor {floor:g}: bought {bought} strict witnesses; '
              f'vs locked {against_locked.tolist()} pp', flush=True)
    eligible = [x for x in choices.values() if min(x['vs_locked']) >= -1e-10]
    best = max(eligible or list(choices.values()),
               key=lambda x: (x['bought_true_witnesses'], min(x['vs_best_control']),
                              sum(x['vs_best_control']), x['read_floor']))
    result = inspect(subsets['select'], heads, old, probe, best['read_floor'])
    atomic_json(args.output/'five-errors-after.json', result)
    matched, trip = previous_run.fit_trip(subsets['rank_fit'], assets, state, channel, probe,
                                         minimum, best['read_floor'])
    with atomic_binary(args.output/'heads.joblib', replace=False) as stream:
        joblib.dump((matched, state, gate, channel, probe, minimum), stream, compress=3)
    atomic_json(args.output/'freeze.json', {'stage': 'strict_confirming_address_ranker_frozen',
                'previous': sha(ROOT/'freeze.json'), 'split': sha(lineage.PREVIOUS/'split.json'),
                'heads': sha(args.output/'heads.joblib'), 'implementation': sha(acquire.__file__),
                'runner': sha(__file__), 'decoder': sha(previous.__file__), 'family': FAMILY,
                'state_gate_unchanged': True, 'source_gate': source_margin, 'read_budget': 1,
                'old_holdout_used_to_choose': False, 'internal_confirmation_used_to_choose': False,
                'training': receipt, 'gate_fit': trip, 'selection': best, 'candidates': choices})
    print('Frozen ranking policy:', best, 'strict development diagnoses:', result['by_classification'], flush=True)


def final_score(args, corpus, vectors, split, parent):
    folder = args.output
    freeze = data.intake.read(folder/'freeze.json')
    if (freeze['heads'] != sha(folder/'heads.joblib') or freeze['implementation'] != sha(acquire.__file__)
            or freeze['runner'] != sha(__file__) or freeze['decoder'] != sha(previous.__file__)
            or freeze['split'] != sha(lineage.PREVIOUS/'split.json')):
        raise ValueError('The selected ranking policy changed before replay')
    assets, state, gate, channel, probe, minimum = joblib.load(folder/'heads.joblib')
    phase = args.action
    keys = split['roster']['confirm'] if phase == 'confirm' else parent['roster']['test']
    policy = freeze['selection']
    threshold = policy['source_margin']
    print('Frozen challenger rank comparison', phase, len(keys), 'frames', flush=True)
    rows = previous_run.replay(confidence.run_cases(corpus, vectors, keys, assets), assets, state, gate,
                               channel, probe, minimum, policy['read_floor'], (threshold,))[threshold]
    result = scorer.score(rows, {'roster': {'test': keys}, 'family': FAMILY, 'bootstrap_draws': 500_000})
    result.pop('factorial_prediction_change_frames')
    raw = json.loads(gzip.decompress((ROOT/f'{phase}-paired.json.gz').read_bytes()))
    result.update({**previous_run.summarize(rows), 'against_previous_ranker': estimate_gain(rows, raw),
                   'address_changes': sum(tuple(a['address']) != tuple(b['address']) for a, b in zip(rows, raw, strict=True)),
                   'freeze': sha(folder/'freeze.json')})
    dev.write_records(folder/f'{phase}-paired.json.gz', rows)
    atomic_json(folder/f'{phase}-scores.json', result)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('action', nargs='?', default='audit', choices=('audit', 'fit', 'confirm', 'outer'))
    for name in ('archive', 'weights', 'cache', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    args = p.parse_args()
    corpus, vectors, old, parent = confidence.load_inputs(args, outer=args.action == 'outer')
    split = confidence.lock_split(old)
    if split != data.intake.read(lineage.PREVIOUS/'split.json'):
        raise ValueError('The internal training selection split changed')
    if args.action == 'audit':
        heads, lock = load_prior()
        report = inspect(confidence.run_cases(corpus, vectors, split['roster']['select'], heads[0]), heads, lock)
        atomic_json(args.output/'five-errors-before.json', report)
        print(report, flush=True)
    elif args.action == 'fit':
        fit_ranker(args, corpus, vectors, split)
    else:
        final_score(args, corpus, vectors, split, parent)


if __name__ == '__main__':
    main()
