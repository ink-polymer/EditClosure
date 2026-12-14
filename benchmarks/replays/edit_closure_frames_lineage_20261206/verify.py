"""Recheck the frozen Frames witness inference and exact paired scores."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path

import joblib

from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha
from benchmarks import benchmark_edit_closure_frames as original
from benchmarks import benchmark_edit_closure_frames_confidence as earlier
from benchmarks import benchmark_edit_closure_frames_lineage as prior
from benchmarks import benchmark_edit_closure_frames_witness as run
from benchmarks import edit_closure_frames_confidence as decode
from benchmarks import edit_closure_frames_data as data
from benchmarks import edit_closure_frames_lineage as witness
from benchmarks import edit_closure_frames_model as models
from benchmarks import edit_closure_frames_native as native


def exact_check(rows, score):
    totals = defaultdict(lambda: [Fraction(0), Fraction(0)])
    denoms = (len(rows), sum(r['copy_labels'] for r in rows))
    for row in rows:
        n = row['alphabet']
        for m, (favored, uniform) in row['outcomes'].items():
            for j in range(2):
                totals[m][j] += Fraction(3*favored[j]*n+uniform[j], 4*n)
    for m in models.METHODS:
        for t, denom, value in zip(totals[m], denoms, score['scores_percent'][m], strict=True):
            assert math.isclose(float(100*t/denom), value, abs_tol=1e-10)
    for i, metric in enumerate(score['metric_order']):
        for arm, stats in score['candidate_vs_controls'][metric]['comparisons'].items():
            effect = 100*(totals['candidate'][i]-totals[arm][i])/denoms[i]
            assert math.isclose(float(effect), stats['delta_pp'], abs_tol=1e-10)


def exhaustive(case, row, fit, floor, margin):
    public, previous, turn = case
    assets, state, gate, model = fit
    read, grouping = native.read_log, decode.letter_groups
    calls = []

    def counted(history, address):
        calls.append(address)
        return read(history, address)

    native.read_log = counted
    decode.letter_groups = lambda alphabet, clean, signature: [{v} for v in sorted(alphabet | {clean})]
    try:
        result = witness.tally(public, previous, turn, assets, state, gate, model, floor, (margin,))[margin]
    finally:
        native.read_log, decode.letter_groups = read, grouping
    assert [tuple(row['address'])] == calls
    assert result['outcomes'] == row['outcomes']
    for key in ('accepted_response_mass', 'source_exposure'):
        assert all(math.isclose(a, b, abs_tol=1e-10) for a, b in zip(result[key], row[key], strict=True))
    return row['alphabet']


def inner_check(inputs, fit, floor, cutoff):
    assets, state, gate, channel = fit
    counts = Counter()
    for p, history, turn in inputs:
        q, _, _, conditions, evidence, _, locks = witness.compile_one(p, assets, state, channel, floor,
                                                                         with_trip=False)
        clean = native.read_log(history, q)
        _, plans, after = conditions(clean)
        old, offer, _ = plans[True]
        _, target = native.target(turn, p)
        native_fields = {(f['frame_id'], s): value for f in history for s, value in native.info(f['info']).items()}
        decision, accepted = witness.ref_decision(p, after, old[1], offer[1], channel, cutoff, evidence, True)
        counts['scored_links'] += sum(bool(y) for y in target)
        counts['wrong_locked_links'] += sum(bool(y) and y != f for y, f in zip(target, old[1], strict=True))
        for i, (label, link, f) in enumerate(zip(target, p.links, locks[True][1], strict=True)):
            possible = prior.discrimination(link, label, f, set(p.menu), native_fields)
            counts['wrong_links_with_direct_real_witness'] += bool(possible)
            counts['witness_actually_read'] += q in possible
            counts['direct_witness_raw_fixed_clean'] += q in possible and offer[1][i] == label
            counts['direct_witness_confidence_fixed_clean'] += q in possible and decision[i] == label
    return dict(counts)


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('archive', 'weights', 'cache'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    folder = artifact_path(__file__).parent
    freeze = data.intake.read(folder/'freeze.json')
    assert sha(folder/'heads.joblib') == freeze['heads']
    fit = joblib.load(folder/'heads.joblib')
    floor, margin = freeze['selection']['read_floor'], freeze['selection']['source_margin']
    notes = {}
    for phase in ('confirm', 'outer'):
        conv, vec, old, parent = earlier.load_inputs(args, outer=phase == 'outer')
        split = earlier.lock_split(old)
        keys = split['roster']['confirm'] if phase == 'confirm' else parent['roster']['test']
        path = folder/f'{phase}-scores.json'
        score = data.intake.read(path)
        rows = json.loads(gzip.decompress((folder/f'{phase}-paired.json.gz').read_bytes()))
        assert [r['key'] for r in rows] == keys
        for r in rows:
            d, t = r['key']
            menu = data.menu(conv[d]['turns'][t-1]['labels']['frames'])
            assert len(menu) == r['menu_size'] and tuple(r['address']) in menu
        exact_check(rows, score)
        verified = original.score(rows, {'roster': {'test': keys}, 'family': score['family'], 'bootstrap_draws': 500_000})
        assert all(score[k] == v for k, v in verified.items() if k in score)
        old_rows = json.loads(gzip.decompress((prior.PREVIOUS/f'{phase}-gated-paired.json.gz').read_bytes()))
        assert score['previous_frozen_model'] == run.comparison(rows, old_rows, 'preceding_confidence_pipeline')
        sample = {tuple(r['key']): r for r in rows[29::199]}
        responses = sum(exhaustive(case, sample[case[0].key], fit, floor, margin)
                        for case in earlier.run_cases(conv, vec, sample, fit[0]))
        notes[phase] = {'frames': len(rows), 'score': sha(path), 'audited_frames_one_read': len(sample),
                        'exhaustive_uniform_responses': responses}
        if phase == 'confirm':
            records = earlier.run_cases(conv, vec, split['roster']['select'], fit[0])
            notes['selection_diagnosis'] = inner_check(records, fit, floor, margin)
    atomic_json(folder/'verification.json', {'exact_point_estimates_and_bootstrap_reproduced': True, **notes})


if __name__ == '__main__':
    main()
