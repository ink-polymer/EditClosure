"""Verify the screen against the locked cohort and original metric receipts."""

from pathlib import Path
import sys

from benchmarks import benchmark_edit_closure_sgd_refit_screen as experiment
from experiments.io import sha


def verify(directory, historical, first, second):
    freeze = directory / 'freeze.json'
    roster_file = directory / 'roster.json'
    lock = experiment.read(freeze)
    roster = experiment.read(roster_file)
    result = experiment.read(directory / 'screen.json')
    assert result['historical_cohorts'] is True
    assert result['freeze'] == roster['freeze'] == sha(freeze)
    assert result['roster'] == sha(roster_file) and lock['model'] == sha(directory / 'fit.joblib')
    assert lock['sources'] == experiment.sources() and tuple(lock['baselines']) == experiment.BASELINES
    assert lock['fit_frames'] == [5629, 758] and lock['rate'] == .25 and lock['sample'] == experiment.SAMPLE
    assert lock['inputs']['cohorts'] == sha(historical) and lock['inputs']['first_roster'] == sha(first)
    assert lock['inputs']['second_roster'] == sha(second)
    records = experiment.read(historical)['records']
    used = [experiment.read(p)['roster'] for p in (first, second)]
    banned = {k for past in used for ids in past.values() for k in ids}
    assert roster['roster'] == experiment.pick_rosters(records, banned)
    assert tuple(result['records']) == tuple(result['results']) == tuple(roster['roster']) == tuple(experiment.legacy.COHORTS)
    passed = []
    for name, rows in result['records'].items():
        ids = set(roster['roster'][name])
        expected = {(r['dialogue'], r['service'], r['turn']): r for r in records[name] if r['dialogue'] in ids}
        assert {r['key'][0] for r in rows} == ids and not ids & banned
        for row in rows:
            old = expected.pop(tuple(row['key']))
            assert row['history'] == old['history'] and len(row['history']) >= 2
            assert set(row['choices']) == set(row['scores']) == set(experiment.METHODS)
            assert all(0 <= q < len(row['history']) for q in row['choices'].values())
            assert all(t <= row['key'][2] for _, t in row['history'])
            assert all(0. <= s <= 1. for s in row['scores'].values())
            assert row['choices']['archived_robust'] == old['selected']['replan']
            assert abs(row['scores']['archived_robust'] - old['expected']['replan']) < 1e-12
            assert row['choices']['global_pair_hurdle'] == row['choices']['frozen_pair_hurdle']
            assert row['choices']['global_expected'] == row['choices']['frozen_expected']
        assert not expected
        checked = experiment.compare(rows)
        assert checked == result['results'][name]
        passed.append(checked['pass'])
        print(name, checked['frames'], checked['dialogues'], 'passed' if checked['pass'] else 'failed', flush=True)
        for method, ci in checked['paired'].items():
            gain, lower, upper = (100. * value for value in (ci['delta'], *ci['interval']))
            print(method, 'pp', tuple(round(v, 6) for v in (gain, lower, upper)), 'wins/losses', ci['wins'], ci['losses'])
        banned.update(ids)
    assert result['pass'] == all(passed)
    print('Verified', 2 * len(experiment.BASELINES), 'adjusted comparisons and one chosen historical field per policy.')


if __name__ == '__main__':
    verify(*map(Path, sys.argv[1:]))
