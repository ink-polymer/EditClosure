"""Verify venue controls, single-read addresses, and paired development gains."""

from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import sys

import joblib
import numpy as np

from benchmarks import benchmark_edit_closure_joint_venues as experiment
from benchmarks.results.edit_closure_directed_endpoints_20261124.verify import intervals
from experiments.io import sha


def zero_mass(rows, delta, family):
    paired = defaultdict(float)
    for row, gain in zip(rows, delta, strict=True):
        paired[experiment.prior.cross.source(row['key'][0])] += gain
    if min(paired.values()) < -1e-12:
        return None
    n = len(paired)
    k = sum(1 for v in paired.values() if v > 1e-12)
    mass = Fraction(n - k, n) ** n
    threshold = Fraction(1, 40 * family)
    needed = next(i for i in range(n + 1) if Fraction(n - i, n) ** n < threshold)
    return {'positive': k, 'dialogues': n, 'mass': float(mass), 'needed': needed}


def verify(output, baseline, training, reference):
    if not __debug__:
        raise ValueError('Run verification with assertions enabled')
    report, old = map(lambda f: json.loads(f.read_bytes()), (output, baseline))
    assert (report['baseline'], report['training'], report['reference']) == tuple(map(sha, (baseline, training, reference)))
    assert report['implementation'] == sha(experiment.__file__) and report['relation'] == sha(experiment.relations.__file__)
    assert tuple(report['arms']) == experiment.ARMS and tuple(map(tuple, report['settings'])) == experiment.SETTINGS
    assert all(report[k] == old[k] for k in ('training_frames', 'training_names', 'training_positive'))
    counts = report['counts']
    assert counts['eligible'] == sum(counts['eligible_by_label'].values())
    assert counts['eligible_positive'] == counts['eligible'] - counts['eligible_by_label']['0'] <= counts['total_positive']
    saved = {tuple(r['key']): r for r in old['records']}
    by_source = saved.copy()
    receipts = {r['key']: r for r in joblib.load(reference)['rows']['val']}
    cohorts = defaultdict(list)
    for row in report['records']:
        key = tuple(row['key'])
        control, receipt = saved.pop(key), receipts.pop(key)
        assert all(row[k] == control[k] for k in ('key', 'section', 'read', 'endpoints'))
        assert tuple(row['read']) == receipt['fields'][receipt['controls']['frozen']] and row['read'][1] < key[1]
        assert row['baseline'] == control['scores'][-1] and row['clean'][0] == control['clean'][-1]
        assert all(counts[1] == row['clean'][0][1] for counts in row['clean'])
        assert len(row['clean']) == len(experiment.ARMS) + 1 and len(row['relative']) == len(experiment.ARMS)
        np.testing.assert_allclose(np.array(row['scores'])[:, 1], row['baseline'][1], rtol=0., atol=1e-12)
        assert np.all(np.asarray(row['scores']) <= np.asarray(row['oracle']) + 1e-12)
        def chosen(name):
            return row['relative'][experiment.ARMS.index(name)]

        assert chosen('static_only') == chosen('learned_0.5')
        for raw, named, unique in zip(chosen('ordinal_0.65'), chosen('named_anchor'), chosen('unambiguous_anchor'), strict=True):
            assert named is None or named == raw
            assert unique is None or unique == named
        cohorts[row['section']].append(row)
    assert not (saved or receipts) and {k: len(v) for k, v in cohorts.items()} == {'ordinary': 218, 'metadata': 138}

    family = (len(experiment.ARMS) + 1) * len(cohorts) * 2
    all_sources = [set() for _ in experiment.ARMS]
    combined_sources = set()
    for group, rows in cohorts.items():
        before = np.array([r['baseline'] for r in rows])
        after = np.array([r['scores'] for r in rows])
        den = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        gains = after - before[:, None, :]
        ancestor = [by_source[tuple(r['key'])] for r in rows]
        combined = after[:, -1, :] - np.asarray([r['baseline'] for r in ancestor])
        bounds = intervals(rows, np.concatenate((gains, combined[:, None, :]), axis=1), family)
        clean = np.sum([r['clean'] for r in rows], axis=2) == 0
        combined_sources.update(experiment.prior.cross.source(row['key'][0])
                                for row, old, exact in zip(rows, ancestor, clean[:, -1], strict=True)
                                if exact and any(old['clean'][0]))
        ceiling = np.array([r['oracle'] for r in rows]) - before
        print(group, 'frames', len(rows), 'baseline %', (100. * before.sum(axis=0) / den).tolist(),
              'best tried arm per response pp', (100. * ceiling.sum(axis=0) / den).tolist(),
              'relative labels', sum(y > 0 for r in rows for y in r['labels']))
        for i, arm in enumerate(experiment.ARMS):
            events = [0, 0, 0]
            won, lost = clean[:, i+1] & ~clean[:, 0], clean[:, 0] & ~clean[:, i+1]
            winners = {experiment.prior.cross.source(row['key'][0]) for row, fixed in zip(rows, won, strict=True) if fixed}
            all_sources[i].update(winners)
            for row in rows:
                for j, item in enumerate(row['relative'][i]):
                    if item:
                        assert item[0] == row['key'][1]
                        identifier = experiment.prior.relation_id({item[1]}, j)
                        assert identifier > 0
                        gold = row['labels'][j]
                        events = [events[0] + 1, events[1] + (gold > 0), events[2] + (gold == identifier)]
            print(arm, 'accuracy %', (100. * after[:, i].sum(axis=0) / den).tolist(), 'paired pp [delta,lo,hi]',
                  bounds[:, i].T.tolist(), 'proposed/event/id', events,
                  'clean fixes/losses', int(won.sum()), int(lost.sum()), 'original sources fixed', len(winners))
        print('unambiguous_anchor versus pre-name control, paired pp [delta,lo,hi]', bounds[:, -1].T.tolist())
        print('Zero-gain bootstrap mass versus names alone and pre-name control',
              zero_mass(rows, gains[:, -1, 0], family), zero_mass(rows, combined[:, 0], family))
    print('Distinct corrected original dialogue sources across both groups', dict(zip(experiment.ARMS, map(len, all_sources), strict=True)))
    print('Combined clean fixes across distinct original dialogues', len(combined_sources))
    print('Verified', sum(map(len, cohorts.values())), 'original reads and', family, 'adjusted comparisons.')


if __name__ == '__main__':
    verify(*map(Path, sys.argv[1:]))
