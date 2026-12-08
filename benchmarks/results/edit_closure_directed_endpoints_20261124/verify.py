"""Verify read receipts and compare both metrics on the same conversations."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import joblib
import numpy as np

from benchmarks import benchmark_edit_closure_directed_endpoints as experiment
from benchmarks import benchmark_edit_closure_venue_crossfit as crossfit
from experiments.io import sha


def intervals(rows, differences, family):
    dialogues = defaultdict(lambda: np.zeros(2 + differences.shape[1] * 2))
    for row, matrix in zip(rows, differences, strict=True):
        dialogues[row['key'][0]] += np.r_[1., row['endpoints'], matrix.ravel()]
    units = np.array(list(dialogues.values()))
    rng = np.random.default_rng(19532)
    samples = []
    for _ in range(250):
        sampled = units[rng.integers(len(units), size=(2000, len(units)))].sum(axis=1)
        samples.append(sampled[:, 2:].reshape(len(sampled), -1, 2) / sampled[:, None, :2])
    ends = np.quantile(np.concatenate(samples), (.025 / family, 1. - .025 / family), axis=0)
    overall = units.sum(axis=0)
    return 100. * np.concatenate(((overall[2:].reshape(-1, 2) / overall[:2])[None, :, :], ends), axis=0)


def verify(current, base, strong, fields):
    reads = {r['key']: r for r in fields['rows']['val']}
    controls = {tuple(r['key']): r for r in base['records']}
    score = {tuple(r['key']): r for r in strong['records']}
    assert len(reads) == len(controls) == len(score) == len(current['records']) == 356
    assert tuple(current['arms']) == experiment.ARMS
    sections = defaultdict(list)
    outcomes = defaultdict(list)
    for r in current['records']:
        key = tuple(r['key'])
        read, old, fitted = reads.pop(key), controls.pop(key), score.pop(key)
        assert all(r[n] == old[n] == fitted[n] for n in ('key', 'section', 'read', 'original', 'endpoints'))
        paid = read['fields'][read['controls']['frozen']]
        assert tuple(r['read']) == paid and paid[1] < key[1]
        assert r['paired'] == old['links'] and r['clean_errors'][:2] == old['clean_slot_errors'][3:]
        for link in r['directed']:
            if link is not None:
                address, _ = link
                assert tuple(address) in read['fields'] and tuple(address) != paid and address[1] < key[1]
        value = np.asarray(r['values'])
        assert np.all(value <= np.asarray(r['opportunity']) + 1e-12)
        parent = np.array(old['original']) + old['changes'][2:]
        np.testing.assert_allclose(value[:2], parent, atol=1e-12, rtol=0.)
        stronger = parent.copy()
        stronger[:, 0] += np.array(fitted['out_of_fold'])[:, 0]
        contrasts = []
        for i, v in enumerate(value[2:]):
            p = i % 2
            contrasts.extend((v - parent[p], v - stronger[p], v - np.array(r['original'])))
        sections[r['section']].append(r)
        outcomes[r['section']].append(contrasts)
    assert not (reads or controls or score)
    assert {key: len(val) for key, val in sections.items()} == {'ordinary': 218, 'metadata': 138}
    family = len(sections) * (len(experiment.ARMS) - 2) * 3 * 2
    for section, rows in sections.items():
        matrix = np.array([r['values'] for r in rows])
        oracle = np.array([r['opportunity'] for r in rows])
        clean = np.sum(np.array([r['clean_errors'] for r in rows]), axis=2) == 0
        denominator = np.array([len(rows), sum(r['endpoints'] for r in rows)])
        count = np.sum([[x is not None for x in r['directed']] for r in rows], axis=0)
        print(section, 'directed pickup/dropoff links', count.tolist())
        result = intervals(rows, np.array(outcomes[section]), family)
        for i, arm in enumerate(experiment.ARMS[2:], 2):
            p = (i - 2) % 2
            print(section, arm, 'accuracy percent', (100. * matrix[:, i].sum(axis=0) / denominator).tolist(),
                  'clean fixes/breaks', int(np.sum(clean[:, i] & ~clean[:, p])), int(np.sum(clean[:, p] & ~clean[:, i])),
                  'oracle opportunity pp', (100. * (oracle[:, i] - matrix[:, p]).sum(axis=0) / denominator).tolist())
            for j, name in enumerate(('paired', 'folded_venue', 'frozen')):
                print(section, arm, '/', name, result[:, (i - 2) * 3 + j, :].T.tolist())
    print('Matched 356 one-read frames, with', family, 'adjusted comparisons over 500000 draws.')


if __name__ == '__main__':
    current, baseline, stronger, reference = map(Path, sys.argv[1:])
    data = json.loads(current.read_bytes())
    signed = json.loads(stronger.read_bytes())
    assert signed['reference'] == sha(reference) and signed['implementation'] == sha(crossfit.__file__)
    assert data['baseline'] == sha(baseline) and data['reference'] == sha(reference)
    assert data['implementation'] == sha(experiment.__file__)
    verify(data, json.loads(baseline.read_bytes()), signed, joblib.load(reference))
