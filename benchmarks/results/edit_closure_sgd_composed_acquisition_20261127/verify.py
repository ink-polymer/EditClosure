"""Check the all-address replay from serialized tables, training lock and original noise traces."""

from argparse import ArgumentParser
from fractions import Fraction
from gzip import GzipFile
import json
from pathlib import Path

import numpy as np

from benchmarks.edit_closure_fresh_dialogue_scores import SgdFrame
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_composed_acquisition_20261127 import replay
from experiments.io import atomic_json, sha


def load(path):
    with GzipFile(path) as stream:
        return [json.loads(line) for line in stream]


def verify_run(root):
    root = root.resolve()
    read = replay.AUDIT.read
    freeze_path = root/'freeze.json'
    train_path, dev_path = (root/f'{part}.jsonl.gz' for part in ('training', 'development'))
    lock, summary = (read(path) for path in (freeze_path, root/'summary.json'))
    if (lock['source'], lock['training'], summary['freeze'], summary['development'], lock['read_budget'], lock['margin']) != (
            sha(replay.__file__), sha(train_path), sha(freeze_path), sha(dev_path), 1, replay.MARGIN):
        raise ValueError('An experiment source, data or read-budget fingerprint differs')
    train, dev = load(train_path), load(dev_path)
    indexes = [replay.indexed(rows) for rows in (train, dev)]
    if indexes[0].keys() & indexes[1].keys() or [len(i) for i in indexes] != [5629, 758]:
        raise ValueError('A frame overlaps training and development or is missing')
    split = read(replay.AUDIT.INPUTS['calibrated'])
    retained = [(r['choices'].copy(), r['allowed']) for r in train]
    for r in train:
        del r['choices'], r['allowed']
    fit = replay.fit(train, split)
    if any(fit[k] != lock[k] for k in fit) or retained != [(r['choices'], r['allowed']) for r in train]:
        raise ValueError('The acquisition policy is not reproducible from training alone')

    with GzipFile(replay.OLD_NOISE/'records.json.gz') as stream:
        old = replay.indexed(json.load(stream)['records'])
    seeded = expected = tables = probes = 0
    values_by_frame = {}
    for r in (*train, *dev):
        probes += r['mask_probe']
        key = tuple(r['key'])
        spatial = r['history']
        if len(spatial) != len(set(map(tuple, spatial))) or any(stamp > key[2] for _, stamp in spatial):
            raise ValueError('The replay included a duplicate or future address')
        for original, composed, y, old_rate, new_rate in zip(r['original'], r['composed'], r['observed'],
                                                             r['prior_payoff'], r['payoff'], strict=True):
            if len(original) != len(composed) or not 0 <= y < len(composed):
                raise ValueError('A decoder changes its response alphabet')
            for table, rate in ((original, old_rate), (composed, new_rate)):
                if not all(0 <= i < r['state_count'] for i in table):
                    raise ValueError('A response emitted a state outside the closed grid')
                hits = [int(t == r['target']) for t in table]
                truth = [hits[y], float(Fraction(sum(hits), len(hits))), hits[(y+1) % len(hits)]]
                if rate != truth:
                    raise ValueError('A per-address score disagrees with its terminal states')
            tables += 1
        if key not in old:
            continue
        archive = old.pop(key)
        if spatial != archive['menu'] or [p+2 for p in r['observed']] != archive['clean_responses']:
            raise ValueError('The score used different factual history')
        decisions, allowed = replay.choices(r, lock['weight'])
        decisions[replay.LOCKED] = r['incumbent'] if lock['mode'] == replay.BASE else decisions[lock['mode']]
        if decisions != r['choices'] or allowed != r['allowed']:
            raise ValueError('A development decision disagrees with the frozen rule')
        domain = archive['domains']
        states = state_grid(tuple(map(len, domain)))
        if states[r['target']].tolist() != archive['state']:
            raise ValueError('The target state ID changed')
        fields = dict(zip(map(tuple, spatial), archive['clean_responses'], strict=True))
        frame = SgdFrame(tuple(archive['state']), tuple(map(tuple, domain)), fields)
        plans = [replay.previous.arm(states, spatial, q, np.asarray(table), domain)
                 for q, table in enumerate(r['composed'])]
        for arm, idx in r['anchors'].items():
            if plans[idx] != archive['fixed']['combined' if arm == replay.BASE else arm]:
                raise ValueError('A frozen control changed its exact response-indexed plan')
        by_scenario = {}
        for name, (rate, kind) in replay.noise.SCENARIOS.items():
            alternative = []
            for q, plan in enumerate(plans):
                result = replay.noise.arm_score(frame, key, plan, 'fixed', rate, kind)
                alternative.append(result['expected'])
                expected += 1
                seeded += len(result['seeds'])
                for arm, idx in r['anchors'].items():
                    if idx == q:
                        before = archive['scenarios'][name]['combined' if arm == replay.BASE else arm]
                        if any(result[k] != before[k] for k in ('seeds', 'changed')) or abs(result['expected']-before['expected']) > replay.EPS:
                            raise ValueError('A seeded same-decoder control diverged')
            np.testing.assert_allclose(alternative, replay.expect(np.asarray(r['payoff']), name), rtol=0., atol=replay.EPS)
            preserve = [p for q, p in enumerate(alternative) if r['payoff'][q][0] >= r['payoff'][r['incumbent']][0]]
            by_scenario[name] = {**{m: alternative[q] for m, q in {**r['anchors'], **decisions}.items()},
                                 **dict(zip(replay.ORACLES, [max(alternative), max(preserve)], strict=True))}
        values_by_frame[key] = by_scenario
    if old or probes != 6:
        raise ValueError('A masked-prefix probe or prior development frame is missing')

    known = set(split['seen_services'])
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in known], 'unseen': [r for r in dev if r['key'][1] not in known]}
    for name, rows in groups.items():
        for scenario, scores in summary['groups'][name]['scenarios'].items():
            for method, pct in scores['accuracy_pct'].items():
                averaged = 100*np.mean([values_by_frame[tuple(row['key'])][scenario][method] for row in rows])
                np.testing.assert_allclose(averaged, pct, rtol=0., atol=replay.EPS)
    return {'source': sha(__file__), 'summary': sha(root/'summary.json'), 'frames': [len(train), len(dev)], 'tables': tables,
            'expected_development_scores': expected, 'seeded_development_predictions': seeded, 'masked_probes': probes,
            'independent_score_check': 'passed'}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = verify_run(args.run)
    atomic_json(args.out, result)
    print(result)
