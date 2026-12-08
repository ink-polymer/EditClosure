"""Replay public route controls on certified one-read development branches."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import edit_closure_grounded_alias_replan as baseline
from . import edit_closure_route_resilience as experiment
from .benchmark_edit_closure_alias_bindings import prior
from .edit_closure_open_replan import materialize
from .results.edit_closure_directed_endpoints_20261124.verify import intervals
from .results.edit_closure_joint_venues_20261125.verify import zero_mass


def score(key, frame, receipt):
    sources, prefix, fields, branches = frame
    turn = key[1]
    paid = tuple(receipt['read'])
    if paid not in fields or paid[1] >= turn or prefix[-1][0] != turn:
        raise ValueError('The replay changed the one-read receipt')
    old_request = prior.directed.witness.request(prior.route.taxi_prefix(prefix), turn)
    request = experiment.normalized_route(prefix, turn)
    addresses = experiment.witnesses(request, prefix, fields, paid, turn)
    before, after = np.zeros(2), np.zeros((len(experiment.ARMS), 2))
    weights = np.zeros(len(experiment.ARMS))
    clean = None
    edited = []
    if abs(sum(r.weight for r, *_ in branches) - 1.) > 1e-12:
        raise ValueError('Unaccounted response probability')
    for row, old, evidence, proofs in branches:
        if row.field != paid or any(h not in fields or h == paid or h[1] >= turn for h in evidence):
            raise ValueError('A branch used an unapproved address')
        control = baseline.replan(row, old, prefix, evidence, proofs)
        routes = tuple(experiment.replan(row, control, request, addresses, arm) for arm in experiment.ROUTE_ARMS)
        paired = routes[-1]
        source = experiment.infer_paid(row, paired, request, addresses, prefix)
        joint = experiment.infer_paid(row, paired, request, addresses, prefix, joint=True)
        cases = experiment.observation_classes(row, request[1]) if joint != source else ((row, False),)
        for case, protect in cases:
            plans = (*routes, source, joint, source if protect else joint)
            values = [experiment.public.values(case, w, sources) for w in (control, *plans)]
            if abs(values[1][0] - values[0][0]) > 1e-12:
                raise ValueError('A source-only edit changed five-slot accuracy')
            if abs(values[4][0] - values[3][0]) > 1e-12:
                raise ValueError('A consensus source edit changed five-slot accuracy')
            before += values[0]
            after += values[1:]
            changed = tuple(p is not control for p in plans)
            weights += case.weight * np.array(changed)
            if any(changed):
                plan = [prior.previous.post.bindings(case, w) for w in (control, *plans)]
                edited.append({'weight': case.weight, 'clean': case.clean is not None, 'bindings': plan,
                               'observed': case.response, 'protected': protect, 'scores': [x.tolist() for x in values]})
            if case.clean is not None:
                if clean is not None:
                    raise ValueError('Duplicate clean read')
                clean = {'source': [experiment.public.source_signature(w) for w in (control, *plans)],
                         'accuracy': [int(all(n in t for n, t in zip(materialize(w, paid, case.clean), case.reference, strict=True)))
                                      for w in (control, *plans)]}
    if clean is None:
        raise ValueError('Missing clean read')
    np.testing.assert_allclose(before, receipt['scores'][-1], rtol=0., atol=1e-12)
    return {'key': key, 'section': receipt['section'], 'read': paid, 'endpoints': receipt['endpoints'], 'target': sources,
            'baseline': before.tolist(), 'scores': after.tolist(), 'edited_mass': weights.tolist(), 'clean': clean,
            'original_request': old_request, 'request': request, 'witnesses': addresses, 'edited': edited}


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[r['section']].append(r)
    family = len(groups) * len(experiment.ARMS) * 2
    for group, rows in groups.items():
        den = np.array([len(rows), sum(r['endpoints'] for r in rows)])
        before = np.array([r['baseline'] for r in rows])
        after = np.array([r['scores'] for r in rows])
        deltas = after - before[:, None, :]
        bounds = intervals(rows, deltas, family)
        distinct = {prior.cross.source(r['key'][0]) for r in rows if r['request'] != r['original_request']}
        print(group, 'previous %', (100. * before.sum(axis=0) / den).tolist(),
              'normalized routes in original dialogues', len(distinct), 'both public ends', sum(all(r['witnesses']) for r in rows))
        for i, arm in enumerate(experiment.ARMS):
            good = [set(), set()]
            bad = [set(), set()]
            for r, delta in zip(rows, deltas[:, i], strict=True):
                for n, value in enumerate(delta):
                    target = good if value > 1e-12 else bad if value < -1e-12 else None
                    if target is not None:
                        target[n].add(prior.cross.source(r['key'][0]))
            states = Counter((r['clean']['accuracy'][0], r['clean']['accuracy'][i + 1]) for r in rows)
            clean_source = sum(sum(int(p == t) - int(q == t) for q, p, t in zip(r['clean']['source'][0], r['clean']['source'][i + 1], r['target'], strict=True) if t >= 0) for r in rows)
            print(arm, 'accuracy %', (100. * after[:, i].sum(axis=0) / den).tolist(), 'delta/lo/hi pp', bounds[:, i].T.tolist(),
                  'positive/negative original dialogues', list(map(len, good)), list(map(len, bad)),
                  'clean fixes/losses', states[0, 1], states[1, 0], 'clean source net', clean_source,
                  'copy zero-support', zero_mass(rows, deltas[:, i, 1], family))
    print('Verified', len(records), 'development frames and', family, 'adjusted comparisons.')


def run(paths):
    capture = joblib.load(paths.capture)
    if capture['ledger'] != sha(paths.decoded) or sha(paths.decoded) != sha(paths.frozen):
        raise ValueError('The capture failed to reproduce the frozen decoder')
    if capture['source'] != sha(paths.capture_source):
        raise ValueError('The capture implementation changed')
    current = json.loads(paths.baseline.read_bytes())
    if current['replayed'] != sha(paths.frozen) or current['implementation'] != sha(baseline.__file__):
        raise ValueError('The joint alias baseline changed')
    frames = capture['frames']
    records = []
    for receipt in current['records']:
        key = tuple(receipt['key'])
        records.append(score(key, frames.pop(key), receipt))
    if frames or len(records) != 356:
        raise ValueError('The captured roster differs from development')
    summarize(records)
    atomic_json(paths.output, {'arms': experiment.ARMS, 'baseline': sha(paths.baseline), 'capture': sha(paths.capture),
                               'frozen': sha(paths.frozen), 'implementation': sha(experiment.__file__), 'source': sha(__file__),
                               'records': records})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('capture', 'capture_source', 'decoded', 'frozen', 'baseline', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
