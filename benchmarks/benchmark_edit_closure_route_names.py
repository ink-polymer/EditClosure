"""Evaluate independent slot spellings using the frozen development reads."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_route_resilience as old
from . import edit_closure_route_names as names
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_open_replan import materialize


def observed_score(plan, case, observed, sources):
    answer = plan.render(materialize(plan.world, case.field, observed))
    exact = int(all(a in b for a, b in zip(answer, case.reference, strict=True)))
    source = sum(a == b and b >= 0 for a, b in zip(names.public.source_signature(plan.world), sources, strict=True))
    return exact, source


def score(frame, receipt):
    sources, prefix, fields, branches = frame
    paid = tuple(receipt['read'])
    key = tuple(receipt['key'])
    if paid not in fields or paid[1] >= key[1] or prefix[-1][0] != key[1]:
        raise ValueError('Invalid development read receipt')
    request = names.route.normalized_route(prefix, key[1])
    addresses = names.route.witnesses(request, prefix, fields, paid, key[1])
    scores, before = np.zeros((len(names.ARMS), 2)), np.zeros(2)
    trace, clean = [], None
    if abs(sum(row.weight for row, *_ in branches) - 1.) > 1e-12:
        raise ValueError('The frozen read classes do not cover the observation distribution')
    for row, initial, evidence, proofs in branches:
        if row.field != paid or any(h not in fields or h == paid or h[1] >= key[1] for h in evidence):
            raise ValueError('A public route branch changed its read budget')
        control = old.baseline.replan(row, initial, prefix, evidence, proofs)
        before += names.public.values(row, control, sources)
        partition = list(names.cases(row, control, request, addresses, prefix))
        if abs(sum(case.weight for case, *_ in partition) - row.weight) > 1e-12:
            raise ValueError('The route decoder changed the observation distribution')
        for case, *plans in partition:
            for plan in plans:
                chosen = plan.world.plan
                if any(isinstance(h, tuple) and (h[1] >= key[1] or (h != b and h not in fields))
                       for h, b in zip(chosen, control.plan, strict=True)):
                    raise ValueError('A route update produced an unapproved address')
            local = np.array([p.score(case, sources) for p in plans])
            if abs(local[1, 0] - local[0, 0]) > 1e-12:
                raise ValueError('Alias projection alone changed five-slot accuracy')
            scores += local
            if any(p.world != control or p.renderings for p in plans):
                exact = np.zeros_like(local)
                observations = [(v, names.prior.paid.RATE / row.alphabet) for v in case.alternatives]
                if case.clean is not None:
                    observations.append((case.clean, 1. - names.prior.paid.RATE))
                for observation, weight in observations:
                    exact += weight * np.array([observed_score(p, case, observation, sources) for p in plans])
                np.testing.assert_allclose(local, exact, rtol=0., atol=1e-12)
                trace.append({'weight': case.weight, 'observations': len(observations),
                              'address': [control.plan, *(p.world.plan for p in plans)], 'aliases': [p.renderings for p in plans],
                              'clean': case.clean is not None, 'values': local.tolist()})
            if case.clean is not None:
                if clean is not None:
                    raise ValueError('Duplicate clean read')
                clean = [observed_score(p, case, case.clean, sources) for p in (AliasedWorld(control, ()), *plans)]
    if clean is None:
        raise ValueError('No clean read')
    np.testing.assert_allclose(before, receipt['baseline'], rtol=0., atol=1e-12)
    return {'key': key, 'section': receipt['section'], 'read': paid, 'endpoints': receipt['endpoints'],
            'parent': receipt['scores'][-1], 'baseline': before.tolist(), 'scores': scores.tolist(),
            'clean': clean, 'trace': trace}


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row['section']].append(row)
    family = len(groups) * len(names.ARMS) * 2 * 2
    results = {}
    for group, rows in groups.items():
        before, parent, scores = (np.asarray([r[k] for r in rows]) for k in ('baseline', 'parent', 'scores'))
        den = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        diffs = np.concatenate((scores - before[:, None, :], scores - parent[:, None, :]), axis=1)
        diffs[np.abs(diffs) < 1e-12] = 0.
        bounds = old.intervals(rows, diffs, family)
        clean = np.asarray([r['clean'] for r in rows])[:, :, 0]
        results[group] = {'frames': len(rows), 'endpoints': int(den[1]), 'baseline_percent': (100 * before.sum(axis=0) / den).tolist(),
                          'parent_percent': (100 * parent.sum(axis=0) / den).tolist(), 'arms': {}}
        for i, arm in enumerate(names.ARMS):
            row = {'percent': (100 * scores[:, i].sum(axis=0) / den).tolist(), 'against_baseline': bounds[:, i].T.tolist(),
                   'against_parent': bounds[:, len(names.ARMS) + i].T.tolist(),
                   'clean_state_repairs': int(np.sum(clean[:, i + 1] > clean[:, 0])),
                   'clean_state_regressions': int(np.sum(clean[:, i + 1] < clean[:, 0])),
                   'positive_dialogues': [len({r['key'][0] for r, x in zip(rows, d, strict=True) if x > 0}) for d in diffs[:, i].T],
                   'negative_dialogues': [len({r['key'][0] for r, x in zip(rows, d, strict=True) if x < 0}) for d in diffs[:, i].T]}
            results[group]['arms'][arm] = row
            print(group, arm, row, flush=True)
    return family, results


def run(paths):
    previous = json.loads(paths.development.read_bytes())
    if previous['capture'] != sha(paths.capture) or previous['implementation'] != sha(names.route.__file__):
        raise ValueError('The original development inputs or decoder changed')
    branches = joblib.load(paths.capture)['frames']
    rows = [score(branches.pop(tuple(receipt['key'])), receipt) for receipt in previous['records']]
    if branches or len(rows) != 356:
        raise ValueError('The new decoder changed the development roster')
    family, results = summarize(rows)
    n = sum(e['observations'] for r in rows for e in r['trace'])
    print('Verified', len(rows), 'frames,', n, 'enumerated observations,', family, 'adjusted comparisons.', flush=True)
    atomic_json(paths.output, {'stage': 'development', 'method': names.ARMS, 'capture': sha(paths.capture),
                               'parent': sha(paths.development), 'implementation': sha(names.__file__), 'source': sha(__file__),
                               'family': family, 'enumerated_observations': n, 'results': results, 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('capture', 'development', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
