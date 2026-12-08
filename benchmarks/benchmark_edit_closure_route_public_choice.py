"""Measure exact one-read coverage of closed public choices on the development roster."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_route_observation_guard as upstream
from . import edit_closure_route_public_choice as choice
from .edit_closure_entities import canonical


METHODS = ('prior', *choice.ARMS)


def score(view, expected):
    sources, prefix, fields, branches = view
    key = tuple(expected['key'])
    paid = tuple(expected['read'])
    if paid not in fields or paid[1] >= key[1] or prefix[-1][0] != key[1] or sum(s >= 0 for s in sources) != expected['endpoints']:
        raise ValueError('Invalid development read receipt')
    lines = {t: canonical(text) for t, _, text in prefix}
    request = choice.names.route.normalized_route(prefix, key[1])
    witnesses = choice.names.route.witnesses(request, prefix, fields, paid, key[1])
    accepted = choice.explicit_venues(prefix, fields, paid, lines)
    scores = np.zeros((len(METHODS), 2))
    best, changed = np.zeros(2), np.zeros(len(METHODS))
    clean = None
    altered = 0
    probe = upstream.previous.observed_score
    for row, initial, evidence, proofs in branches:
        if row.field != paid or any(h not in fields or h == paid or h[1] >= key[1] for h in evidence):
            raise ValueError('An observation used unapproved information')
        base = upstream.previous.old.baseline.replan(row, initial, prefix, evidence, proofs)
        events = list(choice.cases(row, base, request, witnesses, prefix, fields, accepted, lines))
        if abs(sum(ev.weight for ev, *_ in events) - row.weight) > 1e-12:
            raise ValueError('A new public choice changed the sampling distribution')
        for ev, *plans in events:
            changed_plans = np.array([other != plans[0] for other in plans])
            if changed_plans.any():
                altered += 1
                for plan in plans[1:]:
                    if any(isinstance(a, tuple) and (a[1] >= key[1] or (a != o and a not in fields))
                           for a, o in zip(plan.world.plan, plans[0].world.plan, strict=True)):
                        raise ValueError('A public choice introduced an unapproved address')
            values = np.asarray([probe(p, ev, ev.response, sources) for p in plans])
            scores += ev.weight * values
            best += ev.weight * values.max(axis=0)
            changed += ev.weight * changed_plans
            if values[1, 1] != values[0, 1]:
                raise ValueError('Venue-only recovery changed a route source')
            if values[-1, 1] < values[0, 1]:
                raise ValueError('The source-preserving rule lost a matched COPY source')
            if ev.clean is not None:
                if clean is not None:
                    raise ValueError('Duplicate clean observation')
                clean = values.tolist()
    if clean is None:
        raise ValueError('Missing clean response')
    np.testing.assert_allclose(scores[0], expected['scores'][-1], rtol=0., atol=1e-12)
    if clean[0] != expected['clean'][-1]:
        raise ValueError(f'Frozen clean result changed at {key}')
    return {'key': key, 'read': paid, 'section': expected['section'], 'endpoints': expected['endpoints'],
            'scores': scores.tolist(), 'oracle': best.tolist(), 'changed_mass': changed.tolist(), 'changed_observations': altered,
            'explicit_choices': accepted, 'clean': clean}


def summarize(groups):
    family = len(groups) * len(choice.ARMS) * 2
    report = {}
    for group, rows in groups.items():
        value = np.asarray([x['scores'] for x in rows])
        delta = value[:, 1:, :] - value[:, :1, :]
        delta[np.abs(delta) < 1e-12] = 0.
        denominator = np.asarray((len(rows), sum(x['endpoints'] for x in rows)))
        bands = upstream.previous.old.intervals(rows, delta, family)
        clean = np.asarray([r['clean'] for r in rows])[:, :, 0]
        report[group] = {'frames': len(rows), 'endpoints': int(denominator[1]),
                         'prior_percent': (100 * value[:, 0].sum(axis=0) / denominator).tolist(),
                         'oracle_percent': (100 * np.asarray([r['oracle'] for r in rows]).sum(axis=0) / denominator).tolist(),
                         'results': {}}
        for i, name in enumerate(choice.ARMS, 1):
            result = {'percent': (100 * value[:, i].sum(axis=0) / denominator).tolist(),
                      'delta_lo_hi_pp': bands[:, i - 1].T.tolist(),
                      'clean_fixes': [r['key'] for r, hit in zip(rows, clean[:, i] > clean[:, 0], strict=True) if hit],
                      'clean_regressions': [r['key'] for r, hit in zip(rows, clean[:, i] < clean[:, 0], strict=True) if hit]}
            report[group]['results'][name] = result
            print(group, name, result, flush=True)
    return family, report


def run(paths):
    frozen = upstream.upstream.read_json(paths.previous)
    freeze = upstream.upstream.read_json(paths.freeze)
    base = upstream.upstream.read_json(paths.base)
    if (freeze['development'] != sha(paths.previous) or base['capture'] != sha(paths.capture)
            or freeze['inputs']['development'] != sha(paths.base)
            or frozen['stage'] != 'development' or freeze['source'] != sha(upstream.__file__)
            or freeze['implementation'] != sha(choice.previous.__file__)):
        raise ValueError('Expected the pinned one-read development artifacts')
    views = joblib.load(paths.capture)['frames']
    groups = defaultdict(list)
    for group, rows in frozen['records'].items():
        for expected in rows:
            row = score(views.pop(tuple(expected['key'])), expected)
            if row['section'] != group:
                raise ValueError('Frame moved to another analysis group')
            groups[group].append(row)
    if views or sum(len(r) for r in groups.values()) != 356:
        raise ValueError('The original development roster changed')
    family, report = summarize(groups)
    atomic_json(paths.output, {'stage': 'development', 'methods': METHODS, 'family': family,
                 'source': sha(__file__), 'implementation': sha(choice.__file__), 'parent': sha(paths.previous),
                 'results': report, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for file in ('previous', 'freeze', 'base', 'capture', 'output'):
        cli.add_argument('--' + file, type=Path, required=True)
    run(cli.parse_args())
