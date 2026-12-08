"""Rebuild the matched one-read ablation and locate unsafe binding changes."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json

import joblib
import numpy as np

from benchmarks import benchmark_edit_closure_trippy as original
from benchmarks.edit_closure_entities import canonical
from experiments.io import atomic_json, sha


BASE = original.paper.BASE
PREVIOUS = BASE/'edit_closure_trippy_same_read_20261126/dev-shared'


def read(path):
    return json.loads(path.read_bytes())


def models(args):
    args.artifact = BASE/'edit_closure_complete_20261124'
    for name, path in original.paper.ARTIFACTS.items():
        setattr(args, name, BASE/path)
    fit_names = ('reader', 'spans', 'prior', 'open_model', 'guard', 'venues')
    lock = read(PREVIOUS/'freeze.json')
    if (lock['source'] != sha(original.__file__) or lock['trippy'] != sha(original.trippy.__file__)
            or lock['heads'] != sha(PREVIOUS/'heads.joblib') or lock['frozen_selector'] != sha(args.artifact/'frozen.joblib')
            or lock['read_budget'] != 1 or lock['rate'] != original.join.RATE or not lock['common_start']
            or lock['inputs'] != {name: sha(getattr(args, name)) for name in fit_names}):
        raise ValueError('The original one-read control inputs changed')
    fitted = (*original.join.expanded.models(args.artifact), *(joblib.load(getattr(args, name)) for name in fit_names))
    if lock['mpnet'] != fitted[0]['weight_sha']:
        raise ValueError('The frozen MPNet changed')
    return fitted, joblib.load(PREVIOUS/'heads.joblib')


def forecasts(row, heads):
    value, source = heads[:2]
    x = np.concatenate(row.features)
    prediction = np.clip(value.predict(x), .01, .99)
    provenance = np.clip(source.predict(x), 0., 1.)
    scores = np.log(prediction)+.2*provenance*x[:, 6]
    cuts = np.cumsum([len(pool) for pool in row.pools])[:-1]
    return np.split(scores, cuts), np.split(prediction, cuts), np.split(provenance, cuts)


def output(row, chosen):
    return tuple(original.trippy.Option('binding', atom, name, atom == row.field and name == row.response)
                 for atom, name in (p[i] for p, i in zip(row.pools, chosen, strict=True)))


def actual(output, response):
    return tuple(response if choice.observed else choice.value for choice in output)


def transitions(row, first, second):
    counts = Counter()
    for response, weight in [*((v, original.join.RATE/row.alphabet) for v in row.alternatives),
                             *(([(row.clean, 1.-original.join.RATE)] if row.clean is not None else []))]:
        old, new = actual(first, response), actual(second, response)
        was = [v in names for v, names in zip(old, row.reference, strict=True)]
        now = [v in names for v, names in zip(new, row.reference, strict=True)]
        if all(was) and not all(now):
            counts['lost_state'] += weight
            for i, good in enumerate(now):
                if not good:
                    counts[f'lost_slot_{i}'] += weight
        if all(now) and not all(was):
            counts['fixed_state'] += weight
        for i, (a, b) in enumerate(zip(old, new, strict=True)):
            if a != b:
                counts[f'value_changed_{i}'] += weight
    return counts


def inspect(example, heads, old):
    summary, clean, scored, details = Counter(), Counter(), {}, []
    for row in example.frame.scenarios:
        scores, correctness, provenance = forecasts(row, heads)
        arms = original.combine(row.pools, scores)
        fixed, free = ('fixed_plan', 'closed_replan')
        a, b = output(row, arms[fixed]), output(row, arms[free])
        for arm in (fixed, free):
            weighted, _ = original.metrics(row, output(row, arms[arm]), example.sources)
            scored.setdefault(arm, np.zeros(2))[:] += weighted
        effects = transitions(row, a, b)
        summary.update(effects)
        if row.clean is not None:
            for arm, values in ((fixed, a), (free, b)):
                _, factual = original.metrics(row, values, example.sources)
                clean[arm] = factual[0]
        if not effects['lost_state'] and not effects['fixed_state']:
            continue
        selected = []
        for s, (i, j) in enumerate(zip(arms[fixed], arms[free], strict=True)):
            if i != j:
                xa, xb = row.features[s][[i, j]]
                selected.append({'slot': s, 'old': row.pools[s][i], 'new': row.pools[s][j],
                                 'estimated_value_probability': [correctness[s][i], correctness[s][j]],
                                 'estimated_source_probability': [provenance[s][i], provenance[s][j]],
                                 'span_score': [xa[21], xb[21]], 'posterior_mass': [xa[18], xb[18]],
                                 'gain': scores[s][j]-scores[s][i]})
        details.append({'clean_response': row.clean, 'response_class': row.response, 'weight': row.weight,
                        'effects': dict(effects), 'changed_bindings': selected, 'expected_values': [sorted(v) for v in row.reference]})
    for arm, totals in scored.items():
        np.testing.assert_allclose(totals, old['expected'][arm], atol=1e-12, rtol=0.)
    if abs(summary['fixed_state']-summary['lost_state']-scored['closed_replan'][0]+scored['fixed_plan'][0]) > 1e-12:
        raise ValueError('Per-response repair and loss counts disagree with the frame scores')
    return {'key': example.frame.key, 'read': old['read'], 'user': canonical(example.turn.user),
            'system': canonical(example.turn.system), 'read_clean': dict(clean), 'effects': dict(summary), 'events': details}


def run(args):
    fitted, heads = models(args)
    previous = read(PREVIOUS/'development.json')
    old = {tuple(r['key']): r for rows in previous['records'].values() for r in rows}
    groups = {name: [] for name in previous['records']}
    for example in original.examples(args, fitted, 'val'):
        groups[example.frame.section].append(inspect(example, heads, old.pop(example.frame.key)))
    if old or {k: len(r) for k, r in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('Unexpected development roster')
    summary = {}
    for name, rows in groups.items():
        counts = Counter()
        for row in rows:
            counts.update(row['effects'])
        summary[name] = dict(counts)
        print(name, summary[name], flush=True)
    atomic_json(args.output, {'source': sha(__file__), 'parent': sha(PREVIOUS/'development.json'),
                              'stage': 'development_diagnostic', 'summary': summary, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
