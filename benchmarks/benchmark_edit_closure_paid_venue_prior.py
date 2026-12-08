"""Compare paid venue candidates using the original aliased development replay."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_route_residual as diagnostic
from . import edit_closure_paid_venue_prior as candidate
from . import edit_closure_public_venue_completion as completion
from .results.edit_closure_directed_endpoints_20261124.verify import intervals


route, trial, guard = diagnostic.route, diagnostic.trial, diagnostic.guard
METHODS = ('alias_conservation', 'address_local', 'address_and_prior', 'paid_completion', 'typed_completion')


def frame(view, row, signed, metadata, extractor, patterns, models):
    sources, prefix, fields, _ = view
    key, paid = tuple(row['key']), tuple(row['read'])
    lines = {t: trial.old.canonical(line) for t, _, line in prefix}
    names = candidate.proposals(prefix, fields, paid, extractor, models)
    choices = completion.proposals(prefix, fields, lines, extractor, models)
    request = row['selected']
    anchors = tuple(tuple(tuple(q) for q in slot) for slot in row['exact_anchors'])
    events = trial.events(view, key, extractor, patterns)
    plans = diagnostic.frozen.prior.prior.guarded_plans(events, metadata, trial.METHODS.index('offered_venue'))
    score = trial.old.prior.current.upstream.previous.observed_score
    total = np.zeros((len(METHODS), 2))
    edits = np.zeros((len(METHODS) - 1, 3))
    clean, mass, trace = None, 0., []
    for event, base in plans:
        if event.field != paid or paid[1] >= key[1]:
            raise ValueError(f'The original paid read changed at {key}')
        joint = route.replan(event, base, request, anchors, lines, shared_write=True)
        fitted = guard.conserve(event, base, joint)
        local = tuple(candidate.apply(event, fitted, name, lines) for name in names)
        wider = tuple(completion.apply(event, fitted, choices, lines, extractor.venue_counts, allow_unwitnessed=b)
                      for b in (False, True))
        proposals = (fitted, *local, *wider)
        if any(p.world.plan != fitted.world.plan for p in local):
            raise ValueError(f'Paid value repair changed a source address at {key}')
        for plan in wider:
            if (route.public.source_signature(plan.world) != route.public.source_signature(fitted.world)
                    or any(q not in fields for q in plan.world.plan if isinstance(q, tuple) and q not in fitted.world.plan)):
                raise ValueError(f'Typed completion lost a COPY category or legal address at {key}')
        values = np.array([score(p, event, event.response, sources) for p in proposals])
        if np.any(values[:, 1] != values[0, 1]):
            raise ValueError(f'Paid value repair changed COPY accuracy at {key}')
        changes = np.array([p != fitted for p in proposals[1:]])
        total += event.weight * values
        mass += event.weight
        edits += event.weight * np.column_stack((changes, values[1:, 0] > values[0, 0], values[1:, 0] < values[0, 0]))
        if event.clean is not None:
            if clean is not None:
                raise ValueError(f'Duplicate factual response at {key}')
            clean = values.tolist()
        if changes.any() and (event.clean is not None or (values[:, 0] != values[0, 0]).any()):
            trace.append({'response': event.response, 'weight': event.weight, 'clean': event.clean is not None,
                          'values': [diagnostic.View.observed(p, event).output for p in proposals], 'scores': values.tolist()})
    if clean is None or clean[0] != signed['clean'][2] or abs(mass - 1.) > 1e-12:
        raise ValueError(f'The original read distribution changed at {key}')
    np.testing.assert_allclose(total[0], signed['scores'][2], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(total[1:, 0] - total[0, 0], edits[:, 1] - edits[:, 2], atol=1e-12, rtol=0.)
    return {'key': key, 'read': paid, 'endpoints': row['endpoints'], 'candidates': names, 'completion': choices, 'scores': total.tolist(),
            'clean': clean, 'changed_fixed_lost': edits.tolist(), 'trace': trace}


def summarize(groups):
    family = 2 * len(groups) * (len(METHODS) - 1)
    results = {}
    for group, rows in groups.items():
        scores = np.asarray([r['scores'] for r in rows])
        differences = scores[:, 1:] - scores[:, :1]
        differences[np.abs(differences) < 1e-12] = 0.
        denom = [len(rows), sum(r['endpoints'] for r in rows)]
        edits = np.array([r['changed_fixed_lost'] for r in rows])
        totals = (100. * scores.sum(axis=0) / denom).tolist()
        bounds = intervals(rows, differences, family).transpose(1, 2, 0).tolist()
        results[group] = {'percent': dict(zip(METHODS, totals, strict=True)),
                          'contrast': dict(zip(METHODS[1:], bounds, strict=True)),
                          'changed_fixed_lost': edits.sum(axis=0).tolist()}
        print(group, results[group], flush=True)
    return family, results


def run(paths):
    parent = json.loads(decompress(paths.act_dev.read_bytes()))
    signed, audit = (json.loads(p.read_bytes()) for p in (paths.alias_dev, paths.audit))
    inputs = {k: sha(getattr(paths, k)) for k in ('act_dev', 'alias_dev', 'capture', 'parser', 'rankers', 'audit')}
    if (audit['stage'] != 'development_diagnostic' or audit['source'] != sha(diagnostic.__file__)
            or any(audit['inputs'][k] != inputs[k] for k in ('act_dev', 'alias_dev', 'capture', 'parser'))
            or signed['implementation'] != sha(guard.__file__)):
        raise ValueError('Expected the audited development input and unchanged decoder')
    views = joblib.load(paths.capture)['frames']
    parser, ranked = map(joblib.load, (paths.parser, paths.rankers))
    if ranked['receipt']['checkpoint'] != parser['weight_sha']:
        raise ValueError('The venue rankers were trained with a different text checkpoint')
    model = parser['routes']
    extractor = trial.prior.VenueEvidence(model['places'], model['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    groups = {g: [frame(views.pop(tuple(r['key'])), r, a, g == 'metadata', extractor, patterns, ranked['models'])
                  for r, a in zip(rows, signed['records'][g], strict=True)] for g, rows in parent['records'].items()}
    if views or {g: len(rows) for g, rows in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The original development roster changed')
    family, results = summarize(groups)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(candidate.__file__),
                 'completion': sha(completion.__file__),
                 'inputs': inputs, 'methods': METHODS, 'family': family, 'results': results, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('act_dev', 'alias_dev', 'capture', 'parser', 'rankers', 'audit', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
