"""Check value-preserving sources on the frozen five-slot development frames."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_venue_alias_decode as previous
from . import edit_closure_postread_source as candidate


route, trial, guard = previous.route, previous.trial, previous.guard
METHODS = ('legal_with_aliases', 'static_exact', 'postread_unique', 'postread_revise', 'single_peer_route', 'typed_peer_route')
COUNTS = ('labels', 'base_correct', 'missing_class', 'no_legal_class', 'no_grounded_closed_candidate', 'reachable')


def frame(view, row, expected, metadata, extractor, patterns, models, catalog):
    sources, prefix, fields, _ = view
    key, paid = tuple(row['key']), tuple(row['read'])
    lines = {t: trial.old.canonical(line) for t, _, line in prefix}
    request = row['selected']
    anchors = tuple(tuple(tuple(q) for q in slot) for slot in row['exact_anchors'])
    (_, venue_choices), _ = previous.decoder.addressed(prefix, fields, lines, extractor, models, catalog)
    lookup = candidate.witnesses(prefix, fields, lines, extractor)
    events = trial.events(view, key, extractor, patterns)
    start = trial.METHODS.index('offered_venue')
    plans = previous.prior.diagnostic.frozen.prior.prior.guarded_plans(events, metadata, start)
    score = trial.old.prior.current.upstream.previous.observed_score
    total, diagnostic = np.zeros((len(METHODS), 2)), np.zeros(len(COUNTS))
    fixes, losses = np.zeros((len(METHODS) - 1, 2)), np.zeros((len(METHODS) - 1, 2))
    clean, mass, trace = None, 0., []
    error_samples = {}
    domains = {d for d, _ in fields}
    for event, base in plans:
        if event.field != paid or paid[1] >= key[1]:
            raise ValueError('A branch changed the original paid field')
        joint = route.replan(event, base, request, anchors, lines, shared_write=True)
        protected = guard.conserve(event, base, joint)
        aliased = previous.prior.completion.apply(event, protected, venue_choices, lines, extractor.venue_counts, allow_unwitnessed=True)
        initial = previous.decoder.normalize(event, aliased, lines, catalog)
        revised, available = candidate.apply(event, initial, request, fields, lines, lookup, catalog, extractor.venue_counts)
        recovered = tuple(candidate.restore(event, initial, request, fields, lines, lookup, catalog, extractor.venue_counts,
                                            typed_peer=typed) for typed in (False, True))
        outcomes = (initial, *revised, *recovered)
        signatures = [route.public.source_signature(p.world) for p in outcomes]
        if any(a not in fields for p in outcomes for a in p.world.plan if isinstance(a, tuple) and a not in initial.world.plan):
            raise ValueError('The post-read source changed a legal address')
        points = np.asarray([score(p, event, event.response, sources) for p in outcomes])
        if np.any(points[1:4, 0] != points[0, 0]):
            raise ValueError('The post-read source policy changed a displayed slot value')
        change = points[1:] - points[0]
        total += event.weight * points
        fixes += event.weight * np.maximum(change, 0.)
        losses += event.weight * np.maximum(-change, 0.)
        mass += event.weight
        counts = np.zeros(len(COUNTS))
        for actual, original, source_choices in zip(sources, signatures[0], available, strict=True):
            if actual >= 0:
                counts[0] += 1
                if actual == original:
                    counts[1] += 1
                    continue
                counts[2] += int(original < 0)
                counts[3] += int(actual not in domains)
                counts[4] += int(actual in domains and actual not in source_choices)
                counts[5] += int(actual in source_choices)
        diagnostic += event.weight * counts
        if event.clean is not None:
            if clean is not None:
                raise ValueError('The original factual observation appeared twice')
            clean = points.tolist()
        if (event.clean is not None and counts[1] < counts[0]) or np.any(change):
            trace.append({'response': event.response, 'weight': event.weight, 'clean': event.clean is not None,
                          'sources': sources, 'signatures': signatures, 'available': [sorted(a) for a in available],
                          'plans': [p.world.plan for p in outcomes],
                          'values': [previous.prior.diagnostic.View.observed(p, event).output for p in outcomes]})
        for role, (actual, current) in enumerate(zip(sources, signatures[0], strict=True), 3):
            if actual < 0 or current == actual:
                continue
            signature = role, actual, current
            packed = error_samples.setdefault(signature, {'role': role, 'target_type': actual, 'selected_type': current,
                                                          'mass': 0., 'response': event.response,
                                                          'plan': initial.world.plan,
                                                          'output': previous.prior.diagnostic.View.observed(initial, event).output})
            packed['mass'] += event.weight
    if clean is None or clean[0] != expected['clean'][-1] or abs(mass - 1.) > 1e-12:
        raise ValueError('The factual or noisy response distribution changed')
    np.testing.assert_allclose(total[0], expected['scores'][-1], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(total[1:] - total[0], fixes - losses, atol=1e-12, rtol=0.)
    return {'key': key, 'read': paid, 'endpoints': row['endpoints'], 'scores': total.tolist(), 'diagnostic': diagnostic.tolist(),
            'clean': clean, 'fix': fixes.tolist(), 'loss': losses.tolist(), 'trace': trace, 'error_samples': list(error_samples.values())}


def summarize(groups):
    result = {}
    family = 2 * len(groups) * (len(METHODS) - 1)
    for name, rows in groups.items():
        values = np.asarray([r['scores'] for r in rows])
        increments = values[:, 1:] - values[:, :1]
        increments[np.abs(increments) < 1e-12] = 0.
        lows = previous.prior.intervals(rows, increments, family)
        details = dict(zip(COUNTS, np.sum([r['diagnostic'] for r in rows], axis=0).tolist(), strict=True))
        denom = [len(rows), sum(r['endpoints'] for r in rows)]
        out = {'accuracy': dict(zip(METHODS, (100. * values.sum(axis=0) / denom).tolist(), strict=True)),
               'copy_contrast_pp': dict(zip(METHODS[1:], lows[:, :, 1].T.tolist(), strict=True)),
               'state_contrast_pp': dict(zip(METHODS[1:], lows[:, :, 0].T.tolist(), strict=True)), 'diagnostic': details,
               'observation_losses': np.sum([r['loss'] for r in rows], axis=0).tolist(),
               'observation_repairs': np.sum([r['fix'] for r in rows], axis=0).tolist()}
        result[name] = out
        print(name, out, flush=True)
    return family, result


def run(paths):
    keys = ('development', 'act_dev', 'capture', 'parser', 'rankers', 'catalog')
    inputs = {k: sha(getattr(paths, k)) for k in keys}
    selected = json.loads(paths.development.read_bytes())
    act = json.loads(decompress(paths.act_dev.read_bytes()))
    if (selected['stage'] != 'development' or selected['source'] != sha(previous.__file__)
            or selected['implementation'] != sha(previous.decoder.__file__)
            or any(selected['inputs'][k] != inputs[k] for k in keys[1:])):
        raise ValueError('Expected the original text reader, fitted aliases, and development rows')
    parser, rankings = map(joblib.load, (paths.parser, paths.rankers))
    config = parser['routes']
    extractor = trial.prior.VenueEvidence(config['places'], config['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    views = joblib.load(paths.capture)['frames']
    catalog = json.loads(paths.catalog.read_bytes())['catalog']
    groups = {}
    for name, rows in act['records'].items():
        groups[name] = [frame(views.pop(tuple(a['key'])), a, b, name == 'metadata', extractor, patterns, rankings['models'], catalog)
                        for a, b in zip(rows, selected['records'][name], strict=True)]
    if views or {k: len(v) for k, v in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The original two development views changed')
    family, result = summarize(groups)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(candidate.__file__),
                               'inputs': inputs, 'family': family, 'methods': METHODS, 'summary': result, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('development', 'act_dev', 'capture', 'parser', 'rankers', 'catalog', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
