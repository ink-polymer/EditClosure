"""Replay closed transport decisions under the original five-slot one-read budget."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_address_grounding as prior
from . import edit_closure_transport_intent as intent
from .edit_closure_crosswoz import read_split
from .edit_closure_entities import NULLS, release_values
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import visible_prefix


choice, old = prior.choice, prior.old
METHODS = ('address_grounded', 'explicit_transit', 'station_query', 'confirmed_station', 'offered_venue', 'confirmed_switch')
INPUTS = ('baseline', 'capture', 'capture_manifest', 'parser', 'reference')
OLD_COLUMN = prior.METHODS.index('alias_guard')


def events(view, key, extractor, patterns):
    sources, prefix, fields, branches = view
    paid = branches[0][0].field
    turn = key[1]
    lines = {t: old.canonical(text) for t, _, text in prefix}
    if prefix[-1][0] != turn or paid not in fields or any(t >= turn or t not in lines for _, t in fields):
        raise ValueError('The original causal read window changed')
    request = choice.names.route.normalized_route(prefix, turn)
    linked = choice.names.route.witnesses(request, prefix, fields, paid, turn)
    accepted = choice.explicit_venues(prefix, fields, paid, lines)
    grounded = prior.fix.evidence(prefix, fields, extractor)
    name, _ = old.prior.consensus.proposals(prefix, paid, request, extractor.venue_counts, patterns)
    explicit = intent.analyze(prefix)
    station = intent.analyze(prefix, station_queries=True)
    confirmed = intent.analyze(prefix, station_queries=True, require_reply=True)
    offers = intent.announced_offers(prefix, fields)
    merged = {**offers, **grounded}
    switched = confirmed.switched
    if switched is not None and request is not None and switched[0] <= request[0]:
        switched = None
    for row, initial, evidence, proofs in branches:
        if row.field != paid:
            raise ValueError('The branch attempted a different historical read')
        start = old.prior.current.upstream.previous.old.baseline.replan(row, initial, prefix, evidence, proofs)
        for event, *plans in choice.cases(row, start, request, linked, prefix, fields, accepted, lines):
            guarded = old.spelling.correct(event, plans[-1], name, lines)
            base = prior.fix.correct(event, guarded, lines, grounded, request, grounded_venues=True)
            direct = intent.clear_public_trip(event, base, explicit)
            relaxed = intent.clear_public_trip(event, base, station)
            full = intent.clear_public_trip(event, base, confirmed)
            named = prior.fix.correct(event, full, lines, merged, request, grounded_venues=True)
            named = intent.fill_transit_venue(event, named, confirmed, merged, fields)
            recovered = intent.resume_taxi(event, named, switched, lines, fields)
            yield event, (base, direct, relaxed, full, named, recovered)


def frame(view, expected, extractor, patterns):
    sources, prefix, fields, branches = view
    evidence = intent.analyze(prefix)
    flags = intent.analyze(prefix, station_queries=True, require_reply=True)
    base = np.zeros((len(METHODS), 2))
    fix = np.zeros_like(base)
    loss = np.zeros_like(base)
    mass, trace, clean, visited = 0., [], None, set()
    probe = old.prior.current.upstream.previous.observed_score
    for event, plans in events((sources, prefix, fields, branches), expected['key'], extractor, patterns):
        if list(event.field) != expected['read'] or event.response in visited:
            raise ValueError('A response changed the original read interface')
        visited.add(event.response)
        answers = [p.render(materialize(p.world, event.field, event.response)) for p in plans]
        points = np.asarray([probe(p, event, event.response, sources) for p in plans])
        sources_by_method = [intent.address.names.public.source_signature(p.world) for p in plans]
        if any(a[:3] != answers[0][:3] for a in answers[1:4]) or answers[-1][:3] != answers[-2][:3]:
            raise ValueError('A routing-only intervention changed a venue')
        if sources_by_method[4] != sources_by_method[3]:
            raise ValueError('A venue-only intervention changed a COPY source')
        base += event.weight * points
        fix += event.weight * np.maximum(points - points[0], 0.)
        loss += event.weight * np.maximum(points[0] - points, 0.)
        mass += event.weight
        changed = any(a != answers[0] for a in answers[1:]) or any(s != sources_by_method[0] for s in sources_by_method[1:])
        if changed and (event.clean is not None or (points != points[0]).any()):
            trace.append({'response': event.response, 'weight': event.weight, 'clean': event.clean is not None,
                          'answers': answers, 'sources': sources_by_method, 'score': points.tolist()})
        if event.clean is not None:
            if clean is not None:
                raise ValueError('The clean response occurs more than once')
            clean = points.tolist()
    if clean is None or abs(mass - 1.) > 1e-12 or clean[0] != expected['clean'][OLD_COLUMN]:
        raise ValueError('The previous clean or weighted response space changed')
    np.testing.assert_allclose(base[0], expected['scores'][OLD_COLUMN], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(base - base[0], fix - loss, atol=1e-12, rtol=0.)
    return {'key': expected['key'], 'read': expected['read'], 'endpoints': expected['endpoints'], 'scores': base.tolist(), 'clean': clean,
            'fix': fix.tolist(), 'loss': loss.tolist(), 'trace': trace, 'explicit_transit': evidence.transit,
            'station_transit': flags.transit, 'confirmed_taxi': flags.explicit_taxi, 'switch': flags.switched}


def training(data, receipts):
    raw = {d['dialogue_id']: d for d in read_split(data, 'train')[0]}
    keys = [r['key'] for r in receipts]
    if len(keys) != len(set(keys)) or len(keys) != 1834:
        raise ValueError('The original training roster changed')
    rows, counts = [], Counter()
    for dialogue, stamp in keys:
        raw_dialogue = raw[dialogue]
        prefix = visible_prefix(raw_dialogue, stamp)
        relaxed = intent.analyze(prefix, station_queries=True)
        detected = intent.analyze(prefix, station_queries=True, require_reply=True)
        reference = release_values(next(t for t in raw_dialogue['turns'] if int(t['turn_id']) == stamp))
        active = any(names - NULLS for names in reference[3:])
        if relaxed.transit is not None and not relaxed.explicit_taxi:
            counts['station_relaxed_only'] += 1
            counts['station_relaxed_active'] += int(active)
        if detected.transit is not None or detected.switched is not None:
            fallback = detected.switched is not None and all(name in labels for name, labels in zip(detected.switched[1], reference[3:], strict=True))
            rows.append({'key': [dialogue, stamp], 'transit': detected.transit, 'taxi': detected.explicit_taxi,
                         'switch': detected.switched, 'reference_active': active, 'exact_switch': fallback})
            if detected.transit is not None and not detected.explicit_taxi:
                counts['transit_only'] += 1
                counts['transit_only_active'] += int(active)
            if detected.switched is not None:
                counts['switch'] += 1
                counts['exact_switch'] += int(fallback)
    return {'frames': len(keys), 'counts': dict(counts), 'rows': rows}


def run(paths):
    read = old.prior.current.upstream.upstream.read_json
    frozen, manifest = map(read, (paths.baseline, paths.capture_manifest))
    inputs = {name: sha(getattr(paths, name)) for name in INPUTS}
    if (frozen['stage'] != 'development' or frozen['source'] != sha(prior.__file__) or frozen['implementation'] != sha(prior.fix.__file__)
            or any(frozen['inputs'][name] != inputs[name] for name in ('capture', 'parser')) or manifest['capture'] != inputs['capture']):
        raise ValueError('Expected the same historical-address development ledger and branch inputs')
    parser = joblib.load(paths.parser)['routes']
    extractor = prior.VenueEvidence(parser['places'], parser['vocab'])
    patterns = old.prior.consensus.patterns(extractor.venue_counts)
    checks = training(paths.data, joblib.load(paths.reference)['rows']['train'])
    print('Train prefix witnesses', checks['counts'], flush=True)
    views = joblib.load(paths.capture)['frames']
    records = {g: [frame(views.pop(tuple(r['key'])), r, extractor, patterns) for r in rows]
               for g, rows in frozen['records'].items()}
    if views or {g: len(v) for g, v in records.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The original development roster moved')
    for g, rows in records.items():
        print(g, (100. * np.mean([np.asarray(r['scores'])[:, 0] for r in rows], axis=0)).tolist(),
              'clean fixes', [sum(r['clean'][i][0] > r['clean'][0][0] for r in rows) for i in range(len(METHODS))], flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(intent.__file__),
                               'inputs': inputs, 'methods': METHODS, 'train': checks, 'records': records})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
