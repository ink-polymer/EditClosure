"""Rebuild native English one-read ledgers to test public route fragments."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_native_directional as base
from . import edit_closure_bound_venue_copy as bound
from . import edit_closure_route_fragment as repair
from .edit_closure_open_replan import materialize, opening


METHODS = ('alias_venue', 'explicit_route', 'acknowledged_fragment')
PRIOR = Path(__file__).resolve().parent/'results/edit_closure_native_directional_20261125'


def frame(view, act, before, receipt, metadata, models):
    sources, prefix, fields, _ = view
    k, paid = tuple(act['key']), tuple(act['read'])
    assert k == tuple(before['key']) and paid == tuple(before['read']) and paid[1] < k[1]
    extractor, patterns, rankers, catalog = models
    screen, trial, route = base.screen, base.trial, base.route
    lines = {t: trial.old.canonical(s) for t, _, s in prefix}
    request = act['selected']
    anchors = tuple(tuple(tuple(q) for q in group) for group in act['exact_anchors'])
    (_, choices), _ = screen.previous.decoder.addressed(prefix, fields, lines, extractor, rankers, catalog)
    witnesses = screen.candidate.witnesses(prefix, fields, lines, extractor)
    fragment = repair.detect(prefix, fields, lines, extractor)
    explicit = fragment if fragment and not fragment.inferred else None
    events = trial.events(view, k, extractor, patterns)
    seq = screen.previous.prior.diagnostic.frozen.prior.prior.guarded_plans(
        events, metadata, trial.METHODS.index('offered_venue'))
    tally = trial.old.prior.current.upstream.previous.observed_score
    total, repairs, losses = np.zeros((3, 2)), np.zeros((2, 2)), np.zeros((2, 2))
    clean, mass, trace, typed = None, 0., [], np.zeros(2)
    for event, initial in seq:
        assert event.field == paid and paid in fields
        joint = route.replan(event, initial, request, anchors, lines, shared_write=True)
        protected = screen.guard.conserve(event, initial, joint)
        aliased = screen.previous.prior.completion.apply(event, protected, choices, lines, extractor.venue_counts,
                                                         allow_unwitnessed=True)
        normalized = screen.previous.decoder.normalize(event, aliased, lines, catalog)
        incumbent = screen.candidate.restore(event, normalized, request, fields, lines, witnesses, catalog,
                                             extractor.venue_counts, typed_peer=True)
        alias = bound.apply(event, incumbent, request, fields, lines, aliases=True)
        plans = (alias, *(repair.apply(event, alias, r, lines, catalog) for r in (explicit, fragment)))
        states = [p.render(materialize(p.world, paid, event.response)) for p in plans]
        assert all(v[:3] == states[0][:3] for v in states)
        assert all(a in fields and a[1] < k[1] for p in plans[1:] for a in p.world.plan
                   if isinstance(a, tuple) and a not in alias.world.plan)
        assert all(opening(p.world) in (None, paid) for p in plans)
        types = tuple(route.public.source_signature(p.world) for p in plans)
        assert all(a < 0 or a == b for t in types[1:] for a, b in zip(types[0], t, strict=True))
        points = np.asarray([tally(p, event, event.response, sources) for p in plans])
        change = points[1:]-points[0]
        assert np.all(change[:, 1] >= 0.)
        total += event.weight*points
        typed += event.weight*np.asarray(tally(incumbent, event, event.response, sources))
        repairs += event.weight*np.maximum(change, 0.)
        losses += event.weight*np.maximum(-change, 0.)
        mass += event.weight
        if event.clean is not None:
            assert clean is None
            clean = points.tolist()
        if event.weight > 0 and (len(set(types)) > 1 or len(set(states)) > 1):
            trace.append({'weight': event.weight, 'clean': event.clean is not None, 'response': event.response,
                          'sources': sources, 'types': types, 'values': states, 'scores': points.tolist(),
                          'plans': [p.world.plan for p in plans]})
    assert tuple(receipt['key']) == k and tuple(receipt['read']) == paid
    assert clean is not None and clean[0] == receipt['clean'][-1] and abs(mass-1) < 1e-12
    np.testing.assert_allclose(typed, before['scores'][-1], rtol=0., atol=1e-12)
    np.testing.assert_allclose(total[0], receipt['scores'][-1], rtol=0., atol=1e-12)
    np.testing.assert_allclose(total[1:]-total[0], repairs-losses, rtol=0., atol=1e-12)
    route_evidence = None if fragment is None else {
        'stamp': fragment.stamp, 'inferred': fragment.inferred,
        'names': [fragment.origin.surface, fragment.destination.surface],
        'addresses': [fragment.origin.addresses, fragment.destination.addresses]}
    return {'key': k, 'read': paid, 'endpoints': before['endpoints'], 'scores': total.tolist(),
            'clean': clean, 'fix': repairs.tolist(), 'loss': losses.tolist(), 'trace': trace,
            'route': route_evidence, 'original': typed.tolist()}


def report(groups, historical):
    controls = (METHODS[0], 'typed_peer_route', *base.prior.CONTROLS) if historical else (METHODS[0],)
    family = 2*len(groups)*len(controls)*2
    output = {}
    for name, rows in groups.items():
        counts = len(rows), sum(r['endpoints'] for r in rows)
        scores = np.asarray([r['scores'] for r in rows])
        baseline = scores[:, 0:1]
        if historical:
            baseline = np.stack((scores[:, 0], np.asarray([r['original'] for r in rows]),
                                 *(np.asarray([r['controls'][k] for r in rows]) for k in controls[2:])), axis=1)
        delta = (scores[:, 1:, None, :]-baseline[:, None, :, :]).reshape(len(rows), -1, 2)
        delta[np.abs(delta) < 1e-12] = 0.
        limits = base.parent.screen.prior.intervals(rows, delta, family).transpose(1, 2, 0).reshape(2, len(controls), 2, 3)
        summary = {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'endpoints': counts[1],
                   'accuracy': dict(zip(METHODS, (100.*scores.sum(axis=0)/counts).tolist(), strict=True)),
                   'controls': dict(zip(controls, (100.*baseline.sum(axis=0)/counts).tolist(), strict=True)),
                   'paired_pp': {m: dict(zip(controls, v.tolist(), strict=True))
                                 for m, v in zip(METHODS[1:], limits, strict=True)},
                   'fix': np.asarray([r['fix'] for r in rows]).sum(axis=0).tolist(),
                   'loss': np.asarray([r['loss'] for r in rows]).sum(axis=0).tolist(),
                   'recognized': [sum(r['route'] is not None and r['route']['inferred'] == mode
                                      for r in rows) for mode in (False, True)]}
        print(name, summary['accuracy'], 'fix/loss', summary['fix'], summary['loss'],
              'recognized', summary['recognized'], flush=True)
        output[name] = summary
    return family, output


def run(paths):
    old_path = base.artifacts(paths)
    read = base.parent.rebuild.upstream.read_json
    old = read(old_path)
    receipts = {k: sha(getattr(paths, k)) for k in base.prior.ARTIFACTS}
    assert old['inputs'] == receipts and old['source'] == sha(base.prior.__file__)
    assert old['parser'] == sha(paths.artifact/'parser.joblib')
    parser = joblib.load(paths.artifact/'parser.joblib')['routes']
    extractor = base.trial.prior.VenueEvidence(parser['places'], parser['vocab'])
    patterns = base.trial.old.prior.consensus.patterns(extractor.venue_counts)
    models = extractor, patterns, joblib.load(paths.venues)['models'], read(paths.catalog)['catalog']
    dev = read(paths.candidate_dev)
    assert dev['inputs']['capture'] == sha(paths.capture)
    venue_dev_path = PRIOR/'venue-dev/development.json'
    venue_dev = read(venue_dev_path)['records']
    views = joblib.load(paths.capture)['frames']
    acts = json.loads(decompress(paths.act_dev.read_bytes()))['records']
    development = {g: [frame(views.pop(tuple(a['key'])), a, b, c, g == 'metadata', models)
                       for a, b, c in zip(rows, dev['records'][g], venue_dev[g], strict=True)]
                   for g, rows in acts.items()}
    assert not views and {k: len(v) for k, v in development.items()} == {'ordinary': 218, 'metadata': 138}
    count, summary = report(development, False)
    paths.output.mkdir()
    development_path = paths.output/'development.json'
    atomic_json(development_path, {'source': sha(__file__), 'family': count, 'records': development, 'summary': summary})
    # Deployment retains the original policy unless both dev groups pass the existing gate.
    candidate = next((m for m in METHODS[1:] if all(
        s['paired_pp'][m][METHODS[0]][1][1] > 0. for s in summary.values())), METHODS[0])
    print('Locked', candidate if candidate != METHODS[0] else 'typed_peer_route',
          'before historical evidence', flush=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'implementation': sha(repair.__file__), 'prior': sha(old_path),
                         'inputs': receipts, 'read_budget': 1, 'noise': .25, 'mode': candidate if candidate != METHODS[0] else 'typed_peer_route',
                         'venue_dev': sha(venue_dev_path),
                         'stage': 'historical_diagnostic', 'development': sha(development_path)})
    if paths.development_only:
        return
    previous, labels = read(old_path.with_name('historical.json')), read(paths.archive)
    assert previous['freeze'] == sha(old_path)
    venue_path = PRIOR/'venue-replay/historical.json'
    venue = {tuple(r['key']): r for rows in read(venue_path)['records'].values() for r in rows}
    tagged = json.loads(decompress(paths.act_history.read_bytes()))['records']
    records = {tuple(a['key']): (g == 'metadata_taxi', a) for g, rows in tagged.items() for a in rows}

    def scorer(view, before):
        metadata, a = records.pop(tuple(before['key']))
        result = frame(view, a, before, venue.pop(tuple(before['key'])), metadata, models)
        result['controls'] = before['controls']
        assert set(result['controls']) == set(base.prior.CONTROLS)
        return result

    historical = base.parent.rebuild.scored_cohorts(paths, previous, labels, scorer)
    assert not records and not venue
    count, summary = report(historical, True)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze), 'family': count,
                                                'venue_history': sha(venue_path), 'records': historical, 'summary': summary})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for option in ('data', 'past', 'weights', 'features', 'cache', 'output'):
        cli.add_argument('--'+option, type=Path, required=True)
    cli.add_argument('--development-only', action='store_true')
    run(cli.parse_args())
