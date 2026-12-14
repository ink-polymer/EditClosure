"""Compare pair binding on the frozen English five-slot read and response menu."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import benchmark_edit_closure_route_fragment as old
from benchmarks import edit_closure_route_pair_binding as rule
from benchmarks.edit_closure_route_display import project
from experiments.io import atomic_json, sha


prior, screen, trial, route = old.base.prior, old.base.screen, old.base.trial, old.base.route
BASE = 'route_fragment_display'
MODES = ('source_pair_only', 'restore_pair', 'public_paid_source', 'public_paid_pair')
ARCHIVE = artifact_path(__file__).parents[1]/'edit_closure_route_fragment_20261125'


def frame(view, act, receipt, metadata, models):
    sources, prefix, fields, _ = view
    key, paid = tuple(act['key']), tuple(act['read'])
    assert key == tuple(receipt['key']) and paid == tuple(receipt['read']) and paid in fields
    assert all(stamp < key[1] for _, stamp in fields)
    extractor, patterns, ranks, catalog = models
    lines = {t: trial.old.canonical(s) for t, _, s in prefix}
    request = act['selected']
    anchors = tuple(tuple(tuple(q) for q in variants) for variants in act['exact_anchors'])
    (_, options), _ = screen.previous.decoder.addressed(prefix, fields, lines, extractor, ranks, catalog)
    witnesses = screen.candidate.witnesses(prefix, fields, lines, extractor)
    explicit = rule.evidence(prefix, fields, lines, extractor)
    fragment = old.repair.detect(prefix, fields, lines, extractor)
    _, offers = old.repair.proven_venues(prefix, fields, lines, extractor) if explicit is not None else ({}, {})
    sequence = screen.previous.prior.diagnostic.frozen.prior.prior.guarded_plans(
        trial.events(view, key, extractor, patterns), metadata, trial.METHODS.index('offered_venue'))
    scores, recorded = np.zeros((len(MODES)+1, 2)), np.zeros(2)
    repairs, losses, errors = np.zeros((len(MODES), 2)), np.zeros((len(MODES), 2)), np.zeros(5)
    mass, gold, trace = 0., None, []
    for event, initial in sequence:
        assert event.field == paid
        joined = route.replan(event, initial, request, anchors, lines, shared_write=True)
        safe = screen.guard.conserve(event, initial, joined)
        aliased = screen.previous.prior.completion.apply(event, safe, options, lines, extractor.venue_counts,
                                                         allow_unwitnessed=True)
        normalized = screen.previous.decoder.normalize(event, aliased, lines, catalog)
        root = screen.candidate.restore(event, normalized, request, fields, lines, witnesses, catalog,
                                        extractor.venue_counts, typed_peer=True)
        venue = old.bound.apply(event, root, request, fields, lines, aliases=True)
        baseline = old.repair.apply(event, venue, fragment, lines, catalog)
        answers = (baseline, *(rule.apply(event, baseline, explicit, lines, same_values=stay, offers=proof)
                               for proof in (None, offers) for stay in (True, False)))
        for candidate in answers[1:]:
            assert old.opening(candidate.world) in (None, paid)
            assert all(q in fields and q[1] < key[1] for q in candidate.world.plan
                       if isinstance(q, tuple) and q not in baseline.world.plan)
        before = rule.observe(venue, event)
        raw = [rule.observe(p, event) for p in answers]
        assert raw[0] == raw[1] == raw[3]
        shown = project(before, raw[0], baseline.world.plan, paid, event.response)
        values = [shown if i in (0, 1, 3) else project(before, item, p.world.plan, paid, event.response)
                  for i, (item, p) in enumerate(zip(raw, answers, strict=True))]
        assert all(x[:3] == shown[:3] for x in values)
        signatures = [route.public.source_signature(p.world) for p in answers]
        points = np.asarray([[int(all(v in label for v, label in zip(value, event.reference, strict=True))),
                              sum(c == s and s >= 0 for c, s in zip(signature, sources, strict=True))]
                             for value, signature in zip(values, signatures, strict=True)])
        unprojected = trial.old.prior.current.upstream.previous.observed_score(baseline, event, event.response, sources)
        recorded += event.weight*np.asarray(unprojected)
        scores += event.weight*points
        delta = points[1:]-points[0]
        repairs += event.weight*np.maximum(delta, 0.)
        losses += event.weight*np.maximum(-delta, 0.)
        mass += event.weight
        if event.clean is not None:
            assert gold is None and list(unprojected) == receipt['clean'][-1]
            gold = points.tolist()
            errors += np.asarray([v not in t for v, t in zip(values[0], event.reference, strict=True)])
        if event.weight > 0 and (len(set(values)) > 1 or len(set(signatures)) > 1 or
                                 points[0, 1] < sum(s >= 0 for s in sources)):
            trace.append({'mass': event.weight, 'clean': event.clean is not None, 'read_value': event.response,
                          'signatures': signatures, 'state': values, 'plans': [p.world.plan for p in answers],
                          'truth': [sorted(v) for v in event.reference], 'source_labels': sources, 'scores': points.tolist()})
    assert gold is not None and abs(mass-1.) < 1e-12
    np.testing.assert_allclose(recorded, receipt['scores'][-1], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(scores[1:]-scores[0], repairs-losses, atol=1e-12, rtol=0.)
    return {'key': key, 'read': paid, 'endpoints': receipt['endpoints'], 'scores': scores.tolist(), 'clean': gold,
            'typed_peer': receipt['original'], 'alias_venue': receipt['scores'][0], 'error_slots': errors.tolist(),
            'repair': repairs.tolist(), 'loss': losses.tolist(), 'trace': trace,
            'witnessed_pair': explicit is not None, 'controls': receipt.get('controls', {})}


def summarize(groups, historical, inherited):
    controls = (BASE, 'typed_peer_route', 'alias_venue', *prior.CONTROLS) if historical else (BASE, 'typed_peer_route', 'alias_venue')
    family = inherited+len(groups)*len(controls)*len(MODES)*2
    out = {}
    for group, seq in groups.items():
        denom = len(seq), sum(r['endpoints'] for r in seq)
        scores = np.asarray([r['scores'] for r in seq])
        expected = np.asarray([[r['scores'][0], r['typed_peer'], r['alias_venue'], *(r['controls'][c] for c in controls[3:])]
                               for r in seq])
        diff = (scores[:, 1:, None, :]-expected[:, None, :, :]).reshape(len(seq), -1, 2)
        diff[np.abs(diff) < 1e-12] = 0.
        bounds = old.base.parent.screen.prior.intervals(seq, diff, family).transpose(1, 2, 0).reshape(len(MODES), len(controls), 2, 3)
        stats = {'frames': len(seq), 'endpoints': denom[1], 'dialogues': len({r['key'][0] for r in seq}),
                 'accuracy': dict(zip((BASE, *MODES), (100.*scores.sum(axis=0)/denom).tolist(), strict=True)),
                 'controls': dict(zip(controls, (100.*expected.sum(axis=0)/denom).tolist(), strict=True)),
                 'pair_pp': {m: dict(zip(controls, bounds[i].tolist(), strict=True)) for i, m in enumerate(MODES)},
                 'repair': np.asarray([r['repair'] for r in seq]).sum(axis=0).tolist(),
                 'loss': np.asarray([r['loss'] for r in seq]).sum(axis=0).tolist(),
                 'witnessed': sum(r['witnessed_pair'] for r in seq),
                 'baseline_clean_source_errors': denom[1]-sum(r['clean'][0][1] for r in seq),
                 'baseline_clean_wrong_slots': np.asarray([r['error_slots'] for r in seq]).sum(axis=0).tolist()}
        print(group, stats['accuracy'], 'clean source errors', stats['baseline_clean_source_errors'], 'repair/loss',
              stats['repair'], stats['loss'], 'witnessed', stats['witnessed'], flush=True)
        out[group] = stats
    return family, out


def run(paths):
    prior_lock = old.base.artifacts(paths)
    read = old.base.parent.rebuild.upstream.read_json
    frozen = read(ARCHIVE/'guarded/freeze.json')
    assert frozen['prior'] == sha(prior_lock) and frozen['source'] == sha(old.__file__)
    assert frozen['implementation'] == sha(old.repair.__file__)
    assert frozen['inputs'] == {k: sha(getattr(paths, k)) for k in prior.ARTIFACTS}
    dev_path = ARCHIVE/'guarded/development.json'
    assert frozen['development'] == sha(dev_path) and frozen['read_budget'] == 1 and frozen['noise'] == .25
    baseline = read(dev_path)
    settings = joblib.load(paths.artifact/'parser.joblib')['routes']
    extractor = trial.prior.VenueEvidence(settings['places'], settings['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    models = (extractor, patterns, joblib.load(paths.venues)['models'], read(paths.catalog)['catalog'])
    views = joblib.load(paths.capture)['frames']
    acts = json.loads(decompress(paths.act_dev.read_bytes()))['records']
    dev = {g: [frame(views.pop(tuple(a['key'])), a, r, g == 'metadata', models)
               for a, r in zip(rows, baseline['records'][g], strict=True)] for g, rows in acts.items()}
    assert not views and [len(rows) for rows in dev.values()] == [218, 138]
    family, reports = summarize(dev, False, baseline['family'])
    paths.output.mkdir()
    out, seal = (paths.output/p for p in ('development.json', 'freeze.json'))
    atomic_json(out, {'records': dev, 'family': family, 'summary': reports})
    eligible = [m for m in MODES if all(s['pair_pp'][m][BASE][1][1] > 0. and s['pair_pp'][m][BASE][0][0] >= 0.
                                       for s in reports.values())]
    selected = eligible[0] if eligible else frozen['mode']
    atomic_json(seal, {'source': sha(__file__), 'rule': sha(rule.__file__), 'development': sha(out),
                       'previous': sha(ARCHIVE/'guarded/freeze.json'), 'mode': selected, 'read_budget': 1, 'noise': .25})
    print('Development freeze', selected, flush=True)
    if paths.development_only:
        return
    history_path = ARCHIVE/'guarded/historical.json'
    historical = read(history_path)
    assert historical['freeze'] == sha(ARCHIVE/'guarded/freeze.json')
    earlier = read(prior_lock.with_name('historical.json'))
    labels = read(paths.archive)
    candidates = {tuple(a['key']): a for rows in historical['records'].values() for a in rows}
    tagged = json.loads(decompress(paths.act_history.read_bytes()))['records']
    tagged = {tuple(a['key']): (g == 'metadata_taxi', a) for g, rows in tagged.items() for a in rows}

    def evaluate(view, before):
        key = tuple(before['key'])
        metadata, act = tagged.pop(key)
        receipt = candidates.pop(key)
        assert receipt['controls'] == before['controls'] and receipt['original'] == before['scores'][-1]
        return frame(view, act, receipt, metadata, models)

    history = old.base.parent.rebuild.scored_cohorts(paths, earlier, labels, evaluate)
    assert not candidates and not tagged
    family, summary = summarize(history, True, read(ARCHIVE/'paid-projection.json')['family'])
    for g, s in summary.items():
        np.testing.assert_allclose(s['accuracy'][BASE], read(ARCHIVE/'paid-projection.json')['summary'][g]['scores'], atol=1e-12, rtol=0.)
    atomic_json(paths.output/'historical.json', {'records': history, 'family': family, 'summary': summary,
                                               'freeze': sha(seal), 'previous': sha(history_path), 'stage': 'historical_diagnostic'})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for option in ('data', 'past', 'weights', 'features', 'cache', 'output'):
        cli.add_argument('--'+option, required=option == 'output', type=Path)
    cli.add_argument('--development-only', action='store_true')
    paths = cli.parse_args()
    if not paths.development_only and any(getattr(paths, p) is None for p in ('data', 'past', 'weights', 'features', 'cache')):
        cli.error('Historical replay requires the original data, MPNet and cache paths')
    run(paths)
