"""Test separate pickup and destination inference under the frozen MPNet budget."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_route_fragment_anchor as rule
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_entities import SLOTS, VENUES, release_values
from benchmarks.edit_closure_open_spans import visible_prefix
from benchmarks.replays.edit_closure_route_pair_binding_20261125 import replay as before
from experiments.io import atomic_json, sha


MODE = ('direct_pickup', 'accepted_destination')
BASE = 'public_paid_pair'
SOURCE = artifact_path(__file__).parents[1]/'edit_closure_route_pair_binding_20261125/paid'
raw, bound, route = before.trial, before.screen, before.route


def read(p):
    return json.loads(p.read_bytes())


def training(paths, model):
    """Count visibly acknowledged fragments and compare only public offers with gold."""
    raw, _, _ = read_split(paths.data, 'train')
    rows = {d['dialogue_id']: d for d in raw}
    original = joblib.load(paths.reference)['rows']['train']
    details = []
    for r in original:
        d, t = r['key']
        prefix = visible_prefix(rows[d], t)
        fragment = rule.acknowledged(prefix)
        if fragment is None:
            continue
        fields = [tuple(q) for q in r['fields']]
        lines = {i: rule.canonical(text) for i, _, text in prefix}
        _, offers = rule.earlier.proven_venues(prefix, fields, lines, model)
        origin = [(q, name) for q, name in offers.items() if q[1] < fragment.stamp and rule.names_match(fragment.origin, name)]
        kinds = {q[0] for q, _ in origin}
        pool = rule.accepted_offers(prefix, offers, fragment.stamp)
        others = {i: proof for i, proof in pool.items() if i not in kinds}
        turn, = [v for v in rows[d]['turns'] if int(v['turn_id']) == t and v['speaker'] == 'USER']
        truth = release_values(turn)
        slots = {s['slot']: s['copy_from'] for f in turn['frames'] for s in f.get('slots', []) if 'copy_from' in s}
        labels = [VENUES.index(slots[name].removesuffix('-name')) if name in slots else -1 for name in SLOTS[3:]]
        choices = [next(iter(kinds)) if len(kinds) == 1 else None, next(iter(others)) if len(others) == 1 else None]
        details.append({'key': r['key'], 'request': [fragment.stamp, fragment.origin], 'labels': labels,
                        'explicit': origin, 'accepted': {i: v.surface for i, v in others.items()}, 'guessed_types': choices,
                        'gold': [sorted(x) for x in truth[3:]]})
    assert len(original) == 1834
    print('Training', len(original), 'frames,', len(details), 'acknowledged pickup fragments', flush=True)
    return {'frames': len(original), 'reference': sha(paths.reference), 'details': details}


def frame(view, act, previous, metadata, models):
    source, prefix, fields, _ = view
    key, paid = tuple(act['key']), tuple(act['read'])
    assert key == tuple(previous['key']) and paid == tuple(previous['read']) and paid in fields
    assert all(q[1] < key[1] for q in fields)
    extractor, patterns, rankers, catalog = models
    lines = {t: raw.old.canonical(s) for t, _, s in prefix}
    request = act['selected']
    anchors = tuple(tuple(tuple(q) for q in a) for a in act['exact_anchors'])
    (_, options), _ = bound.previous.decoder.addressed(prefix, fields, lines, extractor, rankers, catalog)
    evidence = bound.candidate.witnesses(prefix, fields, lines, extractor)
    exact = before.rule.evidence(prefix, fields, lines, extractor)
    fallback = before.old.repair.detect(prefix, fields, lines, extractor)
    fragment = rule.acknowledged(prefix) if exact is None else None
    _, offers = rule.earlier.proven_venues(prefix, fields, lines, extractor) if exact or fragment else ({}, {})
    accepted = rule.accepted_offers(prefix, offers, fragment.stamp) if fragment else {}
    scenarios = bound.previous.prior.diagnostic.frozen.prior.prior.guarded_plans(
        raw.events(view, key, extractor, patterns), metadata, raw.METHODS.index('offered_venue'))
    total, fix, loss = np.zeros((3, 2)), np.zeros((2, 2)), np.zeros((2, 2))
    ledger, actual, weight = [], None, 0.
    for event, stem in scenarios:
        assert event.field == paid
        original = route.replan(event, stem, request, anchors, lines, shared_write=True)
        safe = bound.guard.conserve(event, stem, original)
        merged = bound.previous.prior.completion.apply(event, safe, options, lines, extractor.venue_counts, allow_unwitnessed=True)
        listed = bound.previous.decoder.normalize(event, merged, lines, catalog)
        compact = bound.candidate.restore(event, listed, request, fields, lines, evidence, catalog, extractor.venue_counts, typed_peer=True)
        venue = before.old.bound.apply(event, compact, request, fields, lines, aliases=True)
        expanded = before.old.repair.apply(event, venue, fallback, lines, catalog)
        baseline = before.rule.apply(event, expanded, exact, lines, same_values=False, offers=offers)
        all_ = (baseline, *(rule.apply(event, baseline, fragment, lines, fields, offers, accepted, infer=use) for use in (False, True)))
        old_display = before.rule.observe(venue, event)
        values = [before.project(old_display, before.rule.observe(p, event), p.world.plan, paid, event.response) for p in all_]
        assert all(value[:3] == values[0][:3] for value in values)
        for plan in all_:
            assert before.old.opening(plan.world) in (None, paid)
            assert all(a in fields for a in plan.world.plan if isinstance(a, tuple) and a not in baseline.world.plan)
        signs = [route.public.source_signature(p.world) for p in all_]
        score = np.asarray([[int(all(x in g for x, g in zip(v, event.reference, strict=True))),
                             sum(a == b and b >= 0 for a, b in zip(s, source, strict=True))]
                            for v, s in zip(values, signs, strict=True)])
        total += event.weight*score
        delta = score[1:]-score[0]
        fix += event.weight*np.maximum(delta, 0.)
        loss += event.weight*np.maximum(-delta, 0.)
        weight += event.weight
        if event.clean is not None:
            assert actual is None
            actual = score.tolist()
        if event.weight and (len(set(values)) != 1 or len(set(signs)) != 1):
            ledger.append({'score': score.tolist(), 'state': values, 'source': signs, 'plans': [p.world.plan for p in all_],
                           'reference': [sorted(x) for x in event.reference], 'source_labels': source,
                           'weight': event.weight, 'clean': event.clean is not None, 'response': event.response})
    assert actual is not None and abs(weight-1.) < 1e-12 and actual[0] == previous['clean'][-1]
    np.testing.assert_allclose(total[0], previous['scores'][-1], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(total[1:]-total[0], fix-loss, atol=1e-12, rtol=0.)
    return {'key': key, 'read': paid, 'endpoints': previous['endpoints'], 'score': total.tolist(), 'clean': actual,
            'fix': fix.tolist(), 'loss': loss.tolist(), 'trace': ledger, 'fragment': [fragment.stamp, fragment.origin] if fragment else None,
            'accepted_venues': {i: [v.surface, v.addresses] for i, v in accepted.items()},
            'controls': {**previous.get('controls', {}), 'typed_peer_route': previous['typed_peer'], 'route_fragment_display': previous['scores'][0]}}


def summary(groups, historical, inherited):
    controls = (BASE, 'typed_peer_route', 'route_fragment_display', *before.prior.CONTROLS) if historical else (BASE,)
    family = inherited+len(groups)*len(MODE)*len(controls)*2
    results = {}
    for group, rows in groups.items():
        scores = np.asarray([r['score'] for r in rows])
        banks = np.asarray([[r['score'][0], *(r['controls'][m] for m in controls[1:])] for r in rows])
        diff = (scores[:, 1:, None, :]-banks[:, None, :, :]).reshape(len(rows), -1, 2)
        diff[np.abs(diff) < 1e-12] = 0.
        ci = before.old.base.parent.screen.prior.intervals(rows, diff, family).transpose(1, 2, 0).reshape(2, len(controls), 2, 3)
        denom = len(rows), sum(r['endpoints'] for r in rows)
        report = {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'endpoints': denom[1],
                  'percent': dict(zip((BASE, *MODE), (100*scores.sum(axis=0)/denom).tolist(), strict=True)),
                  'controls': dict(zip(controls, (100*banks.sum(axis=0)/denom).tolist(), strict=True)),
                  'intervals_pp': {m: dict(zip(controls, x.tolist(), strict=True)) for m, x in zip(MODE, ci, strict=True)},
                  'fragments': sum(r['fragment'] is not None for r in rows),
                  'fix': np.asarray([r['fix'] for r in rows]).sum(axis=0).tolist(), 'loss': np.asarray([r['loss'] for r in rows]).sum(axis=0).tolist()}
        print(group, report['percent'], 'fragments', report['fragments'], 'fix/loss', report['fix'], report['loss'], flush=True)
        results[group] = report
    return family, results


def run(paths):
    old_lock = before.old.base.artifacts(paths)
    parent = read(SOURCE/'freeze.json')
    assert parent['rule'] == sha(before.rule.__file__) and parent['source'] == sha(before.__file__)
    assert parent['read_budget'] == 1 and parent['noise'] == .25
    settings = joblib.load(paths.artifact/'parser.joblib')['routes']
    extractor = raw.prior.VenueEvidence(settings['places'], settings['vocab'])
    models = (extractor, raw.old.prior.consensus.patterns(extractor.venue_counts), joblib.load(paths.venues)['models'], read(paths.catalog)['catalog'])
    paths.output.mkdir()
    train = paths.output/'training.json'
    atomic_json(train, training(paths, extractor))
    assert parent['development'] == sha(SOURCE/'development.json')
    original = read(SOURCE/'development.json')
    views = joblib.load(paths.capture)['frames']
    acts = json.loads(decompress(paths.act_dev.read_bytes()))['records']
    development = {g: [frame(views.pop(tuple(r['key'])), r, s, g == 'metadata', models)
                       for r, s in zip(rows, original['records'][g], strict=True)] for g, rows in acts.items()}
    assert not views and [len(r) for r in development.values()] == [218, 138]
    family, report = summary(development, False, original['family'])
    dev, freeze = (paths.output/name for name in ('development.json', 'freeze.json'))
    atomic_json(dev, {'records': development, 'summary': report, 'family': family})
    chosen = next((m for m in MODE if all(r['intervals_pp'][m][BASE][1][1] > 0. and
                                            r['intervals_pp'][m][BASE][0][0] >= 0. for r in report.values())), parent['mode'])
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(rule.__file__), 'training': sha(train), 'development': sha(dev),
                         'previous': sha(SOURCE/'freeze.json'), 'mode': chosen, 'read_budget': 1, 'noise': .25})
    print('Locked before historical replay', chosen, flush=True)
    if paths.development_only:
        return
    entered = read(SOURCE/'historical.json')
    assert entered['freeze'] == sha(SOURCE/'freeze.json')
    earlier = read(old_lock.with_name('historical.json'))
    labels = read(paths.archive)
    prior = {tuple(r['key']): r for rows in entered['records'].values() for r in rows}
    tags = json.loads(decompress(paths.act_history.read_bytes()))['records']
    tagged = {tuple(r['key']): (r, g == 'metadata_taxi') for g, rows in tags.items() for r in rows}

    def evaluate(view, old):
        k = tuple(old['key'])
        act, aliased = tagged.pop(k)
        return frame(view, act, prior.pop(k), aliased, models)

    historical = before.old.base.parent.rebuild.scored_cohorts(paths, earlier, labels, evaluate)
    assert not prior and not tagged
    family, reports = summary(historical, True, entered['family'])
    atomic_json(paths.output/'historical.json', {'records': historical, 'summary': reports, 'family': family,
                                               'freeze': sha(freeze), 'previous': sha(SOURCE/'historical.json'), 'stage': 'historical_diagnostic'})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'past', 'weights', 'features', 'cache', 'output'):
        cli.add_argument('--'+key, type=Path, required=key in ('data', 'output'))
    cli.add_argument('--development-only', action='store_true')
    paths = cli.parse_args()
    if not paths.development_only and any(getattr(paths, k) is None for k in ('past', 'weights', 'features', 'cache')):
        cli.error('The original MPNet and projection inputs are required for historical replay')
    run(paths)
