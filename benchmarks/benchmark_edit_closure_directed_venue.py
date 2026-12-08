"""Compose directed route bindings and the frozen-rule folded venue decoder."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_directed_endpoints as directed
from . import benchmark_edit_closure_venue_history as history
from .benchmark_edit_closure_venue_crossfit import support
from .edit_closure_open_spans import visible_prefix


public = directed.public
venue = directed.venue
cross = history.cross
text = history.text
RULE = support.RULES[0]
ARMS = ('paired_same', 'paired_route', 'directed_same', 'directed_route')


def route_variants(row, paired, split, old_active, new_active):
    paired_routes, new_routes = [], []
    for same in (True, False):
        parent, _ = public.propose(row, paired, same)
        control, _ = venue.propagate(row, parent[1], old_active)
        (_, bound, changes), _ = directed.rewrite(row, parent, paired, split, 'boundary', same)
        candidate = control
        if changes:
            candidate, _ = venue.propagate(row, bound, (*old_active, *new_active))
        paired_routes.append(control)
        new_routes.append(candidate)
    return (*paired_routes, *new_routes)


def evaluate(frame, sources, prefix, saved, original, rankers, extractor, heads, model):
    _, turn = frame.key
    fields = saved['fields']
    paid = fields[saved['controls']['frozen']]
    paired = public.links(prefix, turn, fields, paid)
    split = directed.grounding(prefix, turn, fields, paid, original)
    old_active = venue.active_links(prefix, turn, fields, paired)
    new_active = venue.active_links(prefix, turn, fields, split)
    names, features = original.features(prefix)
    scope = text.candidates(prefix, turn, fields, paid, names,
                            [r.predict_proba(features)[:, 1] for r in rankers])
    names_by_slot = [{name for _, name, _ in choices} for _, choices in scope]
    prepared = []
    for row in frame.scenarios:
        if row.field != paid or paid[1] >= turn:
            raise ValueError('Expected the recorded single legal read')
        variants = route_variants(row, paired, split, old_active, new_active)
        for world, _, _ in variants:
            for i, name in enumerate(world.answer[:3]):
                if isinstance(name, str):
                    names_by_slot[i].add(name)
        prepared.append((row, variants))
    keys, matrix = support.design(names_by_slot, scope, prefix, turn, fields, paid)
    names, features = extractor.features(prefix)
    matrix[:, 3:5] = cross.score_columns(keys, names, [h.predict_proba(features)[:, 1] for h in heads])
    probability = dict(zip(keys, model.predict_proba(matrix)[:, 1], strict=True))
    parents = np.zeros((len(ARMS), 2))
    values = np.zeros_like(parents)
    clean = None
    for row, variants in prepared:
        clean_errors = []
        for i, (world, bound, _) in enumerate(variants):
            before = public.values(row, world, sources)
            parents[i] += before
            groups = history.closed_groups(row, bound, scope)
            choice = history.select(groups, probability, RULE, bound)
            change = history.unchanged_endpoints(row, choice, world, before, sources)
            values[i] += before + np.array((change, 0.))
            if row.clean is not None:
                clean_errors.append(list(venue.mistakes(row, public.closed(row, choice))))
        if clean_errors:
            if clean is not None:
                raise ValueError('Multiple clean response classes')
            clean = clean_errors
    if clean is None:
        raise ValueError('Missing clean response class')
    return {'key': list(frame.key), 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(paid),
            'parents': parents.tolist(), 'values': values.tolist(), 'clean_errors': clean}


def run(paths):
    folded = json.loads(paths.baseline.read_bytes())
    endpoints = json.loads(paths.endpoints.read_bytes())
    if (folded['implementation'] != sha(cross.__file__) or folded['reference'] != sha(paths.reference)
            or folded['venue_model'] != sha(paths.venues) or endpoints['implementation'] != sha(directed.__file__)
            or endpoints['reference'] != sha(paths.reference)):
        raise ValueError('Expected the paired directed and folded control receipts')
    parser, *_ = public.expanded.models(paths.artifact)
    original = text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    reads = joblib.load(paths.reference)['rows']
    train_receipt = {r['key']: r for r in reads['train']}
    train_text = {d['dialogue_id']: d for d in text.old.read_split(paths.data, 'train')[0]}
    dev_text = {d['dialogue_id']: d for d in (*text.old.read_split(paths.data, 'val')[0],
                                           *text.old.masked_development(paths.data)[0])}
    if {cross.source(key) for key in train_text} & {cross.source(key) for key in dev_text}:
        raise ValueError('Training and development share a source dialogue')
    prepared = list(support.prepare(support.repair.fitting.fitting_rows(paths), train_text, train_receipt, original, rankers))
    if {f.key for f, *_ in prepared} != train_receipt.keys() or len(prepared) != folded['training_frames']:
        raise ValueError('The original training frame set changed')
    batch, extractor, heads, folds, upstream = cross.upstream_frames(prepared, train_text)
    models, n, positive = support.fit(batch)
    if (folds != folded['folds'] or upstream != folded['upstream'] or cross.low_correct(batch) != folded['low_positive_counts'][2]
            or [n, positive] != [folded['training_names'], folded['training_positive']]):
        raise ValueError('The folded name supervision changed')
    signed = {r['key']: r for r in reads['val']}
    controls = {tuple(r['key']): r for r in folded['records']}
    endpoint_controls = {tuple(r['key']): r for r in endpoints['records']}
    records = []
    for frame, sources in venue.join.compile_rows(paths):
        k, t = frame.key
        row = evaluate(frame, sources, visible_prefix(dev_text[k], t), signed.pop(frame.key), original, rankers,
                       extractor, heads, models['public_history'])
        control, route = controls.pop(frame.key), endpoint_controls.pop(frame.key)
        if any(row[key] != control[key] or row[key] != route[key] for key in ('key', 'section', 'endpoints', 'read')):
            raise ValueError(f'Wrong comparison receipt for {frame.key}')
        np.testing.assert_allclose(row['parents'], np.array(route['values'])[[0, 1, 4, 5]], atol=1e-12, rtol=0.)
        expected = np.array(route['values'])[:2].copy()
        expected[:, 0] += np.array(control['out_of_fold'])[:, 0]
        np.testing.assert_allclose(row['values'][:2], expected, atol=1e-12, rtol=0.)
        records.append(row)
    if signed or controls or endpoint_controls:
        raise ValueError('The development roster changed')
    atomic_json(paths.output, {'records': records, 'arms': ARMS, 'rule': RULE, 'baseline': sha(paths.baseline),
                               'endpoints': sha(paths.endpoints), 'reference': sha(paths.reference),
                               'implementation': sha(__file__), 'training_names': n, 'training_positive': positive,
                               'training_frames': len(prepared)})
    print('verified folded venue and directed endpoint controls on', len(records), 'development frames', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                 'venues', 'reference', 'baseline', 'endpoints', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
