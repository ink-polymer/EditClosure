"""Replay closed venue-name and relative-reference edits on the same read."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_venue_followup as names
from . import edit_closure_venue_relations as relations


prior = names.prior
SETTINGS = tuple(product((.35, .5, .65), (False, True)))
ARMS = ('legacy', *(f'{"ordinal" if order else "learned"}_{threshold}' for threshold, order in SETTINGS),
        'static_only', 'named_anchor', 'unambiguous_anchor')


def score(frame, sources, prefix, receipt, original, rankers, extractor, heads, model, relation_model, legacy_model):
    key, turn = frame.key
    fields = receipt['fields']
    address = fields[receipt['controls']['frozen']]
    selected = names.candidates(prefix, original)[-1]
    prediction = relations.predict(prefix, original, relation_model)
    legacy = prior.propose(prefix, original, legacy_model)['factorized']
    legacy = prior.suggestions(legacy, turn, .35)
    anchor = relations.grounded_choices(prefix, original, relations.choices(prediction, turn, .65, True))
    relative = (legacy, *(relations.choices(prediction, turn, t, o) for t, o in SETTINGS),
                relations.choices(prediction, turn, .5, False), *anchor)

    base, oracle = np.zeros(2), np.zeros(2)
    scores = np.zeros((len(ARMS), 2))
    edits = np.zeros(len(ARMS))
    clean = labels = None
    for row, start in prior.branches(frame, prefix, receipt, original, rankers, extractor, heads, model):
        named = prior.previous.patch(row, start, selected, fields, prefix, turn) if any(selected) else start
        named = names.after_paid(row, named, selected)
        control = prior.public.values(row, named, sources)
        worlds = []
        for arm, proposals in zip(ARMS, relative, strict=True):
            world = prior.previous.patch(row, named, proposals, fields, prefix, turn) if any(proposals) else named
            if arm != 'static_only':
                world = names.after_paid(row, world, proposals)
            worlds.append(world)
        measured = np.asarray([prior.public.values(row, w, sources) for w in worlds])
        np.testing.assert_allclose(measured[:, 1], control[1], rtol=0., atol=1e-12)
        base += control
        scores += measured
        oracle += np.maximum(control, measured.max(axis=0))
        edits += row.weight * np.asarray([w.answer != named.answer or w.plan != named.plan for w in worlds])
        if row.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate clean response')
            clean = [list(prior.venue.mistakes(row, w)) for w in (named, *worlds)]
            labels = [prior.relation_id(values, i) for i, values in enumerate(row.reference[:3])]
    if clean is None:
        raise ValueError('Missing clean response')
    return {'key': [key, turn], 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(address),
            'baseline': base.tolist(), 'scores': scores.tolist(), 'oracle': oracle.tolist(), 'edited': edits.tolist(),
            'clean': clean, 'relative': relative, 'labels': labels}


def run(paths):
    base, folded = (json.loads(p.read_bytes()) for p in (paths.baseline, paths.training))
    if (base['implementation'] != sha(names.__file__) or base['open_implementation'] != sha(names.open_venue.__file__)
            or base['branch_implementation'] != sha(prior.__file__) or base['reference'] != sha(paths.reference)
            or base['training'] != sha(paths.training) or folded['implementation'] != sha(prior.cross.__file__)
            or folded['venue_model'] != sha(paths.venues)):
        raise ValueError('Use the archived wordlist and relative venue controls')
    parser, *_ = prior.public.expanded.models(paths.artifact)
    original = prior.text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    reference = joblib.load(paths.reference)['rows']
    archive = prior.text.old
    train = {d['dialogue_id']: d for d in archive.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*archive.read_split(paths.data, 'val')[0], *archive.masked_development(paths.data)[0])}
    if {prior.cross.source(k) for k in train} & {prior.cross.source(k) for k in dev}:
        raise ValueError('Training would reuse a development dialogue')
    saved = {r['key']: r for r in reference['train']}
    relation, counts = relations.fit(saved, train, original)
    legacy, old_counts = prior.fit_relative(saved, train, original)
    if counts['total_positive'] != sum(n for label, n in old_counts.items() if label != '0'):
        raise ValueError('Different training labels for the relative heads')
    print('Relative training-label coverage', counts, flush=True)
    batch = list(prior.support.prepare(prior.support.repair.fitting.fitting_rows(paths), train, saved, original, rankers))
    if {r.key for r, *_ in batch} != saved.keys() or len(batch) != folded['training_frames']:
        raise ValueError('The original training roster changed')
    fitted, extractor, heads, folds, upstream = prior.cross.upstream_frames(batch, train)
    models, n, pos = prior.support.fit(fitted)
    if (n, pos, folds, upstream) != (folded['training_names'], folded['training_positive'], folded['folds'], folded['upstream']):
        raise ValueError('The original name supervision changed')

    saved = {r['key']: r for r in reference['val']}
    archived = {tuple(r['key']): r for r in base['records']}
    rows = []
    for frame, sources in prior.venue.join.compile_rows(paths):
        key, turn = frame.key
        prefix = prior.directed.visible_prefix(dev[key], turn)
        receipt = score(frame, sources, prefix, saved.pop(frame.key), original, rankers, extractor, heads,
                        models['public_history'], relation, legacy)
        old = archived.pop(frame.key)
        if (any(receipt[k] != old[k] for k in ('key', 'section', 'read', 'endpoints')) or receipt['clean'][0] != old['clean'][-1]):
            raise ValueError('The archived vocabulary recovery baseline changed')
        np.testing.assert_allclose(receipt['baseline'], old['scores'][-1], rtol=0., atol=1e-12)
        rows.append(receipt)
    if saved or archived:
        raise ValueError('Missing development decision frame')
    atomic_json(paths.output, {'records': rows, 'arms': ARMS, 'settings': SETTINGS, 'counts': counts,
                               'implementation': sha(__file__), 'relation': sha(relations.__file__),
                               'baseline': sha(paths.baseline), 'training': sha(paths.training), 'reference': sha(paths.reference),
                               'training_frames': len(batch), 'training_names': n, 'training_positive': pos})
    print('Matched baseline on', len(rows), 'frames', dict(Counter(r['section'] for r in rows)), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                'venues', 'reference', 'baseline', 'training', 'output'):
        cli.add_argument('--' + key.replace('_', '-'), dest=key, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
