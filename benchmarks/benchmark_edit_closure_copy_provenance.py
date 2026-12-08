"""Test source-only changes on the archived joint venue decoder."""

import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_joint_venues as joint
from . import edit_closure_copy_provenance as copy
from .edit_closure_open_replan import materialize


prior, names, relations = joint.prior, joint.names, joint.relations


def score(frame, sources, prefix, receipt, original, rankers, extractor, heads, model, relation_model):
    key, turn = frame.key
    fields = receipt['fields']
    address = fields[receipt['controls']['frozen']]
    selected = names.candidates(prefix, original)[-1]
    prediction = relations.predict(prefix, original, relation_model)
    relative = relations.grounded_choices(prefix, original, relations.choices(prediction, turn, .65, True))[-1]
    witness = copy.history_evidence(prefix, fields, address, turn, original)
    base = np.zeros(2)
    scores = np.zeros((len(copy.ARMS), 2))
    edits = np.zeros(len(copy.ARMS))
    ceiling = 0.
    clean = None
    for row, start in prior.branches(frame, prefix, receipt, original, rankers, extractor, heads, model):
        world = start
        for proposal in (selected, relative):
            if any(proposal):
                world = prior.previous.patch(row, world, proposal, fields, prefix, turn)
                world = names.after_paid(row, world, proposal)
        control = prior.public.values(row, world, sources)
        bindings = prior.previous.post.bindings(row, world)
        proofs = copy.endpoint_proofs(bindings, row, witness)
        worlds = []
        for arm in copy.ARMS:
            targets = [copy.selected_address(evidence, atom, value, original, arm)
                       for evidence, (atom, value) in zip(proofs, bindings[3:], strict=True)]
            options = tuple((target,) if target is not None else () for target in targets)
            revised, altered = max(copy.compatible(row, bindings, options), key=lambda item: item[1])
            worlds.append(revised)
            edits[len(worlds) - 1] += row.weight * altered
        measured = np.asarray([prior.public.values(row, w, sources) for w in worlds])
        np.testing.assert_allclose(measured[:, 0], control[0], rtol=0., atol=1e-12)
        if any(score[1] < control[1] - 1e-12 for arm, score in zip(copy.ARMS, measured, strict=True) if arm != 'typed_rebind'):
            raise ValueError('Rebinding a literal lowered source accuracy')
        upper = max(prior.public.values(row, w, sources)[1] for w, _ in copy.compatible(row, bindings, proofs))
        ceiling += upper
        base += control
        scores += measured
        if row.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate clean response')
            answer = materialize(world, row.field, row.clean)
            if any(materialize(w, row.field, row.clean) != answer for w in worlds):
                raise ValueError('Source repair changed a clean answer')
            signatures = [prior.public.source_signature(w) for w in (world, *worlds)]
            output = prior.public.output_function(bindings, row)
            clean = {'values': list(prior.venue.mistakes(row, world)), 'source': signatures, 'target': sources,
                     'static': [v is not None for v in output[3:]],
                     'endpoint_value_correct': [answer[i] in row.reference[i] for i in (3, 4)],
                     'proofs': [[[*h, rank] for h, rank in options.items()] for options in proofs]}
    if clean is None:
        raise ValueError('Missing clean response')
    return {'key': [key, turn], 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(address),
            'baseline': base.tolist(), 'scores': scores.tolist(), 'ceiling': ceiling, 'edited': edits.tolist(), 'clean': clean}


def run(paths):
    base, folded = (json.loads(p.read_bytes()) for p in (paths.baseline, paths.training))
    if (base['implementation'] != sha(joint.__file__) or base['relation'] != sha(relations.__file__)
            or base['reference'] != sha(paths.reference) or base['training'] != sha(paths.training)
            or folded['implementation'] != sha(prior.cross.__file__) or folded['venue_model'] != sha(paths.venues)):
        raise ValueError('Use the archived joint venue decoder and training controls')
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
    if json.loads(json.dumps(counts)) != base['counts']:
        raise ValueError('The original relative label coverage changed')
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
        record = score(frame, sources, prefix, saved.pop(frame.key), original, rankers, extractor, heads,
                       models['public_history'], relation)
        old = archived.pop(frame.key)
        if any(record[k] != old[k] for k in ('key', 'section', 'read', 'endpoints')) or record['clean']['values'] != old['clean'][-1]:
            raise ValueError('The earlier joint venue output changed')
        np.testing.assert_allclose(record['baseline'], old['scores'][-1], rtol=0., atol=1e-12)
        rows.append(record)
    if saved or archived:
        raise ValueError('Missing development decision frame')
    atomic_json(paths.output, {'records': rows, 'arms': copy.ARMS, 'implementation': sha(__file__), 'copy': sha(copy.__file__),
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
