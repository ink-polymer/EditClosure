"""Replay identity-preserving aliases after the frozen one-read COPY decoder."""

import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_copy_provenance as previous
from . import edit_closure_alias_bindings as alias


prior, names, relations, copy = previous.prior, previous.names, previous.relations, previous.copy


def score(frame, sources, prefix, receipt, original, rankers, extractor, heads, model, relation_model):
    key, turn = frame.key
    fields = receipt['fields']
    address = fields[receipt['controls']['frozen']]
    selected = names.candidates(prefix, original)[-1]
    prediction = relations.predict(prefix, original, relation_model)
    relative = relations.grounded_choices(prefix, original, relations.choices(prediction, turn, .65, True))[-1]
    witness = copy.history_evidence(prefix, fields, address, turn, original)
    request = prior.directed.witness.request(prior.route.taxi_prefix(prefix), turn)
    base = np.zeros(2)
    scores = np.zeros((len(alias.ARMS), 2))
    edited = np.zeros(len(alias.ARMS))
    clean = None
    trace = []
    for row, start in prior.branches(frame, prefix, receipt, original, rankers, extractor, heads, model):
        world = start
        for proposal in (selected, relative):
            if any(proposal):
                world = prior.previous.patch(row, world, proposal, fields, prefix, turn)
                world = names.after_paid(row, world, proposal)
        bindings = prior.previous.post.bindings(row, world)
        proofs = copy.endpoint_proofs(bindings, row, witness)
        targets = tuple(copy.selected_address(e, atom, value, original, 'open_literal')
                        for e, (atom, value) in zip(proofs, bindings[3:], strict=True))
        options = tuple((h,) if h is not None else () for h in targets)
        control, _ = max(copy.compatible(row, bindings, options), key=lambda item: item[1])
        bindings = prior.previous.post.bindings(row, control)
        proposals = alias.candidate_aliases(row, control, witness, proofs)
        proposed = (alias.apply(row, control, proposals),
                    alias.apply(row, control, proposals, request[1]) if request else alias.AliasedWorld(control, ()))
        baseline = prior.public.values(row, control, sources)
        measured = np.array([p.score(row, sources) for p in proposed])
        np.testing.assert_allclose(measured[:, 0], baseline[0], rtol=0., atol=1e-12)
        if np.any(measured[:, 1] < baseline[1] - 1e-12):
            raise ValueError('A literal endpoint alias lost source accuracy')
        base += baseline
        scores += measured
        signatures = [prior.public.source_signature(w) for w in (control, *(p.world for p in proposed))]
        edited += row.weight * np.array([len(p.renderings) for p in proposed])
        if any(p.renderings for p in proposed):
            trace.append({'bindings': bindings, 'observed': row.response, 'weight': row.weight,
                          'canonical': [prior.previous.post.bindings(row, p.world) for p in proposed],
                          'renderings': [p.renderings for p in proposed], 'source': signatures,
                          'clean': row.clean is not None})
        if row.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate clean response')
            clean = {'values': list(prior.venue.mistakes(row, control)), 'source': signatures, 'target': sources}
    if clean is None:
        raise ValueError('Missing clean response')
    return {'key': [key, turn], 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(address),
            'baseline': base.tolist(), 'scores': scores.tolist(), 'edited': edited.tolist(),
            'clean': clean, 'target': sources, 'route': request, 'trace': trace}


def run(paths):
    base, joint, folded = (json.loads(p.read_bytes()) for p in (paths.baseline, paths.joint, paths.training))
    if (base['implementation'] != sha(previous.__file__) or base['copy'] != sha(copy.__file__)
            or base['baseline'] != sha(paths.joint) or joint['relation'] != sha(relations.__file__)
            or base['reference'] != sha(paths.reference) or base['training'] != sha(paths.training)
            or folded['implementation'] != sha(prior.cross.__file__) or folded['venue_model'] != sha(paths.venues)):
        raise ValueError('Use the archived COPY decoder and training controls')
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
    if json.loads(json.dumps(counts)) != joint['counts']:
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
        if (any(record[k] != old[k] for k in ('key', 'section', 'read', 'endpoints'))
                or record['clean']['values'] != old['clean']['values']
                or list(record['clean']['source'][0]) != old['clean']['source'][-1]):
            raise ValueError('The earlier COPY decoder changed')
        np.testing.assert_allclose(record['baseline'], old['scores'][-1], rtol=0., atol=1e-12)
        rows.append(record)
    if saved or archived:
        raise ValueError('Missing development decision frame')
    atomic_json(paths.output, {'records': rows, 'arms': alias.ARMS, 'implementation': sha(__file__), 'aliases': sha(alias.__file__),
                               'baseline': sha(paths.baseline), 'joint': sha(paths.joint), 'training': sha(paths.training),
                               'reference': sha(paths.reference), 'training_frames': len(batch), 'training_names': n, 'training_positive': pos})
    print('Matched baseline on', len(rows), 'frames', dict(Counter(r['section'] for r in rows)), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                'venues', 'reference', 'baseline', 'joint', 'training', 'output'):
        cli.add_argument('--' + key.replace('_', '-'), dest=key, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
