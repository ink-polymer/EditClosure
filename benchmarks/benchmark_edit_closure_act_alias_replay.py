"""Rebuild historical five-slot frames for the frozen alias conservation rule."""

from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_act_alias_guard as development
from . import benchmark_edit_closure_act_route_replay as previous
from .edit_closure_crosswoz import ARCHIVES
from .edit_closure_open_replan import materialize
from .edit_closure_source_cohort import read_archive


trial, rebuild = previous.trial, previous.rebuild
route, guard = development.route, development.guard
METHODS = ('protected_baseline', previous.PRIMARY, 'alias_conservation')
CONTROLS = (*previous.CONTROLS, previous.PRIMARY)
ARTIFACTS = (*previous.ARTIFACTS, 'act_dev', 'act_history')


def frame(view, row, messages, extractor, patterns):
    sources, prefix, fields, _ = view
    key, paid = tuple(row['key']), tuple(row['read'])
    turn = key[1]
    stamps = route.past_tags(messages, turn)
    tagged = route.tagged_route(prefix, turn, stamps)
    text = trial.trial.choice.names.route.normalized_route(prefix, turn)
    request = route.selected_route(prefix, text, tagged)
    intent = trial.trial.intent.analyze(prefix, station_queries=True, require_reply=True)
    if not stamps and intent.transit is not None and not intent.explicit_taxi:
        request = None
    lines = {t: trial.trial.old.canonical(line) for t, _, line in prefix}
    anchors = route.exact_witnesses(request, fields, lines)
    if json.loads(json.dumps([tagged, request, anchors])) != [row[k] for k in ('act', 'selected', 'exact_anchors')]:
        raise ValueError(f'Original causal route context changed at {key}')
    events = trial.trial.events(view, key, extractor, patterns)
    plans = trial.prior.guarded_plans(events, bool(stamps), trial.trial.METHODS.index('offered_venue'))
    probe = trial.trial.old.prior.current.upstream.previous.observed_score
    scores = np.zeros((len(METHODS), 2))
    fix, loss = np.zeros(2), np.zeros(2)
    clean, trace, mass = None, [], 0.
    for event, base in plans:
        if event.field != paid or paid[1] >= turn:
            raise ValueError(f'Original one-read address changed at {key}')
        joint = route.replan(event, base, request, anchors, lines, shared_write=True)
        conserved = guard.conserve(event, base, joint)
        versions = (base, joint, conserved)
        source = [route.public.source_signature(p.world) for p in versions]
        if any(a >= 0 and a != b for new in source[1:] for a, b in zip(source[0], new, strict=True)):
            raise ValueError(f'A resolved source category changed at {key}')
        points = np.array([probe(p, event, event.response, sources) for p in versions])
        if (points[1:, 1] < points[0, 1]).any():
            raise ValueError(f'An observed source regression escaped the structural check at {key}')
        scores += event.weight * points
        delta = points[2] - points[0]
        fix += event.weight * np.maximum(delta, 0.)
        loss += event.weight * np.maximum(-delta, 0.)
        mass += event.weight
        if event.clean is not None:
            if clean is not None:
                raise ValueError(f'Duplicate factual observation at {key}')
            clean = points.tolist()
        if (points != points[0]).any() or joint != conserved:
            values = [p.render(materialize(p.world, paid, event.response)) for p in versions]
            trace.append({'response': event.response, 'weight': event.weight, 'clean': event.clean is not None,
                          'scores': points.tolist(), 'source': source, 'values': values,
                          'plan': [p.world.plan for p in versions]})
    ids = [0, trial.METHODS.index(previous.PRIMARY)]
    if abs(mass - 1.) > 1e-12 or clean is None or clean[:2] != [row['clean'][i] for i in ids]:
        raise ValueError(f'Original response distribution changed at {key}')
    np.testing.assert_allclose(scores[:2], np.asarray(row['scores'])[ids], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(scores[2] - scores[0], fix - loss, atol=1e-12, rtol=0.)
    controls = {**row['controls'], previous.PRIMARY: row['scores'][ids[1]]}
    if set(controls) != set(CONTROLS):
        raise ValueError('The original comparison roster changed')
    return {'key': row['key'], 'read': row['read'], 'endpoints': row['endpoints'], 'controls': controls,
            'scores': scores.tolist(), 'clean': clean, 'fix': fix.tolist(), 'loss': loss.tolist(), 'trace': trace}


def summarize(groups):
    family = 2 * len(groups) * len(CONTROLS)
    output = {}
    for group, rows in groups.items():
        scores = np.array([r['scores'] for r in rows])
        controls = np.array([[r['controls'][k] for k in CONTROLS] for r in rows])
        delta = scores[:, 2:3] - controls
        delta[np.abs(delta) < 1e-12] = 0.
        bands = previous.earlier.intervals(rows, delta, family)
        denominator = [len(rows), sum(r['endpoints'] for r in rows)]
        fix = [r['key'] for r in rows if r['fix'][0] > 1e-12]
        loss = [r['key'] for r in rows if r['loss'][0] > 1e-12]
        result = {'frames': denominator[0], 'endpoints': denominator[1],
                  'percent': dict(zip(METHODS, (100. * scores.sum(axis=0) / denominator).tolist(), strict=True)),
                  'contrasts': dict(zip(CONTROLS, bands.transpose(1, 2, 0).tolist(), strict=True)),
                  'fixes': fix, 'losses': loss}
        output[group] = result
        print(group, result['percent'][METHODS[-1]], result['contrasts'][METHODS[0]],
              'five-slot fix/loss', len(fix), len(loss), flush=True)
    return family, output


def run(paths):
    read = rebuild.upstream.read_json
    ready = read(paths.ready)
    parent = paths.act_history.with_name('freeze.json')
    locked = read(parent)
    parser = paths.artifact/'parser.joblib'
    if (ready['stage'] != 'development' or ready['source'] != sha(development.__file__)
            or ready['implementation'] != sha(guard.__file__) or locked['implementation'] != sha(route.__file__)
            or locked['source'] != sha(previous.__file__) or locked['controls'] != list(previous.CONTROLS)
            or ready['inputs']['development'] != sha(paths.act_dev) or ready['inputs']['parser'] != sha(parser)
            or locked['inputs']['ready'] != sha256(decompress(paths.act_dev.read_bytes())).hexdigest()
            or {k: len(v) for k, v in ready['records'].items()} != {'ordinary': 218, 'metadata': 138}):
        raise ValueError('Expected the frozen alias development controls and upstream replay')
    for rows in ready['records'].values():
        if any(any(loss > 1e-12 for loss in r['loss']) for r in rows) or not any(r['fix'][0] > 1e-12 for r in rows):
            raise ValueError('The alias rule did not pass its development checks')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    inputs = {k: sha(getattr(paths, k)) for k in ARTIFACTS}
    for name in set(previous.ARTIFACTS) - {'ready'}:
        if inputs[name] != locked['inputs'][name]:
            raise ValueError(f'An upstream input changed: {name}')
    atomic_json(freeze, {'source': sha(__file__), 'rebuild': sha(rebuild.__file__), 'implementation': sha(guard.__file__),
                         'parent': sha(parent), 'parser': sha(parser), 'cohorts': locked['cohorts'],
                         'primary': METHODS[-1], 'controls': CONTROLS, 'inputs': inputs})
    history = json.loads(decompress(paths.act_history.read_bytes()))
    labels = read(paths.archive)
    if (history['stage'] != 'historical_diagnostic' or history['primary'] != previous.PRIMARY
            or history['methods'] != list(trial.METHODS) or history['freeze'] != sha(parent)
            or history['records'].keys() != locked['cohorts'].keys()
            or labels['stage'] != 'historical_diagnostic' or labels['method'] != rebuild.raw_replay.METHOD
            or labels['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Original historical observations changed')
    metadata = {tuple(r['key']) for r in history['records']['metadata_taxi']}
    release = read_archive(paths.data/'train.json.zip', 'train.json', ARCHIVES['train'])
    model = joblib.load(parser)['routes']
    extractor = trial.trial.prior.VenueEvidence(model['places'], model['vocab'])
    patterns = trial.trial.old.prior.consensus.patterns(extractor.venue_counts)

    def score(view, row):
        key, turn = row['key']
        messages = release[key.split(':', 1)[1]]['messages'] if (key, turn) in metadata else ()
        if bool(route.past_tags(messages, turn)) != ((key, turn) in metadata):
            raise ValueError('The public metadata interface changed')
        return frame(view, row, messages, extractor, patterns)

    groups = rebuild.scored_cohorts(paths, history, labels, score)
    family, outcomes = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                'primary': METHODS[-1], 'family': family, 'methods': METHODS, 'results': outcomes, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
