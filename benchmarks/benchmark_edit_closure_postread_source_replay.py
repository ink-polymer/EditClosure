"""Replay the fixed post-read source policy on the already-scored English frames."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_postread_source as development
from . import benchmark_edit_closure_venue_alias_replay as previous


PRIMARY = 'typed_peer_route'
CONTROLS = (*previous.CONTROLS, previous.PRIMARY)
ARTIFACTS = (*previous.ARTIFACTS, 'candidate_dev', 'venue_history')


def summarize(groups):
    family = len(groups) * len(CONTROLS) * 2
    result = {}
    for group, rows in groups.items():
        counts = [len(rows), sum(r['endpoints'] for r in rows)]
        scores = np.array([r['scores'] for r in rows])
        controls = np.array([[r['controls'][k] for k in CONTROLS] for r in rows])
        diff = scores[:, -1:] - controls
        diff[np.abs(diff) < 1e-12] = 0.
        intervals = previous.screen.prior.intervals(rows, diff, family).transpose(1, 2, 0)
        out = {'accuracy': (100. * scores[:, -1].sum(axis=0) / counts).tolist(),
               'controls': dict(zip(CONTROLS, (100. * controls.sum(axis=0) / counts).tolist(), strict=True)),
               'contrasts': dict(zip(CONTROLS, intervals.tolist(), strict=True)),
               'fix': np.sum([r['fix'][-1] for r in rows], axis=0).tolist(),
               'loss': np.sum([r['loss'][-1] for r in rows], axis=0).tolist(),
               'changed': [r['key'] for r in rows if any(x > 0. for x in (*r['fix'][-1], *r['loss'][-1]))],
               'clean_fix': np.sum([np.maximum(np.subtract(r['clean'][-1], r['clean'][0]), 0) for r in rows], axis=0).tolist(),
               'clean_loss': np.sum([np.maximum(np.subtract(r['clean'][0], r['clean'][-1]), 0) for r in rows], axis=0).tolist()}
        result[group] = out
        print(group, out['accuracy'], out['contrasts'][previous.PRIMARY], 'repairs', out['fix'],
              'losses', out['loss'], flush=True)
    return family, result


def run(paths):
    read = previous.rebuild.upstream.read_json
    parent = paths.venue_history.with_name('freeze.json')
    locked, ready, trained = map(read, (parent, paths.candidate_dev, paths.catalog))
    inputs = {k: sha(getattr(paths, k)) for k in ARTIFACTS}
    parser = paths.artifact/'parser.joblib'
    if (any(inputs[k] != locked['inputs'][k] for k in previous.ARTIFACTS)
            or locked['source'] != sha(previous.__file__) or locked['parser'] != sha(parser)
            or tuple(locked['controls']) != previous.CONTROLS or locked['primary'] != previous.PRIMARY
            or ready['stage'] != 'development' or ready['source'] != sha(development.__file__)
            or ready['implementation'] != sha(development.candidate.__file__)
            or ready['inputs']['development'] != inputs['screen'] or ready['inputs']['act_dev'] != inputs['act_dev']
            or ready['inputs']['parser'] != sha(parser) or ready['inputs']['catalog'] != inputs['catalog']
            or ready['inputs']['rankers'] != inputs['venues'] or ready['methods'] != list(development.METHODS)
            or {k: len(v) for k, v in ready['records'].items()} != {'ordinary': 218, 'metadata': 138}):
        raise ValueError('Expected the unchanged historical protocol and screened development model')
    print('Locked', PRIMARY, 'before loading historical labels', flush=True)
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'screen': sha(development.__file__),
                         'implementation': sha(development.candidate.__file__), 'parent': sha(parent),
                         'parser': sha(parser), 'primary': PRIMARY, 'controls': CONTROLS,
                         'cohorts': locked['cohorts'], 'inputs': inputs})
    historical, act = (json.loads(decompress(p.read_bytes())) for p in (paths.venue_history, paths.act_history))
    labels = read(paths.archive)
    if (historical['stage'] != 'historical_diagnostic' or historical['freeze'] != sha(parent)
            or historical['primary'] != previous.PRIMARY or historical['records'].keys() != locked['cohorts'].keys()
            or act['stage'] != 'historical_diagnostic' or act['records'].keys() != locked['cohorts'].keys()
            or labels['stage'] != 'historical_diagnostic' or labels['method'] != previous.rebuild.raw_replay.METHOD
            or labels['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Expected the original archived observations')
    act_rows = {tuple(r['key']): r for rows in act['records'].values() for r in rows}
    metadata = {tuple(r['key']) for r in historical['records']['metadata_taxi']}
    release = previous.read_archive(paths.data/'train.json.zip', 'train.json', previous.ARCHIVES['train'])
    config = joblib.load(parser)['routes']
    extractor = previous.trial.prior.VenueEvidence(config['places'], config['vocab'])
    patterns = previous.trial.old.prior.consensus.patterns(extractor.venue_counts)
    models, catalog = joblib.load(paths.venues)['models'], trained['catalog']

    def score(view, row):
        key = tuple(row['key'])
        turn = key[1]
        _, prefix, fields, _ = view
        enabled = key in metadata
        messages = release[key[0].split(':', 1)[1]]['messages'] if enabled else ()
        route, trial = previous.route, previous.trial
        stamps = route.past_tags(messages, turn)
        tagged = route.tagged_route(prefix, turn, stamps)
        request = route.selected_route(prefix, trial.choice.names.route.normalized_route(prefix, turn), tagged)
        intent = trial.intent.analyze(prefix, station_queries=True, require_reply=True)
        if not stamps and intent.transit is not None and not intent.explicit_taxi:
            request = None
        lines = {t: trial.old.canonical(line) for t, _, line in prefix}
        anchors = route.exact_witnesses(request, fields, lines)
        act_row = act_rows.pop(key)
        if (enabled != bool(stamps) or row['read'] != act_row['read'] or row['endpoints'] != act_row['endpoints']
                or json.loads(json.dumps([tagged, request, anchors])) != [act_row[k] for k in ('act', 'selected', 'exact_anchors')]):
            raise ValueError(f'Causal route inputs changed at {key}')
        scored = development.frame(view, act_row, row, enabled, extractor, patterns, models, catalog)
        scored['controls'] = {**row['controls'], previous.PRIMARY: row['scores'][-1]}
        if set(scored['controls']) != set(CONTROLS):
            raise ValueError('The matched control roster changed')
        return scored

    groups = previous.rebuild.scored_cohorts(paths, historical, labels, score)
    if act_rows:
        raise ValueError('Some original historical frames were omitted')
    family, result = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                'primary': PRIMARY, 'family': family, 'methods': development.METHODS, 'summary': result, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
