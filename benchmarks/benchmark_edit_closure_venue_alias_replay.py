"""Rebuild already-scored English cohorts with the frozen venue alias decoder."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_act_alias_replay as old
from . import benchmark_edit_closure_venue_alias_decode as screen
from .edit_closure_crosswoz import ARCHIVES
from .edit_closure_source_cohort import read_archive


rebuild, route, trial = old.rebuild, old.route, old.trial.trial
PRIMARY = screen.METHODS[-1]
CONTROLS = (*old.CONTROLS, old.METHODS[-1])
ARTIFACTS = (*old.ARTIFACTS, 'catalog', 'screen', 'alias_history')


def summarize(groups):
    family = len(groups) * len(CONTROLS) * 2
    result = {}
    for group, rows in groups.items():
        scores = np.array([r['scores'] for r in rows])
        controls = np.array([[r['controls'][k] for k in CONTROLS] for r in rows])
        gap = scores[:, -1:] - controls
        gap[np.abs(gap) < 1e-12] = 0.
        bands = screen.prior.intervals(rows, gap, family).transpose(1, 2, 0).tolist()
        denom = [len(rows), sum(r['endpoints'] for r in rows)]
        outcome = {'percent': dict(zip(screen.METHODS, (100. * scores.sum(axis=0) / denom).tolist(), strict=True)),
                   'contrasts': dict(zip(CONTROLS, bands, strict=True)),
                   'fixes': [r['key'] for r in rows if r['changed_fixed_lost'][-1][1] > 1e-12],
                   'losses': [r['key'] for r in rows if r['changed_fixed_lost'][-1][2] > 1e-12]}
        result[group] = outcome
        print(group, outcome['percent'][PRIMARY], outcome['contrasts'][CONTROLS[-1]],
              'five-slot fix/loss', len(outcome['fixes']), len(outcome['losses']), flush=True)
    return family, result


def run(paths):
    read = rebuild.upstream.read_json
    open_gzip = lambda p: json.loads(decompress(p.read_bytes()))
    parent = paths.alias_history.with_name('freeze.json')
    locked, ready, trained = map(read, (parent, paths.screen, paths.catalog))
    inputs = {k: sha(getattr(paths, k)) for k in ARTIFACTS}
    parser = paths.artifact/'parser.joblib'
    for name in old.ARTIFACTS:
        if inputs[name] != locked['inputs'][name]:
            raise ValueError(f'The historical decoder input changed: {name}')
    if (locked['source'] != sha(old.__file__) or locked['controls'] != list(old.CONTROLS)
            or locked['parser'] != sha(parser) or ready['stage'] != 'development'
            or ready['source'] != sha(screen.__file__) or ready['implementation'] != sha(screen.decoder.__file__)
            or ready['inputs']['catalog'] != inputs['catalog'] or ready['inputs']['parser'] != sha(parser)
            or ready['inputs']['rankers'] != inputs['venues'] or ready['inputs']['alias_dev'] != inputs['ready']
            or trained['receipt']['reference'] != inputs['reference'] or tuple(ready['methods']) != screen.METHODS
            or {g: len(rows) for g, rows in ready['records'].items()} != {'ordinary': 218, 'metadata': 138}):
        raise ValueError('Expected the original data and frozen development candidate')
    for rows in ready['records'].values():
        if (any(r['changed_fixed_lost'][-1][2] > 1e-12 for r in rows)
                or not any(r['changed_fixed_lost'][-1][1] > 1e-12 for r in rows)):
            raise ValueError('The preselected method failed the development regression check')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'screen': sha(screen.__file__), 'implementation': sha(screen.decoder.__file__),
                         'parent': sha(parent), 'parser': sha(parser), 'cohorts': locked['cohorts'],
                         'primary': PRIMARY, 'controls': CONTROLS, 'inputs': inputs})
    historical, act = map(open_gzip, (paths.alias_history, paths.act_history))
    labels = read(paths.archive)
    if (historical['stage'] != 'historical_diagnostic' or historical['freeze'] != sha(parent)
            or historical['primary'] != old.METHODS[-1] or historical['records'].keys() != locked['cohorts'].keys()
            or act['stage'] != 'historical_diagnostic' or act['freeze'] != locked['parent']
            or labels['stage'] != 'historical_diagnostic' or labels['method'] != rebuild.raw_replay.METHOD
            or labels['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Expected the original matched historical observations')
    act_rows = {tuple(r['key']): r for rows in act['records'].values() for r in rows}
    metadata = {tuple(r['key']) for r in historical['records']['metadata_taxi']}
    release = read_archive(paths.data/'train.json.zip', 'train.json', ARCHIVES['train'])
    model = joblib.load(parser)['routes']
    extractor = trial.prior.VenueEvidence(model['places'], model['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    models, catalog = joblib.load(paths.venues)['models'], trained['catalog']

    def score(view, row):
        key = tuple(row['key'])
        turn = key[1]
        _, prefix, fields, _ = view
        enabled = key in metadata
        messages = release[key[0].split(':', 1)[1]]['messages'] if enabled else ()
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
            raise ValueError(f'The original causal route context changed at {key}')
        scored = screen.frame(view, act_row, row, enabled, extractor, patterns, models, catalog)
        scored['controls'] = {**row['controls'], old.METHODS[-1]: row['scores'][2]}
        if set(scored['controls']) != set(CONTROLS):
            raise ValueError('The matched control roster changed')
        return scored

    groups = rebuild.scored_cohorts(paths, historical, labels, score)
    if act_rows:
        raise ValueError('Some original historical frames were omitted')
    family, outcome = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                'primary': PRIMARY, 'family': family, 'methods': screen.METHODS, 'results': outcome, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
