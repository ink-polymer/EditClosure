"""Replay a source-safe route candidate with the original public-act interface."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_act_route as trial
from . import benchmark_edit_closure_transport_intent_replay as earlier
from .edit_closure_crosswoz import ARCHIVES
from .edit_closure_source_cohort import read_archive


rebuild = earlier.rebuild
PRIMARY = 'act_shared_write'
CONTROLS = ('protected_baseline', 'text_shared_write', *earlier.CONTROLS)
ARTIFACTS = (*earlier.ARTIFACTS, 'transport_history', 'guarded_dev')


def summarize(groups):
    family = 2 * len(groups) * len(CONTROLS)
    selected = trial.METHODS.index(PRIMARY)
    output = {}
    for group, rows in groups.items():
        scores = np.asarray([r['scores'][selected] for r in rows])
        controls = np.asarray([[r['controls'][k] for k in CONTROLS] for r in rows])
        diff = scores[:, None] - controls
        diff[np.abs(diff) < 1e-12] = 0.
        bands = earlier.intervals(rows, diff, family)
        denom = [len(rows), sum(r['endpoints'] for r in rows)]
        result = {'frames': denom[0], 'endpoints': denom[1], 'percent': (100. * scores.sum(axis=0) / denom).tolist(),
                  'contrasts': dict(zip(CONTROLS, bands.transpose(1, 2, 0).tolist(), strict=True)),
                  'fixes': [r['key'] for r in rows if any(v > 1e-12 for v in r['fix'][selected])],
                  'losses': [r['key'] for r in rows if any(v > 1e-12 for v in r['loss'][selected])]}
        output[group] = result
        print(group, result['percent'], result['contrasts'][CONTROLS[0]], 'fix/loss', len(result['fixes']), len(result['losses']), flush=True)
    return family, output


def run(paths):
    read = rebuild.upstream.read_json
    ready = read(paths.ready)
    parent = paths.transport_history.with_name('freeze.json')
    locked = read(parent)
    selected = trial.METHODS.index(PRIMARY)
    if (ready['stage'] != 'development' or ready['source'] != sha(trial.__file__) or ready['implementation'] != sha(trial.chosen.__file__)
            or ready['inputs']['guarded'] != sha(paths.guarded_dev) or ready['inputs']['parser'] != sha(paths.artifact/'parser.joblib')
            or ready['inputs']['baseline'] != locked['inputs']['ready'] or ready['methods'] != list(trial.METHODS)
            or sum(map(len, ready['records'].values())) != 356):
        raise ValueError('Expected the frozen development and transport inputs')
    for rows in ready['records'].values():
        if any(any(v > 1e-12 for v in r['loss'][selected]) for r in rows) or not any(r['fix'][selected][0] > 1e-12 for r in rows):
            raise ValueError('The route repair did not meet its development regression check')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'rebuild': sha(rebuild.__file__), 'implementation': ready['implementation'],
                         'cohorts': locked['cohorts'], 'primary': PRIMARY, 'controls': CONTROLS,
                         'inputs': {k: sha(getattr(paths, k)) for k in ARTIFACTS}})
    transport, route, labels = map(read, (paths.transport_history, paths.address_history, paths.archive))
    if (transport['stage'] != 'historical_diagnostic' or route['stage'] != 'historical_diagnostic'
            or transport['primary'] != earlier.PRIMARY or transport['freeze'] != sha(parent)
            or locked['inputs']['address_history'] != sha(paths.address_history)
            or labels['stage'] != 'historical_diagnostic' or labels['method'] != rebuild.raw_replay.METHOD
            or labels['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Historical controls and fixed labels do not match the frozen input')
    index = {tuple(row['key']): (name, row) for name, rows in transport['records'].items() for row in rows}
    release = read_archive(paths.data/'train.json.zip', 'train.json', ARCHIVES['train'])
    model = joblib.load(paths.artifact/'parser.joblib')['routes']
    extractor = trial.trial.prior.VenueEvidence(model['places'], model['vocab'])
    patterns = trial.trial.old.prior.consensus.patterns(extractor.venue_counts)
    fitted = trial.trial.METHODS.index(earlier.PRIMARY)

    def score(view, baseline):
        group, row = index.pop(tuple(baseline['key']))
        cue = group == 'metadata_taxi'
        messages = release[row['key'][0].split(':', 1)[1]]['messages'] if cue else ()
        marker = bool(trial.chosen.past_tags(messages, row['key'][1]))
        if cue != marker or row['read'] != baseline['read'] or row['endpoints'] != baseline['endpoints']:
            raise ValueError('The original metadata or one-read identities changed')
        protected = {'key': row['key'], 'read': row['read'], 'endpoints': row['endpoints'], 'marker': marker,
                     'score': row['scores'][0 if marker else fitted], 'clean': row['clean'][0 if marker else fitted]}
        result = trial.frame(view, protected, messages, cue, extractor, patterns)
        result['controls'] = {'protected_baseline': protected['score'], 'text_shared_write': result['scores'][3], **row['controls']}
        if set(result['controls']) != set(CONTROLS):
            raise ValueError('The prior control roster changed')
        return result

    groups = rebuild.scored_cohorts(paths, route, labels, score)
    if index:
        raise ValueError('The historical roster changed')
    family, outcomes = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                  'family': family, 'primary': PRIMARY, 'methods': trial.METHODS, 'results': outcomes, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
