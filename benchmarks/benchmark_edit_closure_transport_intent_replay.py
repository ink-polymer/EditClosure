"""Rebuild archived five-slot cohorts after freezing the transport-intent repair."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_transport_intent as trial
from . import benchmark_edit_closure_address_grounding_replay as old
from .results.edit_closure_directed_endpoints_20261124.verify import intervals


rebuild = old.rebuild
PRIMARY = 'offered_venue'
CONTROLS = ('address_grounded', *old.CONTROLS)
ARTIFACTS = (*old.ARTIFACTS, 'address_history')


def summarize(all_rows, selected):
    family = len(all_rows) * len(CONTROLS) * 2
    outcomes = {}
    for group, rows in all_rows.items():
        score = np.asarray([r['scores'][selected] for r in rows])
        controls = np.asarray([[r['controls'][k] for k in CONTROLS] for r in rows])
        delta = score[:, None] - controls
        delta[np.abs(delta) < 1e-12] = 0.
        band = intervals(rows, delta, family)
        denominator = np.array([len(rows), sum(r['endpoints'] for r in rows)])
        report = {'frames': len(rows), 'endpoints': int(denominator[1]), 'percent': (100. * score.sum(axis=0) / denominator).tolist(),
                  'contrasts': dict(zip(CONTROLS, band.transpose(1, 2, 0).tolist(), strict=True)),
                  'fix_frames': [r['key'] for r in rows if any(x > 1e-12 for x in r['fix'][selected])],
                  'loss_frames': [r['key'] for r in rows if any(x > 1e-12 for x in r['loss'][selected])]}
        outcomes[group] = report
        print(group, report['percent'], report['contrasts'][CONTROLS[0]], 'fix/loss', len(report['fix_frames']), len(report['loss_frames']), flush=True)
    return family, outcomes


def run(paths):
    read = rebuild.upstream.read_json
    ready = read(paths.ready)
    anchor = paths.address_history.with_name('freeze.json')
    frozen = read(anchor)
    selected = trial.METHODS.index(PRIMARY)
    if (ready['stage'] != 'development' or ready['source'] != sha(trial.__file__) or ready['implementation'] != sha(trial.intent.__file__)
            or ready['methods'] != list(trial.METHODS) or ready['inputs']['parser'] != sha(paths.artifact/'parser.joblib')
            or ready['inputs']['baseline'] != frozen['inputs']['ready'] or ready['inputs']['reference'] != sha(paths.reference)
            or sum(map(len, ready['records'].values())) != 356 or ready['train']['counts']['transit_only_active'] != 0):
        raise ValueError('Expected the fixed development input and the transport safety audit')
    dev = [r for rows in ready['records'].values() for r in rows]
    if any(any(v > 1e-12 for v in r['loss'][selected]) for r in dev) or not any(r['fix'][selected][0] > 1e-12 for r in dev):
        raise ValueError('The selected transport repair did not pass development regression checks')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'rebuild': sha(rebuild.__file__), 'implementation': ready['implementation'],
                         'methods': trial.METHODS, 'primary': PRIMARY, 'controls': CONTROLS,
                         'cohorts': frozen['cohorts'], 'inputs': {k: sha(getattr(paths, k)) for k in ARTIFACTS}})
    history, labels = map(read, (paths.address_history, paths.archive))
    if (history['stage'] != 'historical_diagnostic' or history['primary'] != old.PRIMARY or history['freeze'] != sha(anchor)
            or labels['stage'] != 'historical_diagnostic' or labels['method'] != rebuild.raw_replay.METHOD
            or labels['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Historical baseline inputs or labels changed')
    model = joblib.load(paths.artifact/'parser.joblib')['routes']
    extractor = trial.prior.VenueEvidence(model['places'], model['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)

    def score(view, previous):
        if set(previous['controls']) != set(CONTROLS[1:]):
            raise ValueError('Expected the pinned original control matrix')
        row = trial.frame(view, previous, extractor, patterns)
        row['controls'] = {CONTROLS[0]: previous['scores'][trial.OLD_COLUMN], **previous['controls']}
        return row

    groups = rebuild.scored_cohorts(paths, history, labels, score)
    family, impacts = summarize(groups, selected)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze), 'family': family,
                   'primary': PRIMARY, 'methods': trial.METHODS, 'results': impacts, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
