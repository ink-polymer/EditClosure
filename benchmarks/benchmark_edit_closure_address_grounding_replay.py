"""Replay the development-selected address-value repair on archived route cohorts."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_address_grounding as trial
from . import benchmark_edit_closure_paid_spelling_replay as previous


rebuild = previous.rebuild
PRIMARY = 'alias_guard'
CONTROLS = ('spelling_guard', *previous.CONTROLS)
ARTIFACTS = (*previous.ARTIFACTS, 'spelling_history')


def summarize(groups):
    family = len(groups) * len(CONTROLS) * 2
    selected = trial.METHODS.index(PRIMARY)
    results = {}
    for group, rows in groups.items():
        candidate = np.asarray([r['scores'][selected] for r in rows])
        matched = np.asarray([[r['controls'][m] for m in CONTROLS] for r in rows])
        diff = candidate[:, None] - matched
        diff[np.abs(diff) < 1e-12] = 0.
        bands = previous.experiment.prior.current.upstream.previous.old.intervals(rows, diff, family)
        denom = np.array((len(rows), sum(r['endpoints'] for r in rows)))
        report = {'frames': len(rows), 'endpoints': int(denom[1]), 'percent': (100. * candidate.sum(axis=0) / denom).tolist(),
                  'contrasts': {m: bands[:, i].T.tolist() for i, m in enumerate(CONTROLS)},
                  'fixes': [r['key'] for r in rows if r['changes'][selected][2] > 1e-12],
                  'losses': [r['key'] for r in rows if r['changes'][selected][3] > 1e-12],
                  'clean_fixes': [r['key'] for r in rows if r['clean'][selected][0] > r['clean'][0][0]],
                  'clean_losses': [r['key'] for r in rows if r['clean'][selected][0] < r['clean'][0][0]]}
        results[group] = report
        print(group, report['percent'], report['contrasts'][CONTROLS[0]], 'fix/loss', len(report['fixes']), len(report['losses']), flush=True)
    return family, results


def run(paths):
    read = rebuild.upstream.read_json
    ready = read(paths.ready)
    anchor = paths.spelling_history.with_name('freeze.json')
    last = read(anchor)
    if (ready['stage'] != 'development' or ready['source'] != sha(trial.__file__) or ready['implementation'] != sha(trial.fix.__file__)
            or ready['methods'] != list(trial.METHODS) or ready['inputs']['parser'] != sha(paths.artifact/'parser.joblib')
            or ready['inputs']['development'] != last['inputs']['ready'] or sum(map(len, ready['records'].values())) != 356):
        raise ValueError('Expected the frozen matched development and spelling controls')
    selected = trial.METHODS.index(PRIMARY)
    for group in ready['records'].values():
        if any(r['changes'][selected][3] > 1e-12 for r in group) or not any(r['changes'][selected][2] > 1e-12 for r in group):
            raise ValueError('The selected address repair did not pass its development regression check')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'rebuild': sha(rebuild.__file__), 'implementation': ready['implementation'],
                         'methods': trial.METHODS, 'primary': PRIMARY, 'controls': CONTROLS,
                         'cohorts': previous.prior.prior.COHORTS, 'inputs': {key: sha(getattr(paths, key)) for key in ARTIFACTS}})
    history, labels = map(read, (paths.spelling_history, paths.archive))
    if (history['stage'] != 'historical_diagnostic' or history['methods'] != list(previous.experiment.METHODS)
            or history['freeze'] != sha(anchor) or labels['stage'] != 'historical_diagnostic'
            or labels['method'] != rebuild.raw_replay.METHOD or labels['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Expected the archived spelling and labels on the same rosters')
    state = joblib.load(paths.artifact/'parser.joblib')['routes']
    extractor = trial.VenueEvidence(state['places'], state['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)

    def score(view, baseline):
        if set(baseline['controls']) != set(CONTROLS[1:]):
            raise ValueError('The control matrix changed')
        result = trial.frame(view, baseline, extractor, patterns)
        result['controls'] = {CONTROLS[0]: baseline['scores'][-1], **baseline['controls']}
        return result

    groups = rebuild.scored_cohorts(paths, history, labels, score)
    family, results = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze), 'family': family,
                 'methods': trial.METHODS, 'primary': PRIMARY, 'results': results, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
