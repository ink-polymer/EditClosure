"""Replay the spelling safeguard on the locked, previously scored route inputs."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_paid_spelling as experiment
from . import benchmark_edit_closure_route_rebuild as rebuild


prior = rebuild.frozen
CONTROL = experiment.METHODS[0]
CONTROLS = (CONTROL, *prior.CONTROLS)
ARTIFACTS = prior.ARTIFACTS


def summarize(groups):
    family = 2 * len(groups) * len(CONTROLS)
    results = {}
    for group, rows in groups.items():
        score = np.asarray([r['scores'][1] for r in rows])
        control = np.asarray([[r['controls'][m] for m in CONTROLS] for r in rows])
        denom = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        diff = score[:, None] - control
        diff[np.abs(diff) < 1e-12] = 0.
        bands = experiment.prior.current.upstream.previous.old.intervals(rows, diff, family)
        evidence = {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'endpoints': int(denom[1]),
                    'percent': (100. * score.sum(axis=0) / denom).tolist(),
                    'control_percent': dict(zip(CONTROLS, (100. * control.sum(axis=0) / denom).tolist(), strict=True)),
                    'contrasts': {name: bands[:, i].T.tolist() for i, name in enumerate(CONTROLS)},
                    'guarded': [r['key'] for r in rows if r['guarded_mass'] > 0],
                    'clean_changes': [r['key'] for r in rows if r['clean'][0] != r['clean'][1]]}
        results[group] = evidence
        print(group, evidence['percent'], evidence['contrasts'][CONTROL], 'protected', evidence['guarded'], flush=True)
    return family, results


def run(paths):
    read = rebuild.upstream.read_json
    ready = read(paths.ready)
    checkpoint = paths.prior_history.with_name('freeze.json')
    if (ready['stage'] != 'development' or ready['source'] != sha(experiment.__file__)
            or ready['implementation'] != sha(experiment.spelling.__file__) or ready['methods'] != list(experiment.METHODS)
            or ready['inputs']['parser'] != sha(paths.artifact/'parser.joblib')
            or ready['inputs']['reference'] != sha(paths.reference)
            or ready['inputs']['frozen'] != read(checkpoint)['inputs']['ready']
            or sum(r['frames'] for r in ready['results'].values()) != 356):
        raise ValueError('Expected a frozen train and development spelling safeguard')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'rebuild': sha(rebuild.__file__), 'implementation': ready['implementation'],
                         'methods': experiment.METHODS, 'controls': CONTROLS, 'cohorts': prior.prior.COHORTS,
                         'inputs': {key: sha(getattr(paths, key)) for key in ARTIFACTS}})
    history, labels = map(read, (paths.prior_history, paths.archive))
    if (history['stage'] != 'historical_diagnostic' or history['primary'] != CONTROL or history['freeze'] != sha(checkpoint)
            or labels['stage'] != 'historical_diagnostic' or labels['method'] != rebuild.raw_replay.METHOD
            or labels['freeze'] != sha(paths.archive.with_name('freeze.json'))):
        raise ValueError('Expected the audited history and pinned labels')
    vocab = joblib.load(paths.artifact/'parser.joblib')['routes']['vocab']
    patterns = experiment.prior.consensus.patterns(vocab)

    def score(view, baseline):
        if set(baseline['controls']) != set(CONTROLS[1:]):
            raise ValueError('The frozen control matrix changed')
        result = experiment.score(view, baseline, vocab, patterns)
        result['controls'] = {CONTROL: baseline['scores'][1], **baseline['controls']}
        return result

    groups = rebuild.scored_cohorts(paths, history, labels, score)
    family, results = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze), 'family': family,
                 'methods': experiment.METHODS, 'results': results, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'artifact', *ARTIFACTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
