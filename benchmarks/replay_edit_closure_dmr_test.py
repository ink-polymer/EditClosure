"""Replicate the frozen DMR policy on the source-audited official test split."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_dmr as bench


FAMILY = 372 + 2*(bench.FAMILY-372)
original_lock = bench.lock


def test_lock(args):
    manifest, train, test, heldout = original_lock(args)
    return ({**manifest, 'heldout_split': 'official test; previously label-audited, no model selection',
             'replication_implementation': sha(__file__), 'primary_dev_lock': sha(args.primary/'lock.json'),
             'inputs_argument_mapping': {'dev': 'scored official test', 'test': 'disjoint official dev'}},
            train, test, heldout)


def primary_adjusted(args):
    prediction = bench.read(args.primary/'prediction-scores.json')
    prior_scores = bench.read(args.primary/'scores.json')
    if (prediction['lock'] != sha(args.primary/'lock.json') or prior_scores['lock'] != prediction['lock']
            or prior_scores['prediction_scores'] != sha(args.primary/'prediction-scores.json')):
        raise ValueError('Primary predictions or original scores changed')
    results = {}
    for group in bench.SLICES:
        results[group] = bench.paired([r for r in prediction['rows'] if group in r['slices']])
    atomic_json(args.output/'primary-with-replication-adjustment.json', {
        'family': FAMILY, 'draws': bench.DRAWS, 'metrics': bench.METRICS, 'channels': bench.CHANNELS,
        'primary_predictions': sha(args.primary/'prediction-scores.json'),
        'primary_original_scores': sha(args.primary/'scores.json'), 'subgroups': results}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('lock', 'predict', 'score', 'primary-adjusted'))
    for name in ('train', 'dev', 'test', 'fit', 'heads', 'cache', 'weights', 'output', 'primary'):
        cli.add_argument('--'+name, type=Path, required=name in ('output', 'primary'))
    args = cli.parse_args()
    with patch.object(bench, 'FAMILY', FAMILY), patch.object(bench, 'lock', test_lock):
        if args.stage == 'lock':
            args.output.mkdir(parents=True, exist_ok=True)
            atomic_json(args.output/'lock.json', test_lock(args)[0], replace=False)
        elif args.stage == 'predict':
            bench.predict(args)
        elif args.stage == 'score':
            bench.score(args)
        else:
            primary_adjusted(args)
