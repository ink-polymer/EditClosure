"""Fit and record the alias catalog without loading development or test records."""

from argparse import ArgumentParser
from pathlib import Path

import joblib

from experiments.io import atomic_json, sha
from . import edit_closure_venue_alias_catalog as candidate
from .edit_closure_crosswoz import ARCHIVES, public_frames, read_split
from .edit_closure_venue_evidence import VenueEvidence


def run(paths):
    dialogues, acts, _ = read_split(paths.data, 'train')
    eligible = {d['dialogue_id']: set(public_frames(d, acts[d['dialogue_id']])) for d in dialogues}
    ids = {(key, t) for key, turns in eligible.items() for t in turns}
    training = joblib.load(paths.reference)['rows']['train']
    if len(ids) != len(training) or ids != {row['key'] for row in training}:
        raise ValueError('Alias mining must use the original supervised frames')
    parser = joblib.load(paths.parser)
    if parser['train']['release_sha'] != ARCHIVES['train']:
        raise ValueError('Original text reader was fitted to another release')
    original = parser['routes']
    extractor = VenueEvidence(original['places'], original['vocab'])
    catalog, seen = candidate.fit(dialogues, eligible, extractor)
    if seen != len(training):
        raise ValueError('Not all original supervised frames were consumed')
    receipt = {'frames': seen, 'dialogues': len(eligible), 'train_archive': ARCHIVES['train'],
               'reference': sha(paths.reference), 'parser': sha(paths.parser), 'checkpoint': parser['weight_sha'],
               'source': sha(__file__), 'implementation': sha(candidate.__file__), 'counts': candidate.coverage(catalog)}
    atomic_json(paths.output, {'receipt': receipt, 'catalog': catalog})
    print(receipt, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'reference', 'parser', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
