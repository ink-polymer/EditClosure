"""Keep prior taxi state when the original interface carries an earlier public taxi act."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_transport_intent as trial
from .edit_closure_crosswoz import ARCHIVES
from .edit_closure_source_cohort import read_archive


def prior_taxi_act(messages, turn):
    return any(str(act[1]).casefold() == 'taxi' for msg in messages[:turn] for act in msg['dialog_act'])


def guarded_plans(events, taxi_act, selected):
    for event, plans in events:
        yield event, plans[0 if taxi_act else selected]


def run(paths):
    read = trial.old.prior.current.upstream.upstream.read_json
    archive = read(paths.candidate)
    lookup = {name: sha(getattr(paths, name)) for name in ('candidate', 'capture', 'parser')}
    if (archive['stage'] != 'development' or archive['source'] != sha(trial.__file__)
            or archive['implementation'] != sha(trial.intent.__file__)
            or any(archive['inputs'][k] != lookup[k] for k in ('capture', 'parser'))):
        raise ValueError('Expected the original transport development branches and decoder')
    raw = read_archive(paths.data/'val.json.zip', 'val.json', ARCHIVES['val'])
    model = joblib.load(paths.parser)['routes']
    extractor = trial.prior.VenueEvidence(model['places'], model['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    cursor = joblib.load(paths.capture)['frames']
    selected = trial.METHODS.index('offered_venue')
    probe = trial.old.prior.current.upstream.previous.observed_score
    groups = {}
    for group, rows in archive['records'].items():
        records = []
        for original in rows:
            dialog, turn = original['key']
            key = (dialog, turn)
            prior_mode = group == 'metadata' and prior_taxi_act(raw[dialog.split(':', 1)[1]]['messages'], turn)
            view = cursor.pop(key)
            public = trial.events(view, key, extractor, patterns)
            points = np.zeros(2)
            clean, n = None, 0
            for event, plan in guarded_plans(public, prior_mode, selected):
                if list(event.field) != original['read']:
                    raise ValueError('The existing public marker changed the paid read address')
                value = np.asarray(probe(plan, event, event.response, view[0]))
                points += event.weight * value
                n += 1
                if event.clean is not None:
                    if clean is not None:
                        raise ValueError('Duplicate factual read')
                    clean = value.tolist()
            old_expected = 0 if prior_mode else selected
            np.testing.assert_allclose(points, original['scores'][old_expected], atol=1e-12, rtol=0.)
            assert clean == original['clean'][old_expected]
            records.append({'key': original['key'], 'read': original['read'], 'endpoints': original['endpoints'],
                            'marker': prior_mode, 'responses': n, 'score': points.tolist(), 'clean': clean})
        groups[group] = records
        print(group, len(records), 'frames, public taxi activity at', sum(r['marker'] for r in records),
              'five-slot and source percent', (100. * np.sum([r['score'] for r in records], axis=0) /
                                               [len(records), sum(r['endpoints'] for r in records)]).tolist(), flush=True)
    if cursor or {k: len(v) for k, v in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The frozen development roster changed')
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': lookup,
                               'source_archive': ARCHIVES['val'], 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for option in ('data', 'candidate', 'capture', 'parser', 'output'):
        cli.add_argument('--' + option, type=Path, required=True)
    run(cli.parse_args())
