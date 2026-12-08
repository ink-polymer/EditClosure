"""Check name conservation on the same pinned development inputs only."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_act_route as prior
from . import edit_closure_act_alias_guard as guard


route = prior.chosen
trial = prior.trial


def run(paths):
    data = paths.development.read_bytes()
    old = json.loads(gzip.decompress(data) if paths.development.suffix == '.gz' else data)
    artifacts = {k: sha(getattr(paths, k)) for k in ('development', 'capture', 'parser')}
    if (old['source'] != sha(prior.__file__) or old['implementation'] != sha(route.__file__)
            or any(old['inputs'][name] != artifacts[name] for name in ('capture', 'parser'))):
        raise ValueError('Expected the archived act-route implementation, reader and branch ledger')
    parser = joblib.load(paths.parser)['routes']
    extractor = trial.prior.VenueEvidence(parser['places'], parser['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    frames = joblib.load(paths.capture)['frames']
    groups = {}
    selected = prior.METHODS.index('act_shared_write')
    score = trial.old.prior.current.upstream.previous.observed_score
    for mode, rows in old['records'].items():
        records = []
        for row in rows:
            key = tuple(row['key'])
            view = frames.pop(key)
            lines = {t: trial.old.canonical(line) for t, _, line in view[1]}
            request = row['selected']
            fields = tuple(tuple(tuple(x) for x in a) for a in row['exact_anchors'])
            events = trial.events(view, key, extractor, patterns)
            total, clean, changed_p = np.zeros((3, 2)), None, 0.
            fix, loss = np.zeros(2), np.zeros(2)
            for event, baseline in prior.prior.guarded_plans(events, mode == 'metadata', trial.METHODS.index('offered_venue')):
                if event.field != tuple(row['read']):
                    raise ValueError('Alias protection changed the original paid field')
                expanded = route.replan(event, baseline, request, fields, lines, shared_write=True)
                fitted = guard.conserve(event, baseline, expanded)
                values = np.asarray([score(p, event, event.response, view[0]) for p in (baseline, expanded, fitted)])
                if values[2, 1] < values[0, 1]:
                    raise ValueError('Conserving the visible names lost a source category')
                total += event.weight * values
                fix += event.weight * np.maximum(values[2] - values[0], 0.)
                loss += event.weight * np.maximum(values[0] - values[2], 0.)
                changed_p += event.weight * (expanded != fitted)
                if event.clean is not None:
                    if clean is not None:
                        raise ValueError('Duplicate clean observation')
                    clean = values.tolist()
            np.testing.assert_allclose(total[:2], np.asarray(row['scores'])[[0, selected]], atol=1e-12, rtol=0.)
            assert clean is not None and clean[:2] == [row['clean'][0], row['clean'][selected]]
            records.append({'key': row['key'], 'read': row['read'], 'endpoints': row['endpoints'], 'scores': total.tolist(),
                            'fix': fix.tolist(), 'loss': loss.tolist(), 'clean': clean, 'changed_mass': changed_p})
        groups[mode] = records
        values = 100. * np.sum([r['scores'] for r in records], axis=0) / [len(records), sum(r['endpoints'] for r in records)]
        print(mode, len(records), values.tolist(), 'changed', sum(r['changed_mass'] for r in records), flush=True)
    if frames:
        raise ValueError('Some originally matched frames were skipped')
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(guard.__file__),
                               'inputs': artifacts, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('development', 'capture', 'parser', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
