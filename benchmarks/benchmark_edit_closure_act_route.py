"""Test source-safe route completion using matched public prior-act and text evidence."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_transport_public_guard as prior
from . import edit_closure_act_route as chosen
from .edit_closure_crosswoz import ARCHIVES
from .edit_closure_open_replan import materialize
from .edit_closure_route_recovery import visible_routes
from .edit_closure_source_cohort import read_archive


trial = prior.trial
METHODS = ('protected_baseline', 'text_exact', 'act_exact', 'text_shared_write', 'act_shared_write')
INPUTS = ('guarded', 'baseline', 'capture', 'parser')


def frame(view, row, messages, mode, extractor, patterns):
    sources, prefix, fields, _ = view
    turn = row['key'][1]
    stamps = chosen.past_tags(messages, turn) if mode else frozenset()
    if bool(stamps) != row['marker']:
        raise ValueError('Act types changed the original public transport interface')
    tagged = chosen.tagged_route(prefix, turn, stamps)
    if mode:
        # Independently rederive what the original route overlay saw from type-only messages.
        text_turns = [{'turn_id': str(t), 'speaker': 'USER' if u else 'SYSTEM', 'utterance': text} for t, u, text in prefix]
        public_acts = [{'dialog_act': ((None, 'Taxi'),) if t in stamps else ()} for t, _, _ in prefix]
        old = visible_routes({'turns': text_turns}, public_acts).get(turn)
        if old != (tagged[2] if tagged else None):
            raise ValueError('Reconstructed act route differs from the original overlay')
    text = trial.choice.names.route.normalized_route(prefix, turn)
    updated = chosen.selected_route(prefix, text, tagged)
    transport = trial.intent.analyze(prefix, station_queries=True, require_reply=True)
    if not stamps and transport.transit is not None and not transport.explicit_taxi:
        text = updated = None
    lines = {t: trial.old.canonical(s) for t, _, s in prefix}
    first, second = (chosen.exact_witnesses(r, fields, lines) for r in (text, updated))
    scores = np.zeros((len(METHODS), 2))
    fix, loss, edits = (np.zeros_like(scores) for _ in range(3))
    clean, trace, total = None, [], 0.
    read = tuple(row['read'])
    probe = trial.old.prior.current.upstream.previous.observed_score
    events = trial.events(view, tuple(row['key']), extractor, patterns)
    for event, base in prior.guarded_plans(events, bool(stamps), trial.METHODS.index('offered_venue')):
        if event.field != read or event.field[1] >= turn:
            raise ValueError('A candidate changed the original one-read address')
        versions = (base, chosen.replan(event, base, text, first, lines), chosen.replan(event, base, updated, second, lines),
                    chosen.replan(event, base, text, first, lines, shared_write=True),
                    chosen.replan(event, base, updated, second, lines, shared_write=True))
        points = np.asarray([probe(p, event, event.response, sources) for p in versions])
        metadata = [chosen.public.source_signature(p.world) for p in versions]
        if any(a >= 0 and a != b for new in metadata[1:] for a, b in zip(metadata[0], new, strict=True)):
            raise ValueError('Existing source category changed before scoring')
        if (points[:, 1] < points[0, 1]).any():
            raise ValueError('An observed source regression escaped the structural check')
        output = [p.render(materialize(p.world, read, event.response)) for p in versions]
        if output[1][:3] != output[0][:3] or output[2][:3] != output[0][:3]:
            raise ValueError('A route-only arm modified an unrelated venue')
        scores += event.weight * points
        fix += event.weight * np.maximum(points - points[0], 0.)
        loss += event.weight * np.maximum(points[0] - points, 0.)
        edits[:, 0] += event.weight * np.asarray([v != output[0] for v in output])
        edits[:, 1] += event.weight * np.asarray([v != metadata[0] for v in metadata])
        total += event.weight
        if event.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate factual observation')
            clean = points.tolist()
        if (points != points[0]).any() or (event.clean is not None and any(v != output[0] for v in output)):
            trace.append({'response': event.response, 'weight': event.weight, 'clean': event.clean is not None,
                          'scores': points.tolist(), 'source': metadata, 'values': output,
                          'plan': [v.world.plan for v in versions]})
    if abs(total - 1.) > 1e-12 or clean is None or clean[0] != row['clean']:
        raise ValueError('Original response distribution changed')
    np.testing.assert_allclose(scores[0], row['score'], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(scores - scores[0], fix - loss, atol=1e-12, rtol=0.)
    return {'key': row['key'], 'read': row['read'], 'endpoints': row['endpoints'], 'scores': scores.tolist(),
            'fix': fix.tolist(), 'loss': loss.tolist(), 'edits': edits.tolist(), 'clean': clean, 'trace': trace,
            'act': tagged, 'text': text, 'selected': updated, 'exact_anchors': second}


def run(paths):
    read = trial.old.prior.current.upstream.upstream.read_json
    guarded, before = map(read, (paths.guarded, paths.baseline))
    identity = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (guarded['stage'] != 'development' or guarded['source'] != sha(prior.__file__) or guarded['inputs']['candidate'] != identity['baseline']
            or before['source'] != sha(trial.__file__) or any(guarded['inputs'][k] != identity[k] for k in ('capture', 'parser'))):
        raise ValueError('Expected the same protected decoder and pinned development branch inputs')
    raw = read_archive(paths.data/'val.json.zip', 'val.json', ARCHIVES['val'])
    model = joblib.load(paths.parser)['routes']
    extractor = trial.prior.VenueEvidence(model['places'], model['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    views = joblib.load(paths.capture)['frames']
    groups = {}
    for k, rows in guarded['records'].items():
        selected = []
        for r in rows:
            key = tuple(r['key'])
            selected.append(frame(views.pop(key), r, raw[key[0].split(':', 1)[1]]['messages'], k == 'metadata', extractor, patterns))
        groups[k] = selected
        den = np.asarray((len(selected), sum(r['endpoints'] for r in selected)))
        counts = Counter('tagged_route' for r in selected if r['act'] is not None)
        counts['new_pair'] = sum(r['selected'] != r['text'] for r in selected)
        points = 100. * np.sum([r['scores'] for r in selected], axis=0) / den
        print(k, dict(counts), dict(zip(METHODS, points.tolist(), strict=True)), flush=True)
    if views or {k: len(v) for k, v in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The original development frame roster changed')
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(chosen.__file__),
                               'inputs': identity, 'methods': METHODS, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
