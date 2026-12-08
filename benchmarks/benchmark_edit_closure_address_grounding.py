"""Replay grounded nonpaid assignments on the pinned five-slot development frames."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_paid_spelling as old
from . import edit_closure_address_grounding as fix
from .edit_closure_open_replan import materialize, opening
from .edit_closure_venue_evidence import VenueEvidence


choice = old.choice
METHODS = ('spelling_guard', 'shared_route', 'shared_and_venue', 'alias_guard', 'same_category_rebind')
INPUTS = ('development', 'capture', 'capture_manifest', 'parser')


def frame(view, expected, extractor, patterns):
    sources, prefix, fields, branches = view
    turn = expected['key'][1]
    paid = tuple(expected['read'])
    lines = {t: old.canonical(text) for t, _, text in prefix}
    if prefix[-1][0] != turn or paid not in fields or any(t >= turn or t not in lines for _, t in fields):
        raise ValueError('The bound address is not in the causal frame')
    request = choice.names.route.normalized_route(prefix, turn)
    witness = choice.names.route.witnesses(request, prefix, fields, paid, turn)
    accepted = choice.explicit_venues(prefix, fields, paid, lines)
    allowed = fix.evidence(prefix, fields, extractor)
    name, _ = old.prior.consensus.proposals(prefix, paid, request, extractor.venue_counts, patterns)
    probe = old.prior.current.upstream.previous.observed_score
    scores, changes = np.zeros((len(METHODS), 2)), np.zeros((len(METHODS), 4))
    clean, trace, mass = None, [], 0.
    for row, initial, evidence, proofs in branches:
        if row.field != paid:
            raise ValueError('Repair was offered a different read address')
        base = old.prior.current.upstream.previous.old.baseline.replan(row, initial, prefix, evidence, proofs)
        for event, *plans in choice.cases(row, base, request, witness, prefix, fields, accepted, lines):
            fixed = old.spelling.correct(event, plans[-1], name, lines)
            safe = fix.correct(event, fixed, lines, allowed, request, grounded_venues=True)
            variants = (fixed, fix.correct(event, fixed, lines, allowed, request, grounded_venues=False),
                        fix.correct(event, fixed, lines, allowed, request, grounded_venues=True, protect_alias=False),
                        safe, fix.rebind_route(event, safe, request, lines, fields))
            if any(p.world.plan != fixed.world.plan for p in variants[:-1]) or any(opening(p.world) != opening(fixed.world) for p in variants):
                raise ValueError('Re-estimation changed the read dependency or address plan')
            if any(fix.names.public.source_signature(p.world) != fix.names.public.source_signature(fixed.world) for p in variants):
                raise ValueError('Re-estimation changed the source category')
            points = np.asarray([probe(p, event, event.response, sources) for p in variants])
            answers = [p.render(materialize(p.world, paid, event.response)) for p in variants]
            if (points[:, 1] != points[0, 1]).any():
                raise ValueError('Re-estimation changed COPY source counts')
            edits = np.asarray([sum(a != b for a, b in zip(answers[0], state, strict=True)) for state in answers])
            changes += event.weight * np.column_stack((edits > 0, edits > 1, points[:, 0] > points[0, 0], points[:, 0] < points[0, 0]))
            scores += event.weight * points
            mass += event.weight
            if event.clean is not None:
                if clean is not None:
                    raise ValueError('Duplicate clean observation')
                clean = points.tolist()
            if edits.max() and (event.clean is not None or np.any(points[:, 0] != points[0, 0])):
                trace.append({'observed': event.response, 'weight': event.weight, 'clean': event.clean is not None,
                              'address_plan': fixed.world.plan, 'final_plan': variants[-1].world.plan,
                              'answers': answers, 'correct': points[:, 0].tolist()})
    if abs(mass - 1.) > 1e-12 or clean is None or clean[0] != expected['clean'][-1]:
        raise ValueError('Clean or noisy input changed across the matched replay')
    np.testing.assert_allclose(scores[0], expected['scores'][-1], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(scores[:, 0] - scores[0, 0], changes[:, 2] - changes[:, 3], atol=1e-12, rtol=0.)
    return {'key': expected['key'], 'read': paid, 'endpoints': expected['endpoints'], 'scores': scores.tolist(),
            'clean': clean, 'changes': changes.tolist(), 'trace': trace}


def run(paths):
    read = old.prior.current.upstream.upstream.read_json
    frozen, manifest = map(read, (paths.development, paths.capture_manifest))
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    if (frozen['stage'] != 'development' or frozen['source'] != sha(old.__file__) or frozen['implementation'] != sha(old.spelling.__file__)
            or any(frozen['inputs'][k] != inputs[k] for k in ('capture', 'parser')) or manifest['capture'] != inputs['capture']):
        raise ValueError('Expected the previous five-slot development ledger and pinned branches')
    model = joblib.load(paths.parser)['routes']
    extractor = VenueEvidence(model['places'], model['vocab'])
    patterns = old.prior.consensus.patterns(extractor.venue_counts)
    views = joblib.load(paths.capture)['frames']
    data = {group: [frame(views.pop(tuple(row['key'])), row, extractor, patterns) for row in rows]
            for group, rows in frozen['records'].items()}
    if views or {g: len(rows) for g, rows in data.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The original development roster changed')
    for group, records in data.items():
        percent = 100. * np.mean([np.asarray(r['scores'])[:, 0] for r in records], axis=0)
        changes = np.sum([r['changes'] for r in records], axis=0)
        clean = Counter(m for row in records for m, v in zip(METHODS[1:], row['clean'][1:], strict=True) if v[0] > row['clean'][0][0])
        print(group, percent.tolist(), 'change, shared, fix, loss', changes.tolist(), 'clean fixes', dict(clean), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(fix.__file__),
                               'inputs': inputs, 'methods': METHODS, 'records': data})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for arg in (*INPUTS, 'output'):
        cli.add_argument('--' + arg.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
