"""Evaluate endpoint feedback on the same frozen English single-read distribution."""

from argparse import ArgumentParser, Namespace
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_endpoint_feedback as feedback
from benchmarks.edit_closure_crosswoz import ARCHIVES, read_split
from benchmarks.edit_closure_entities import log_fields
from benchmarks.edit_closure_open_replan import opening
from benchmarks.edit_closure_open_spans import visible_prefix
from benchmarks.results.edit_closure_directed_endpoints_20261124.verify import intervals
from benchmarks.results.edit_closure_frozen_noise_20261125 import audit, replay as prior
from experiments.io import atomic_json, sha


PREVIOUS = Path(prior.__file__).parent/'open-names'
METHODS = ('original', 'shared_name', 'literal_value', 'literal_link', 'agreed_value', 'agreed_link')
FAMILY = 2 * len(METHODS[2:]) * 2 * 2


def training(data, paths, models):
    extractor = models[0]
    dialogues, acts, _ = read_split(data, 'train')
    old = {d['dialogue_id']: d for d in dialogues}
    rows = []
    snapshots = joblib.load(paths.reference)['rows']['train']
    for receipt in snapshots:
        key, turn = receipt['key']
        fields = receipt['fields']
        paid = fields[receipt['controls']['frozen']]
        prefix = visible_prefix(old[key], turn)
        request = audit.TRANSPORT.choice.names.route.normalized_route(prefix, turn)
        transport = audit.TRANSPORT.intent.analyze(prefix, station_queries=True, require_reply=True)
        if transport.transit is not None and not transport.explicit_taxi:
            request = None
        lines, options, _, _ = prior.claim(prefix, fields, paid, extractor)
        claim = feedback.witness(paid, request, fields, lines, options)
        if claim is None:
            continue
        role, name = claim
        source, = [step for step in old[key]['turns'] if step['turn_id'] == str(paid[1])]
        truth = dict(log_fields(source, acts[key][source['turn_id']]))[paid[0]]
        rows.append({'key': (key, turn), 'address': paid, 'role': role, 'name': name, 'actual_clean_read': truth})
    assert len(snapshots) == 1834
    result = {'frames': len(snapshots), 'claims': len(rows), 'exact': sum(r['name'] == r['actual_clean_read'] for r in rows),
              'distinct_dialogues': len({r['key'][0] for r in rows})}
    print('Original training address witness', result, flush=True)
    return {'summary': result, 'records': rows, 'release': ARCHIVES['train'], 'fields': sha(paths.reference)}


def frame(view, act, baseline, previous, metadata, models):
    assert all(act[k] == baseline[k] == previous[k] for k in ('key', 'read'))
    (labels, lines, _, normalized, options), events = audit.frame_context(view, act, metadata, models)
    paid = tuple(act['read'])
    vocabulary = models[0].venue_counts[paid[0]]
    names = feedback.shared
    closed = names.licensed(normalized, options, vocabulary, lines[paid[1]])
    public = closed or names.corroborated_open_name(normalized, options, vocabulary, paid, view[1], lines)
    proof = feedback.witness(paid, act['selected'], view[2], lines, options)
    mass, totals, clean = 0., np.zeros((len(METHODS), 2)), None
    gains = np.zeros((len(METHODS)-2, 2, 2))
    link_counts = [Counter() for _ in METHODS[2:]]
    trace = Counter()
    for event, original, earlier in events:
        expand = (public is not None and paid in original.world.plan) or (proof is not None and original.world.plan[paid[0]] == paid)
        if expand:
            observations = {value: audit.RATE/event.alphabet for value in event.alternatives}
            if event.clean is not None:
                observations[event.clean] = observations.get(event.clean, 0.) + (1.-audit.RATE)
        else:
            observations = {event.response: event.weight}
        assert abs(sum(observations.values())-event.weight) < 1e-12
        for observed, weight in observations.items():
            row = replace(event, response=observed)
            shared = names.apply(row, original, public, lines)
            results = [shared]
            for literal in (True, False):
                for bind in (False, True):
                    results.append(feedback.apply(row, shared, proof, lines, independent_only=literal, bind=bind))
            plans = [original, *results]
            states = [audit.project(plan, row, earlier) for plan in plans]
            signatures = [audit.ROUTE.public.source_signature(plan.world) for plan in plans]
            points = np.asarray([(int(all(hit)), copies) for hit, copies in
                                 (audit.score(value, plan, row, labels) for value, plan in zip(states, plans, strict=True))])
            assert signatures[0] == signatures[1]
            for i, (plan, types) in enumerate(zip(plans[2:], signatures[2:], strict=True)):
                assert opening(plan.world) in (None, paid)
                assert all(a == b or (j >= 3 and a == paid) for j, (a, b) in
                           enumerate(zip(plan.world.plan, shared.world.plan, strict=True)))
                assert all(a < 0 or a == b for a, b in zip(signatures[1], types, strict=True))
                protected = [j for j, atom in enumerate(shared.world.plan) if atom != paid]
                assert all(states[i+2][j] == states[1][j] for j in protected)
                for old, new, gold in zip(signatures[1], types, labels, strict=True):
                    if old != new:
                        kind = 'unlabeled' if gold < 0 else 'correct' if new == gold else 'wrong'
                        link_counts[i][kind] += weight
                gains[i, 0] += weight * np.maximum(points[i+2]-points[1], 0.)
                gains[i, 1] += weight * np.maximum(points[1]-points[i+2], 0.)
            mass += weight
            totals += weight*points
            if observed == event.clean:
                assert clean is None
                clean = points.tolist()
            if len(set(states[1:])) > 1 or len(set(signatures[1:])) > 1:
                tag = (tuple(states[1:]), tuple(signatures[1:]), tuple(tuple(map(int, p)) for p in points[1:]), observed == event.clean)
                trace[tag] += weight
    assert clean is not None and abs(mass-1.) < 1e-12 and clean[:2] == [baseline['clean'][0], previous['clean'][3]]
    np.testing.assert_allclose(totals[:2], [baseline['score'][0], previous['score'][3]], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(totals[2:]-totals[1], gains[:, 0]-gains[:, 1], atol=1e-12, rtol=0.)
    return {'key': act['key'], 'read': paid, 'endpoints': previous['endpoints'], 'proof': proof, 'scores': totals.tolist(),
            'clean': clean, 'fix_loss': gains.tolist(), 'added_sources': link_counts,
            'trace': [{'states': s, 'categories': c, 'scores': p, 'clean': clean, 'weight': weight}
                      for (s, c, p, clean), weight in trace.items()]}


def summarize(group, rows):
    scores = np.asarray([r['scores'] for r in rows])
    difference = (scores[:, 2:, None, :]-scores[:, None, :2, :]).reshape(len(rows), -1, 2)
    difference[np.abs(difference) < 1e-12] = 0.
    limits = intervals(rows, difference, FAMILY).transpose(1, 2, 0).reshape(len(METHODS)-2, 2, 2, 3)
    total = len(rows), sum(r['endpoints'] for r in rows)
    labels = {m: sum((Counter(r['added_sources'][i]) for r in rows), Counter()) for i, m in enumerate(METHODS[2:])}
    table = {'frames': total[0], 'endpoints': total[1], 'proof_frames': sum(r['proof'] is not None for r in rows),
             'percent': dict(zip(METHODS, (100.*scores.sum(axis=0)/total).tolist(), strict=True)),
             'paired_pp': {method: dict(zip(METHODS[:2], result.tolist(), strict=True))
                           for method, result in zip(METHODS[2:], limits, strict=True)},
             'clean': dict(zip(METHODS, np.asarray([r['clean'] for r in rows]).sum(axis=0).tolist(), strict=True)),
             'links': labels, 'fixed_dialogues': {m: len({r['key'][0] for r in rows if r['fix_loss'][i][0][0] > 0.})
                                                 for i, m in enumerate(METHODS[2:])}}
    print(group, table, flush=True)
    return table


def run(data, output):
    paths = Namespace()
    acts, views, base, models = audit.load(paths)
    lock = audit.parent.read(PREVIOUS/'design.json')
    old = audit.parent.read(PREVIOUS/'development.json')
    assert old['design'] == sha(PREVIOUS/'design.json') and lock['source'] == sha(prior.__file__)
    assert lock['rule'] == sha(feedback.shared.__file__) and lock['noise'] == audit.RATE and lock['read_budget'] == 1
    output.mkdir()
    pre = output/'training.json'
    atomic_json(pre, training(data, paths, models))
    design = output/'freeze.json'
    atomic_json(design, {'source': sha(__file__), 'rule': sha(feedback.__file__), 'training': sha(pre),
                         'prior': sha(PREVIOUS/'development.json'), 'read_budget': 1, 'noise': audit.RATE, 'family': FAMILY,
                         'methods': METHODS, 'gate': 'positive corrected lower bound on both metrics in both views and no clean losses'})

    records = {g: [frame(views.pop(tuple(a['key'])), a, b, p, g == 'metadata', models)
                   for a, b, p in zip(items, base['records'][g], old['records'][g], strict=True)] for g, items in acts.items()}
    assert not views and [len(rows) for rows in records.values()] == [218, 138]
    report = {g: summarize(g, rows) for g, rows in records.items()}
    eligible = {method: all(all(ci[1] > 0. for ci in value['paired_pp'][method]['shared_name']) for value in report.values())
                and all(r['clean'][i][0] >= r['clean'][1][0] for group in records.values() for r in group)
                for i, method in enumerate(METHODS[2:], 2)}
    atomic_json(output/'development.json', {'records': records, 'summary': report, 'gate_pass': eligible, 'freeze': sha(design)})
    print('Development gate', eligible, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    ns = cli.parse_args()
    run(ns.data, ns.output)
