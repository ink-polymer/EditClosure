"""Recheck the fresh one-read run and audit the candidate and observation ceilings."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np

from benchmarks import benchmark_edit_closure_spokenwoz_reader as reader
from benchmarks.edit_closure_entities import canonical
from benchmarks.edit_closure_entity_belief import valid
from benchmarks.edit_closure_open_replan import opening
from benchmarks.edit_closure_open_spans import visible_prefix
from experiments.io import atomic_json, sha


def ceiling(frame, worlds, fields, priors):
    target = frame.turn.reference
    fixed = any(opening(w) is None and valid(w.answer, target) for w in worlds)
    if fixed:
        return (1., 1.)
    by_field = {q: set() for q in fields}
    for world in worlds:
        field = opening(world)
        if field is None:
            continue
        constraints = [ref for ref, edge in zip(target, world.plan, strict=True) if field == edge]
        correct_elsewhere = all(v in ref for edge, v, ref in zip(world.plan, world.answer, target, strict=True) if edge != field)
        if correct_elsewhere:
            by_field[field].update(set.intersection(*(set(ref) for ref in constraints)))
    high = []
    for field, names in by_field.items():
        alphabet = priors[field][0]
        clean = frame.hidden[field] in names
        high.append(((1.-reader.RATE)*clean + reader.RATE*len(names.intersection(alphabet))/len(alphabet), float(clean)))
    return tuple(max(row[i] for row in high) for i in (0, 1))


def diagnose(frame, model, extractor, vocabulary):
    fields, worlds, priors, _, options = reader.predict(frame, extractor, model, vocabulary)
    prefix = visible_prefix(frame.dialogue, frame.turn.timestamp)
    text = tuple(' '+canonical(t)+' ' for _, _, t in prefix)
    broad, _ = extractor.features(prefix)
    broad = set(broad)
    truth = frame.turn.reference
    counts = [Counter() for _ in truth]
    missing = []
    for i, (target, slot) in enumerate(zip(truth, options, strict=True)):
        if '' in target:
            continue
        counts[i]['active'] += 1
        counts[i]['visible_verbatim'] += any(' '+name+' ' in s for name in target for s in text)
        counts[i]['in_span_extractor'] += bool(target & broad)
        offered = bool(target & slot.keys())
        counts[i]['in_top_three'] += offered
        observed = any(frame.hidden[q] in target for q in fields if i >= 3 or q[0] == i)
        counts[i]['in_legal_paid_value'] += observed
        counts[i]['missed_top_three_but_paid_has_value'] += not offered and observed
        if not offered:
            missing.append(i)
    # Allow the purchased value to fill every missing slot with a compatible type.
    # This generous ceiling deliberately ignores the decoder's current ranking.
    possible = not missing or any(all((i >= 3 or q[0] == i) and frame.hidden[q] in truth[i] for i in missing) for q in fields)
    return counts, ceiling(frame, worlds, fields, priors), bool(possible)


def verify(run, split, cache):
    freeze = reader.read(run/'freeze.json')
    result = reader.read(run/'results.json')
    roster_source = split/'roster.json'
    roster = reader.read(roster_source)
    assert freeze['source'] == sha(reader.__file__) and freeze['split'] == sha(roster_source)
    assert freeze['budget'] == 1 and freeze['rate'] == .25
    assert result['freeze'] == sha(run/'freeze.json') and sha(reader.PARSER) == freeze['parser']
    expected = {(r['dialogue'], t) for r in roster['cohorts']['fresh'] for t in r['turns']}
    assert {r['dialogue'] for r in roster['cohorts']['fresh']}.isdisjoint(r['dialogue'] for r in roster['cohorts']['fit'])
    assert {r['transcript'] for r in roster['cohorts']['fresh']}.isdisjoint(r['transcript'] for r in roster['cohorts']['fit'])
    assert freeze['fit_frames_per_reader'] == sum(len(r['turns']) for r in roster['cohorts']['fit']) == 1834
    indexed = {}
    for name, checksum in freeze['fit'].items():
        assert sha(run/f'{name}-reader.joblib') == checksum
        record = reader.read(run/f'{name}-records.json')
        assert record['freeze'] == result['freeze']
        rows = record['records']
        assert len(rows) == len(expected) and {(r['dialogue'], r['turn']) for r in rows} == expected
        for row in rows:
            fields = row['candidates']
            assert len(fields) >= 2 and set(row['selected']) == set(reader.ARMS)-{'no_read'}
            assert all(q in fields and q[1] < row['turn'] for q in row['selected'].values())
            for method, event in row['clean'].items():
                assert event['field'] == row['selected'][method]
                assert all(atom not in fields or atom == event['field'] for atom in event['plan'])
                assert event['correct'] == all(v in truth for v, truth in zip(event['answer'], row['reference'], strict=True))
        indexed[name] = rows
    for group, filter_row in (('all', lambda r: True), ('active', lambda r: any(r['active_gold'])),
                              ('multi_active', lambda r: sum(r['active_gold']) >= 2)):
        for name, rows in indexed.items():
            chosen = [r for r in rows if filter_row(r)]
            panel = result['results'][group]
            assert panel['frames'] == len(chosen) and panel['dialogues'] == len({r['dialogue'] for r in chosen})
            for method, values in reader.record_metrics(chosen).items():
                np.testing.assert_allclose(values.mean(axis=0)*100, panel['methods_percent'][name][method], rtol=0., atol=1e-10)
    parser = joblib.load(reader.PARSER)
    chosen = {tuple((r['dialogue'], r['turn'])): r for r in indexed['spokenwoz']}
    route = parser['routes']
    extractor = reader.VenueEvidence(route['places'], route['vocab'])
    model = joblib.load(run/'spokenwoz-reader.joblib')
    totals = [Counter() for _ in reader.SLOTS]
    groups = {k: [] for k in ('all', 'active', 'multi_active')}
    for frame in reader.corpus(split, cache, 'fresh', roster, parser):
        row = chosen.pop(frame.key)
        counts, upper, generous = diagnose(frame, model, extractor, route['vocab'])
        assert upper[0] + 1e-12 >= row['expected']['replan']
        for total, slot in zip(totals, counts, strict=True):
            total.update(slot)
        active = sum(row['active_gold'])
        groups['all'].append((*upper, generous))
        if active:
            groups['active'].append((*upper, generous))
        if active >= 2:
            groups['multi_active'].append((*upper, generous))
    assert not chosen
    return {'result': sha(run/'results.json'), 'verified_fresh_frames': len(expected),
            'slot_coverage': dict(zip(reader.SLOTS, totals, strict=True)),
            'ceilings_percent': {k: {'frames': len(rows), 'allowed_plans': (100*np.asarray(rows)[:, :2].mean(axis=0)).tolist(),
                                     'all_top_three_values_or_one_compatible_clean_read': 100*float(np.asarray(rows)[:, 2].mean())}
                                 for k, rows in groups.items()}}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('run', 'split', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    result = verify(args.run, args.split, args.cache)
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2), flush=True)
