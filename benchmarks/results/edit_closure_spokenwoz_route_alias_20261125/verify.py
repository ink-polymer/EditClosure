"""Recount legal repairs, diagnose missing names, and correct across all panels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

from benchmarks import benchmark_edit_closure_spokenwoz_route_alias as test
from benchmarks.edit_closure_entities import canonical
from benchmarks.edit_closure_entity_belief import valid
from benchmarks.edit_closure_open_spans import visible_prefix
from benchmarks.edit_closure_replan import resolve
from experiments.io import atomic_json, sha


def audit_frames(rows, raw):
    if {r.key for r in raw} != {tuple(r['key']) for r in rows} or len(raw) != len(rows):
        raise ValueError('The ledger and source frames differ')
    earlier = defaultdict(lambda: (set(), set()))
    past_labels = defaultdict(lambda: (set(), set()))
    by_key = {item.key: item for item in raw}
    summaries = {}
    for record in sorted(rows, key=lambda v: v['key']):
        frame = by_key[tuple(record['key'])]
        reference = frame.turn.reference
        assert [sorted(v) for v in reference] == record['reference']
        assert [list(q) for q in frame.fields] == record['fields']
        assert sum('' not in values for values in reference) == record['active']
        prefix = visible_prefix(frame.dialogue, frame.turn.timestamp)
        public = tuple(' '+canonical(text)+' ' for _, _, text in prefix)
        requests = test.guard.parse_routes(prefix)
        for method, plans in record['plans'].items():
            q = tuple(record['reads'][method])
            assert q in frame.fields and q[1] < frame.turn.timestamp
            for plan, mode in zip(plans, test.MODES, strict=True):
                plan = tuple(tuple(v) if isinstance(v, list) else v for v in plan)
                assert all(not isinstance(v, tuple) or v == q for v in plan)
                assert list(plan[:3]) == [tuple(v) if isinstance(v, list) else v for v in plans[0][:3]]
                result = resolve(plan, {q: frame.hidden[q]})
                assert valid(result, reference) == record['scores'][method][mode][1]
                if method == 'closed' and mode == 'base':
                    base = result
        key = frame.key[0]
        totals = [Counter(), Counter()]
        for role, slot in enumerate((3, 4)):
            gold = reference[slot]
            if '' not in gold:
                count = totals[role]
                request = requests[role]
                count['all_labeled'] += 1
                count['visible'] += any(' '+name+' ' in line for name in gold for line in public)
                count['request_extracted'] += bool(request)
                count['raw_request_matches'] += bool(request and request.name in gold)
                count['matches_venue_label'] += any(gold & other for other in reference[:3])
                if not record['literal_support'][role]:
                    count['missed_literal'] += 1
                    visible = any(' '+name+' ' in line for name in gold for line in public)
                    readable = any(frame.hidden[q] in gold for q in frame.fields)
                    count['missed_but_visible'] += visible
                    count['missed_but_readable'] += readable
                    count['missed_neither_visible_nor_readable'] += not (visible or readable)
                    count['missed_previously_predicted'] += bool(gold & earlier[key][role])
                    count['missed_previously_annotated'] += bool(gold & past_labels[key][role])
                    count['missed_nevertheless_output_correct'] += base[slot] in gold
            if base[slot]:
                earlier[key][role].add(base[slot])
            past_labels[key][role].update(gold-{''})
        summaries[frame.key] = totals
    return summaries


def all_panel_intervals(samples, family):
    rng = np.random.default_rng(19532)
    size = len(samples)
    draws = np.empty((500_000, samples.shape[1]-1))
    for index in range(0, len(draws), 2000):
        chosen = rng.integers(size, size=(2000, size))
        weights = np.zeros((len(chosen), size))
        np.add.at(weights, (np.arange(len(chosen))[:, None], chosen), 1)
        block = weights @ samples
        draws[index:index+len(chosen)] = block[:, 1:]/block[:, :1]
    lo, hi = np.quantile(draws, (.025/family, 1.-.025/family), axis=0)
    mean = samples[:, 1:].sum(axis=0)/samples[:, 0].sum()
    return (100.*np.stack((mean, lo, hi), axis=-1)).reshape(-1, 2, 3).tolist()


def panels(rows, count_by_frame, original, family):
    pairs = [(mode, method) for mode in test.MODES[1:] for method in ('base', *test.METHODS[1:])]
    columns = [f'{mode}/{method}' for mode, method in pairs]
    output = {}
    for group, accept in test.actions.lex.SLICES.items():
        selected = [r for r in rows if accept(r['active'])]
        clusters = defaultdict(lambda: np.zeros(1+2*len(pairs)))
        totals = [Counter(), Counter()]
        for r in selected:
            scores = r['scores']
            row = [1.]
            for mode, method in pairs:
                cmp = scores['closed']['base'] if method == 'base' else scores[method][mode]
                row.extend(a-b if abs(a-b) >= 1e-12 else 0. for a, b in zip(scores['closed'][mode], cmp, strict=True))
            clusters[r['key'][0]] += row
            for i, counts in enumerate(count_by_frame[tuple(r['key'])]):
                totals[i].update(counts)
        interval = dict(zip(columns, all_panel_intervals(np.stack(list(clusters.values())), family), strict=True))
        stored = original[group]
        assert len(selected) == stored['frames'] and len(clusters) == stored['dialogues']
        for key, bands in interval.items():
            np.testing.assert_allclose(np.asarray(bands)[:, 0], np.asarray(stored['paired_pp'][key])[:, 0], atol=1e-10, rtol=0.)
        for method, arms in stored['percent'].items():
            for mode, values in arms.items():
                mean = 100*np.mean([r['scores'][method][mode] for r in selected], axis=0)
                np.testing.assert_allclose(mean, values, atol=1e-10, rtol=0.)
        output[group] = {'source_visibility': totals, 'paired_pp': interval}
    return output


def verify(paths):
    read = test.reader.read
    frozen = paths.run/'freeze.json'
    lock = read(frozen)
    assert (lock['source'], lock['prior'], lock['model'], lock['official']) == (
        sha(test.__file__), sha(paths.prior/'freeze.json'), sha(paths.prior/'model.joblib'), sha(paths.official_roster))
    assert lock['read_budget'] == 1 and lock['noise'] == .25
    result_file = paths.run/'results.json'
    result = read(result_file)
    assert result['freeze'] == sha(frozen)
    roster = read(paths.official_roster)
    split_file, rank_file = paths.split/'roster.json', paths.ranking/'roster.json'
    assert (lock['split'], lock['ranking']) == (sha(split_file), sha(rank_file))
    split, ranking = read(split_file), read(rank_file)
    parser = joblib.load(test.reader.PARSER)
    data = {'fresh': test.reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': test.transfer.ranking_frames(paths, parser, ranking['dialogues'], read(paths.ranking/'freeze.json')['text_sha']),
            'official': test.official_frames(paths, parser, roster)}
    by_panel, notes = {}, {}
    for name, frames in data.items():
        ledger = read(paths.run/f'{name}.json')
        assert ledger['freeze'] == sha(frozen)
        by_panel[name] = ledger['records']
        notes.update(audit_frames(ledger['records'], list(frames)))
    by_panel['archived_pooled'] = by_panel['fresh']+by_panel['ranking']
    distinct = {d['dialogue'] for d in roster['dialogues'] if not d['multiwoz_id_match']}
    by_panel['official_distinct'] = [r for r in by_panel['official'] if r['key'][0] in distinct]
    family = len(by_panel)*len(test.actions.lex.SLICES)*(len(test.MODES)-1)*len(test.METHODS)*2
    output = {name: panels(rows, notes, result['cohorts'][name], family) for name, rows in by_panel.items()}
    atomic_json(paths.output, {'freeze': sha(frozen), 'source': sha(__file__), 'results': sha(result_file),
                              'ci_family': family, 'cohorts': output})
    print(f'Verified {len(notes)} source frames and all materialized clean results, and recomputed {family} paired intervals.', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('run', 'prior', 'split', 'cache', 'ranking', 'spoken', 'official_roster', 'official_features', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    verify(cli.parse_args())
