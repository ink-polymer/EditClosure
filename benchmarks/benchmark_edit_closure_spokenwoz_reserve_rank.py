"""Learn exact-state ranking over the larger visible, fixed-read plan set."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_reserve as reserve
from .results.edit_closure_spokenwoz_route_alias_20261125.verify import all_panel_intervals


reader, decision, alias = reserve.reader, reserve.decision, reserve.alias
METHODS = reserve.METHODS
MODES = ('guarded', 'unguarded')
CONTROLS = ('original', 'reserve', *METHODS[1:])
FAMILY = 5*len(reserve.SLICES)*len(MODES)*len(CONTROLS)*2


def prepare(raw, frozen, parser):
    base, activity, requests, choices, _ = reserve.study.prepare(raw, *frozen['fitted'], parser)
    new, options, _ = reserve.expand(raw, base, activity, requests, choices, frozen['fitted'])
    return base, (new, activity, requests, options, None)


def evaluate(raw, row, frozen, parser, ranker):
    base, (frame, activity, requests, options, _) = prepare(raw, frozen, parser)
    choices = alias.other_queries(base)
    q_list = tuple(choices[m] for m in ('analytic', 'ec2', 'local_analytic', 'mi', 'analytic'))
    if tuple(tuple(row['reads'][name]) for name in METHODS) != q_list:
        raise ValueError('The fixed selector unexpectedly changed an address')
    prefix = decision.public_evidence(raw, options)
    predictions = {mode: {} for mode in MODES}
    cache = {}
    for method, q in zip(METHODS, q_list, strict=True):
        local = method in ('independent', 'same_read_independent')
        if q not in raw.fields or q[1] >= raw.turn.timestamp:
            raise ValueError('A score used noncausal history')
        if (q, local) not in cache:
            cache[q, local] = decision.replay(frame, q, parser['trust'], prefix, ranker, activity, requests, local)
        for mode, result in zip(MODES, cache[q, local], strict=True):
            if any(isinstance(v, tuple) and v != q for v in result['plan']):
                raise ValueError('An output plan consumed two reads')
            predictions[mode][method] = result
    for mode in MODES:
        if any(x > y+1e-12 for x, y in zip(predictions[mode]['closed']['score'], row['ceiling']['reserve'], strict=True)):
            raise ValueError('The exact-state ranker exceeded its candidate ceiling')
    return {'key': raw.key, 'reads': row['reads'], 'active': row['active'], 'original': row['base']['closed'],
            'reserve': row['scores']['closed'], 'ceiling': row['ceiling']['reserve'], 'target': row['target_layer'] is not None,
            'scores': {m: {k: v['score'] for k, v in items.items()} for m, items in predictions.items()},
            'plans': {m: {k: v['plan'] for k, v in items.items()} for m, items in predictions.items()}}


def summarize(rows):
    panels = {}
    for label, allow in reserve.SLICES.items():
        selected = [row for row in rows if allow(row['active'])]
        values = {mode: {k: np.asarray([r['scores'][mode][k] for r in selected]) for k in METHODS} for mode in MODES}
        previous = {name: np.asarray([r[name] for r in selected]) for name in ('original', 'reserve')}
        contrast = {f'{mode}/{control}': values[mode]['closed']-(previous[control] if control in previous else values[mode][control])
                    for mode in MODES for control in CONTROLS}
        delta = np.column_stack(tuple(contrast.values()))
        delta[np.abs(delta) < 1e-12] = 0.
        n, sums = reader.previous.independent_units([r['key'] for r in selected], delta)
        bands = all_panel_intervals(np.column_stack((n, sums)), FAMILY)
        panels[label] = {'frames': len(selected), 'dialogues': len(n), 'base_percent': {k: (100*v.mean(axis=0)).tolist() for k, v in previous.items()},
                         'percent': {m: {k: (100*v.mean(axis=0)).tolist() for k, v in items.items()} for m, items in values.items()},
                         'paired_pp': dict(zip(contrast, bands, strict=True))}
    target = [r for r in rows if r['target']]
    panels['target'] = {'frames': len(target), 'clean_ceiling_hits': sum(r['ceiling'][1] for r in target),
                        'clean_correct': {mode: sum(r['scores'][mode]['closed'][1] for r in target) for mode in MODES}}
    return panels


def run(paths):
    frozen_path = paths.prior/'model.joblib'
    split_path, rank_path = paths.split/'roster.json', paths.ranking/'roster.json'
    lock = reader.read(paths.reserve/'freeze.json')
    expected = {'source': sha(reserve.__file__), 'model': sha(frozen_path), 'split': sha(split_path),
                'official': sha(paths.official_roster), 'ranking': sha(rank_path), 'read_budget': 1, 'noise': .25}
    if any(lock[k] != v for k, v in expected.items()):
        raise ValueError('Candidate portfolio or frozen supervision changed')
    parser, frozen = joblib.load(reader.PARSER), joblib.load(frozen_path)
    if lock['mpnet'] != parser['weight_sha'] or reader.read(paths.prior/'freeze.json')['parser'] != sha(reader.PARSER):
        raise ValueError('The inherited MPNet changed')
    split, ranking, official = (reader.read(p) for p in (split_path, rank_path, paths.official_roster))
    partitions = {**split['cohorts'], 'ranking': ranking['dialogues']}
    alias.transfer.check_partitions(partitions)
    fit = reader.corpus(paths.split, paths.cache, 'fit', split, parser)
    fit_keys = {(row['dialogue'], t) for row in partitions['fit'] for t in row['turns']}
    count = 0

    def fitting():
        nonlocal count
        for raw in fit:
            fit_keys.remove(raw.key)
            count += 1
            if count % 400 == 0:
                print('Train candidate ranking', count, flush=True)
            yield raw, prepare(raw, frozen, parser)[1]

    paths.output.mkdir()
    ranker, statistics = decision.fit(fitting(), parser['trust'])
    if fit_keys or count != 1834:
        raise ValueError('The new ranking head did not use precisely the archived training roster')
    checkpoint = paths.output/'ranker.joblib'
    with atomic_binary(checkpoint, replace=False) as target:
        joblib.dump(ranker, target, compress=3)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {**expected, 'portfolio_source': expected['source'], 'source': sha(__file__), 'parser': sha(reader.PARSER),
                         'ranker_source': sha(decision.__file__), 'reserve': sha(paths.reserve/'freeze.json'),
                         'ranker': sha(checkpoint), 'weights': parser['weight_sha'], 'training_frames': count,
                         'training_examples': statistics, 'ci_family': FAMILY})
    print('Locked exact-state head', statistics, flush=True)
    data = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': alias.transfer.ranking_frames(paths, parser, ranking['dialogues'], reader.read(paths.ranking/'freeze.json')['text_sha']),
            'official': alias.official_frames(paths, parser, official)}
    cohorts, pooled = {}, []
    for tag, frames in data.items():
        archive = reader.read(paths.reserve/f'{tag}.json')
        if archive['freeze'] != sha(paths.reserve/'freeze.json'):
            raise ValueError('Missing frozen portfolio receipt')
        old = {tuple(r['key']): r for r in archive['records']}
        rows = []
        for raw in frames:
            rows.append(evaluate(raw, old.pop(raw.key), frozen, parser, ranker))
            if len(rows) % 200 == 0:
                print(' scored', tag, len(rows), flush=True)
        if old or len(rows) != len(archive['records']):
            raise ValueError('Frozen evaluation case was missing')
        atomic_json(paths.output/f'{tag}.json', {'freeze': sha(freeze), 'records': rows})
        cohorts[tag] = summarize(rows)
        if tag == 'official':
            distinct = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            cohorts['official_distinct'] = summarize([r for r in rows if r['key'][0] in distinct])
        else:
            pooled.extend(rows)
    cohorts['archived_pooled'] = summarize(pooled)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': cohorts})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features', 'reserve', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
