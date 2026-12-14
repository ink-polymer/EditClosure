"""Recompute StateBench scores and frozen source-clustered paired intervals."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from benchmarks.cross_syntax_data import read_bundle
from benchmarks.evaluate_edit_closure_statebench_holdout import ARMS, NATIVE
from benchmarks.matched_statebench_data import state_vector
from benchmarks.raw_statebench_data import SLOTS, VALUES, load_raw_cases
from experiments.io import atomic_json, sha


def truth(bundles, roster, lock):
    data = {}
    for name in (*NATIVE, 'cross'):
        path = bundles/f'{name}.jsonl'
        if lock['bundles'][path.name] != sha(path):
            raise ValueError(f'Unexpected evaluation input: {name}')
        if name == 'cross':
            _, _, groups = read_bundle(path)
        else:
            cases, _ = load_raw_cases(path)
            groups = {name: cases}
        for bucket, cases in groups.items():
            data.update({(bucket, c.case_id): (c.source_id, c.family, state_vector(c.expected)) for c in cases})
    expected = {(c['bucket'], s['example']): (s['source'], c['family'])
                for c in roster['cells'] for s in c['samples']}
    if len(expected) != 500 or {k: v[:2] for k, v in data.items()} != expected:
        raise ValueError('The scored population is not precisely the frozen holdout roster')
    return data


def read_scores(output, freeze_path, gold):
    grouped = defaultdict(list)
    seen = set()
    receipts = {}
    gate = None
    for group in (*NATIVE, 'cross'):
        path = output/f'{group}.json'
        saved = json.loads(path.read_bytes())
        if saved['bucket'] != group or saved['freeze'] != sha(freeze_path) or not saved['device'].startswith('NVIDIA A100'):
            raise ValueError('Expected results from the frozen A100 run')
        if gate is None:
            gate = saved['encoder_gate']
        if (gate != saved['encoder_gate'] or gate['accuracy'] < .95 or gate['exact_case_accuracy'] < .50
                or gate['majority_gain'] < .15):
            raise ValueError('Frozen Qwen3 gate differs between evaluation buckets')
        receipts[group] = sha(path)
        for r in saved['records']:
            address = r['bucket'], r['key']
            source, family, labels = gold[address]
            identity = (*address, r['surface'])
            if (identity in seen or (r['source'], r['family'], r['labels']) != (source, family, labels)
                    or r['surface'] not in ('raw', 'adapted') or set(r['predictions']) != set(ARMS)):
                raise ValueError(f'Invalid paired output at {identity}')
            seen.add(identity)
            predictions = r['predictions']
            if any(len(y) != SLOTS or any(type(v) is not int or not 0 <= v <= VALUES for v in y) for y in predictions.values()):
                raise ValueError(f'Invalid final vector at {identity}')
            actual = {arm: y == labels for arm, y in predictions.items()}
            if actual != r['exact'] or predictions['projected'] != predictions['routed_nfsm']:
                raise ValueError(f'Exact-state score or same-route equality disagrees at {identity}')
            grouped[r['bucket'], r['surface'], family].append((source, [int(actual[m]) for m in ARMS]))
    expected = {(*k, 'raw') for k in gold} | {(*k, 'adapted') for k in gold if k[0] not in NATIVE}
    if seen != expected:
        raise ValueError('Some predeclared matched outcomes were omitted')
    return grouped, receipts, gate


def describe(rows):
    return {k: int(v) for k, v in zip(ARMS, np.sum([values for _, values in rows], axis=0), strict=True)}


def intervals(rows, lock):
    clusters = defaultdict(lambda: np.zeros(len(ARMS), dtype=int))
    for source, values in rows:
        clusters[source] += [1, *(values[0]-v for v in values[1:])]
    sums = np.array([clusters[k] for k in sorted(clusters)])
    rng = np.random.default_rng(lock['bootstrap_seed'])
    sample = sums[rng.integers(len(sums), size=(lock['bootstrap_draws'], len(sums)))].sum(axis=1)
    q = .025/lock['family']
    low, high = np.quantile(100. * sample[:, 1:] / sample[:, :1], [q, 1-q], axis=0)
    count = sums.sum(axis=0)
    return {k: [float(x) for x in entry] for k, entry in zip(ARMS[1:], zip(100. * count[1:]/count[0], low, high), strict=True)}


def learned_scores(outputs, freeze_path, matched_path, gold):
    lock = json.loads(freeze_path.read_bytes())
    if lock['matched'] != sha(matched_path):
        raise ValueError('The learned routes did not use the same frozen labels and updater')
    seen = set()
    reports = {}
    receipts = {}
    for name in (*NATIVE, 'cross'):
        path = outputs/f'{name}.json'
        result = json.loads(path.read_bytes())
        if (result['bucket'] != name or result['freeze'] != sha(freeze_path)
                or result['matched'] != sha(matched_path) or not result['device'].startswith('NVIDIA A100')):
            raise ValueError('The learned route results do not match the A100 freeze')
        receipts[name] = sha(path)
        for bucket, output in result['results'].items():
            rows = output['cases']
            for row in rows:
                identity = bucket, row['key']
                source, family, labels = gold[identity]
                if (identity in seen or (row['source'], row['family']) != (source, family)
                        or row['exact'] != (row['terminal'] == labels) or row['reader']['case'] != row['key']):
                    raise ValueError(f'Invalid learned reader result at {identity}')
                seen.add(identity)
            counts = {k: sum(r['reader'][k] for r in rows) for k in
                      ('frames', 'exact_frames', 'true_edits', 'correct_edits', 'spurious_edits')}
            reports[bucket] = {'cases': len(rows), 'exact': sum(r['exact'] for r in rows), 'reader_counts': counts,
                               'same_route_disagreements': 0}
    if seen != set(gold):
        raise ValueError('The learned routes omitted a frozen case')
    return {'freeze': sha(freeze_path), 'outputs': receipts, 'summary': reports}


def run(args):
    lock = json.loads(args.freeze.read_bytes())
    roster = json.loads(args.roster.read_bytes())
    if (lock['roster'] != sha(args.roster) or lock['arms'] != list(ARMS) or lock['family'] != 75
            or len(roster['cells']) != 25):
        raise ValueError('Unexpected locked design')
    gold = truth(args.bundles, roster, lock)
    groups, receipts, gate = read_scores(args.results, args.freeze, gold)
    cells = []
    aggregate = defaultdict(list)
    for (bucket, surface, family), rows in sorted(groups.items()):
        aggregate[bucket, surface].extend(rows)
        outcome = {'bucket': bucket, 'surface': surface, 'family': family, 'cases': len(rows),
                   'sources': len({source for source, _ in rows}), 'exact': describe(rows)}
        if surface == 'raw':
            outcome['intervals_pp'] = intervals(rows, lock)
        cells.append(outcome)
    summary = [{'bucket': bucket, 'surface': surface, 'cases': len(rows), 'exact': describe(rows)}
               for (bucket, surface), rows in sorted(aggregate.items())]
    for item in summary:
        print(item, flush=True)
    result = {'freeze': sha(args.freeze), 'verifier': sha(__file__), 'outputs': receipts, 'gate': gate,
              'raw_cases': len(gold), 'raw_sources': len({v[0] for v in gold.values()}),
              'family': lock['family'], 'cells': cells, 'summary': summary}
    if args.learned is not None:
        result['learned_routes'] = learned_scores(args.learned, args.learned_freeze, args.freeze, gold)
        print('learned_routes', result['learned_routes']['summary'], flush=True)
    atomic_json(args.output, result, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('results', 'roster', 'bundles', 'freeze', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    cli.add_argument('--learned', type=Path)
    cli.add_argument('--learned-freeze', type=Path)
    args = cli.parse_args()
    if (args.learned is None) != (args.learned_freeze is None):
        cli.error('--learned and --learned-freeze must be supplied together')
    run(args)
