"""Independently verify the extended matched NFSM run and recompute all paired intervals."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from math import comb
from pathlib import Path

import numpy as np

from experiments.io import atomic_json, sha


def read(path):
    return json.loads(path.read_bytes())


def check_inputs(args, lock):
    p = args.results
    files = {'data': p/'manifest.json', 'tokens': p/'tokens.npz'}
    prep, nfsm = map(read, (p/'preparation.json', p/'nfsm.json'))
    if prep['freeze'] != sha(args.freeze) or any(prep[k] != sha(path) for k, path in files.items()):
        raise ValueError('The NFSM materialization differs from its receipt')
    if nfsm['data_sha256'] != prep['data'] or nfsm['tokens_sha256'] != prep['tokens']:
        raise ValueError('The baseline did not use the signed token bundle')
    historical_manifest = args.history/'inputs'/'shared_extended.json'
    old_tokens = args.history/'gpu'/'benchmarks'/'tokens-extended.npz'
    historical_report = args.history/'gpu'/'benchmarks'/'matched-factorized'/'nfsm.json'
    if any(sha(path) != lock[k] for k, path in zip(('manifest', 'tokens', 'report'),
                                                (historical_manifest, old_tokens, historical_report), strict=True)):
        raise ValueError('The historical matched run changed')
    old, old_input, current_input = map(read, (historical_report, historical_manifest, files['data']))
    if current_input['holdout_freeze'] != lock['holdout'] or any(current_input['splits'][k] != v for k, v in old_input['splits'].items()):
        raise ValueError('Some original training or evaluation inputs changed')
    keys = ('arm', 'training_examples', 'epochs', 'iterations', 'seed', 'slots', 'gate', 'balanced_state_loss',
            'factorized_state_loss', 'device', 'details')
    if any(old[k] != nfsm[k] for k in keys):
        raise ValueError('The original NFSM model, device, or training budget was not reproduced')
    with np.load(files['tokens'], allow_pickle=False) as tokens, np.load(old_tokens, allow_pickle=False) as original:
        appended = {f'{name}_{field}' for name in prep['new_splits'] for field in ('ids', 'length', 'labels')}
        if set(tokens.files) != set(original.files) | appended:
            raise ValueError('Unexpected changes to the old token archive')
        for key in original.files:
            if key != 'data_sha256':
                np.testing.assert_array_equal(original[key], tokens[key])
        vocab = np.unique(original['train_ids'])
        oov = {}
        for name in prep['new_splits']:
            ids, lengths = tokens[f'{name}_ids'], tokens[f'{name}_length']
            active = ids[np.arange(ids.shape[1])[None, :] < lengths[:, None]]
            oov[name] = {'tokens': len(active), 'unknown_training_vocab': int(np.count_nonzero(~np.isin(active, vocab))),
                         'max_length': int(lengths.max())}
            np.testing.assert_array_equal(tokens[f'{name}_labels'], [r['labels'] for r in current_input['splits'][name]])
    return nfsm, old, current_input, oov


def paired(rows, controls, lock):
    by_source = defaultdict(lambda: np.zeros(1 + len(controls), dtype=np.int64))
    for source, endpoint in rows:
        by_source[source] += [1, *(int(endpoint['projected'])-int(endpoint[c]) for c in controls)]
    values = np.array([by_source[k] for k in sorted(by_source)])
    rng = np.random.default_rng(lock['bootstrap_seed'])
    sampled = values[rng.integers(len(values), size=(lock['bootstrap_draws'], len(values)))].sum(axis=1)
    tail = .025/lock['family']
    low, high = np.quantile(100. * sampled[:, 1:]/sampled[:, :1], [tail, 1-tail], axis=0)
    total = values.sum(axis=0)
    endpoints = zip(100. * total[1:]/total[0], low, high)
    intervals = {c: [float(x) for x in band] for c, band in zip(controls, endpoints, strict=True)}
    sign_tests = {}
    for control, diffs in zip(controls, values[:, 1:].T, strict=True):
        wins = int(np.count_nonzero(diffs > 0))
        discordant = int(np.count_nonzero(diffs))
        tail_probability = sum(comb(discordant, n) for n in range(wins, discordant+1)) / 2**discordant
        sign_tests[control] = min(1., lock['family']*tail_probability)
    return intervals, sign_tests


def run(args):
    lock = read(args.freeze)
    nfsm, old, data, oov = check_inputs(args, lock)
    historical = {k: {'cases': len(rows), 'identical_vectors': sum(x == y for x, y in
                      zip(rows, nfsm['results'][k], strict=True)),
                      'all_unwritten': sum(row['prediction'] == [100]*17 for row in rows)}
                  for k, rows in old['results'].items()}
    if any(r['cases'] != r['identical_vectors'] for r in historical.values()):
        raise ValueError(f'Original NFSM vectors did not reproduce: {historical}')
    matched = args.matched
    if lock['holdout'] != sha(matched/'freeze.json'):
        raise ValueError('Wrong matched holdout freeze')
    artifacts = {}
    benchmarks = {}
    for name in ('4k', '16k', '32k', 'cross'):
        path = matched/'matched'/'output'/f'{name}.json'
        payload = read(path)
        if payload['freeze'] != lock['holdout']:
            raise ValueError('Matched output does not belong to the frozen session')
        artifacts[name] = sha(path)
        for row in payload['records']:
            identity = row['bucket'], row['surface'], row['key']
            if identity in benchmarks:
                raise ValueError('Duplicate archived matched row')
            benchmarks[identity] = row
    controls = lock['family_controls']
    splits = {}
    grouped = defaultdict(list)
    for name, reports in nfsm['results'].items():
        if not name.startswith('holdout_'):
            continue
        bucket, surface = name.removeprefix('holdout_').rsplit('_', 1)
        counts = {k: 0 for k in ('projected', *controls)}
        correct_registers, all_registers, missing_registers, all_unwritten = 0, 0, 0, 0
        vectors = set()
        for row, gold in zip(reports, data['splits'][name], strict=True):
            matched_row = benchmarks.pop((bucket, surface, gold['id']))
            vector = row['prediction']
            target = gold['labels']
            if (row['id'], row['source'], row['family'], target) != (
                matched_row['key'], matched_row['source'], matched_row['family'], matched_row['labels']):
                raise ValueError('NFSM prediction did not pair with the same labeled program')
            if (len(vector) != 17 or any(type(x) is not int or not 0 <= x <= 100 for x in vector)
                    or row['exact'] != (vector == target)):
                raise ValueError('NFSM final vector or exact flag is invalid')
            exact = {**matched_row['exact'], 'official_nfsm': vector == target}
            for key in counts:
                counts[key] += exact[key]
            correct_registers += sum(a == b for a, b in zip(vector, target, strict=True))
            all_registers += len(target)
            missing_registers += sum(v == 100 for v in target)
            all_unwritten += vector == [100]*17
            vectors.add(tuple(vector))
            if surface == 'raw':
                grouped[bucket, row['family']].append((row['source'], exact))
        splits[name] = {'cases': len(reports), 'exact': counts, 'nfsm_register_accuracy': correct_registers/all_registers,
                        'nfsm_all_unwritten': all_unwritten, 'nfsm_distinct_vectors': len(vectors),
                        'gold_unwritten_registers': missing_registers, 'register_count': all_registers,
                        'raw_token_inventory': oov[name]}
        print(name, splits[name], flush=True)
    if benchmarks or len(grouped)*len(controls) != lock['family'] or sum(len(v) for v in grouped.values()) != 500:
        raise ValueError('The paired comparison family is incomplete')
    cells = []
    for (bucket, family), rows in sorted(grouped.items()):
        intervals, signs = paired(rows, controls, lock)
        cells.append({'bucket': bucket, 'family': family, 'cases': len(rows), 'intervals_pp': intervals,
                      'sign_test_adjusted_p': signs})
    passed = {c: sum(r['intervals_pp'][c][1] > 0 for r in cells) for c in controls}
    atomic_json(args.output, {'freeze': sha(args.freeze), 'source': sha(__file__), 'nfsm': sha(args.results/'nfsm.json'),
                'matched_outputs': artifacts, 'historical': historical, 'splits': splits, 'cells': cells,
                'family': lock['family'], 'strict_positive_cells': passed}, replace=False)
    print('Reproduced historical vectors', sum(v['identical_vectors'] for v in historical.values()),
          'strict positive new cells', passed, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('results', 'history', 'matched', 'freeze', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
