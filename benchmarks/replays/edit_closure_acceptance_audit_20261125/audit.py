"""Recompute the existing acceptance evidence without opening the sealed roster."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks.replays.edit_closure_robust_20261124 import bound, verify as robust
from benchmarks.replays.edit_closure_sgd_refit_screen_20261125 import verify as sgd
from benchmarks.replays.edit_closure_statebench_risk_20261124 import audit_routed_nfsm
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha


RESULTS = artifact_path(__file__).parents[1]
HISTORY = RESULTS / 'full_reproduction_20261123'
UNWRITTEN = 100
REGISTERS = 17


def read(path):
    return json.loads(path.read_bytes())


def replay_routes(routes):
    if routes.ndim != 3 or routes.shape[2] != 3 or routes.dtype.kind not in 'iu':
        raise ValueError('Expected an integer [case, time, (operation, target, operand)] tensor')
    kind, target, operand = routes.transpose(2, 0, 1)
    active = kind != 3
    limit = np.where(kind == 1, REGISTERS, UNWRITTEN)
    if (np.any((kind < 0) | (kind > 3)) or
            np.any(active & ((target < 0) | (target >= REGISTERS))) or
            np.any(active & ((operand < 0) | (operand >= limit)))):
        raise ValueError('Invalid active update in archived routes')

    states = np.full((len(routes), REGISTERS), UNWRITTEN, dtype=np.int64)
    for operations in routes.swapaxes(0, 1):
        kind, target, operand = operations.T
        rows = np.flatnonzero(kind == 0)
        states[rows, target[rows]] = operand[rows]
        rows = np.flatnonzero(kind == 1)
        copied = states[rows, operand[rows]]
        states[rows, target[rows]] = np.where(copied == UNWRITTEN, 0, copied)
        rows = np.flatnonzero(kind == 2)
        old = states[rows, target[rows]]
        states[rows, target[rows]] = (np.where(old == UNWRITTEN, 0, old) + operand[rows]) % UNWRITTEN
    return states.tolist()


def statebench():
    manifest = HISTORY / 'inputs' / 'shared_extended.json'
    matches = HISTORY / 'gpu' / 'benchmarks'
    tokens = matches / 'tokens-extended.npz'
    manifest_hash, tokens_hash = sha(manifest), sha(tokens)
    splits = read(manifest)['splits']
    replayed = {}
    with np.load(tokens, allow_pickle=False) as archive:
        if str(archive['data_sha256']) != manifest_hash:
            raise ValueError('Route archive is bound to a different manifest')
        for name, labels in splits.items():
            if name == 'train':
                continue
            ids = [row['id'] for row in labels]
            if len(set(ids)) != len(ids):
                raise ValueError(f'Duplicate evaluation ID in {name}')
            predictions = replay_routes(archive[f'{name}_routes'])
            replayed[name] = [
                {'id': row['id'], 'family': row.get('family'), 'source': row.get('source'),
                 'prediction': prediction, 'exact': row['labels'] == prediction}
                for row, prediction in zip(labels, predictions, strict=True)
            ]

    certificates = {}
    for variant in ('matched-balanced', 'matched-factorized'):
        group = matches / variant
        for arm in ('projected', 'routed'):
            report = read(group / f'{arm}.json')
            if (report['data_sha256'], report['tokens_sha256']) != (manifest_hash, tokens_hash):
                raise ValueError(f'Unexpected inputs for {variant}/{arm}')
            if report['results'] != replayed:
                raise ValueError(f'Independent replay disagrees with {variant}/{arm}')
        certificates[variant] = audit_routed_nfsm.audit(group)
    ceiling = RESULTS / 'edit_closure_statebench_risk_20261124' / 'routed-ceiling.json'
    if certificates != read(ceiling)['results']:
        raise ValueError('Independent certificate comparison disagrees with archive')

    counts = {name: {'cases': len(rows), 'exact': sum(row['exact'] for row in rows)}
              for name, rows in replayed.items()}
    if not counts['official']['cases'] or counts['official']['exact'] != counts['official']['cases']:
        raise ValueError('The official matched ceiling needs a nonempty set of perfect scores')
    return {'manifest': manifest_hash, 'tokens': tokens_hash, 'splits': counts,
            'configurations': certificates, 'official_maximum_advantage': 0.0}


def statebench_roster():
    path = RESULTS / 'edit_closure_factorized_route_20261124' / 'statebench-acceptance-ids.json'
    roster = read(path)
    counts, sources = Counter(), defaultdict(set)
    for cell in roster['cells']:
        samples = cell['samples']
        bucket = cell['bucket']
        if len(samples) != roster['rows_per_cell'] or len({r['source'] for r in samples}) != len(samples):
            raise ValueError(f'Unexpected cell coverage in {bucket}/{cell["family"]}')
        counts[bucket] += len(samples)
        sources[bucket].update(r['source'] for r in samples)
    cell_keys = {(cell['bucket'], cell['family']) for cell in roster['cells']}
    source_count = len(set().union(*sources.values()))
    if (len(cell_keys) != len(roster['cells']) or source_count != roster['source_ids'] or
            {key: len(value) for key, value in sources.items()} != roster['by_bucket_source_ids']):
        raise ValueError('Sealed roster counts disagree with its identity-only records')
    return {'sha256': sha(path), 'cases': dict(counts), 'sources': source_count,
            'cells': len(cell_keys), 'scored_by_audit': False}


def empirical():
    prior = RESULTS / 'edit_closure_read_value_20261124'
    archive = RESULTS / 'edit_closure_robust_20261124'
    complete = RESULTS / 'edit_closure_complete_20261124'
    with TemporaryDirectory() as directory:
        work = Path(directory)
        paths = SimpleNamespace(five=archive / 'five-confirmation.json', sgd=archive / 'sgd-confirmation.json',
                                prior_five=prior / 'confirmation.json', prior_sgd=prior / 'sgd.json',
                                independent=complete / 'confirmation.json', output=work / 'robust.json')
        robust.audit(paths)
        verification = read(paths.output)
        if verification != read(archive / 'verification-all.json'):
            raise ValueError('Recomputed paired comparisons disagree with the original receipt')
        bounds_path = work / 'bounds.json'
        bound.audit(paths.prior_five, complete / 'parser.joblib', bounds_path)
        bounds = read(bounds_path)
        if bounds != read(archive / 'bounds.json'):
            raise ValueError('Recomputed feasible-read bounds disagree with the original receipt')

    sgd_dir = RESULTS / 'edit_closure_sgd_refit_screen_20261125'
    temporal = RESULTS / 'edit_closure_sgd_temporal_screen_20261124' / 'roster.json'
    expected_reward = RESULTS / 'edit_closure_sgd_expected_reward_20261124' / 'roster.json'
    sgd.verify(sgd_dir, paths.sgd, temporal, expected_reward)
    sgd_screen = sgd_dir / 'screen.json'

    support = {}
    for cohort, comparisons in bounds['bounds'].items():
        current = comparisons['mi']
        n = current['dialogues']
        minimum = next(k for k in range(n + 1) if Fraction(n - k, n) ** n < Fraction(1, 40 * bounds['family']))
        support[cohort] = {'dialogues': n, 'improvable_dialogues': current['improvable_dialogues'],
                           'necessary_minimum': minimum, 'upper_bound': current['oracle_point_advantage'],
                           'bootstrap_zero_mass': current['bootstrap_mass_at_zero']}
    return {'robust': verification, 'refit_sgd': read(sgd_screen)['results'],
            'refit_sgd_sha256': sha(sgd_screen), 'fixed_decoder_mi_support': support,
            'fixed_decoder_bound_sha256': sha(archive / 'bounds.json')}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if not __debug__:
        cli.error('Archive verifiers require Python assertions to be enabled')
    if args.output.exists():
        cli.error('Use a new output path')
    torch.set_num_threads(2)
    atomic_json(args.output, {'statebench': statebench(), 'sealed_roster': statebench_roster(),
                              'empirical': empirical()})


if __name__ == '__main__':
    main()
