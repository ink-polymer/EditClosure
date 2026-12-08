"""Fit the closed DAG updater per seed and compare its matched public trajectories."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from itertools import product
import json
from math import gcd
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np

from experiments.audit import read_audited_evaluations
from experiments.analyze import write_csv
from experiments.data import apply_edit, context_text, edit_text, evaluate, sample_case
from experiments.integrity import CELLS, schedules
from experiments.io import atomic_json, read_checked_json, read_frozen_run, sha, sync_parent
from experiments.metrics import TrajectoryMetrics
from experiments.run import evaluation_case_seed
from . import edit_closure_dag_text as candidate
from .results.edit_closure_blind_intake_20261126 import verify_dag_text as original


METRICS = ('whole_state_exact', 'whole_trajectory_exact', 'changed', 'unchanged')
PRIMARY = METRICS[0]
DRAWS, BOOTSTRAP_SEED = 2_000, 3301


@lru_cache(maxsize=1024)
def exact_interval(cluster, sample_width, family):
    """Evaluate the frozen exact bootstrap on the formal program roster."""
    if not cluster or sample_width <= 0 or family <= 0:
        raise ValueError('The exact DAG bootstrap needs programs, comparisons and scored outcomes')
    n = len(cluster)
    origin = min(cluster)
    offsets = [value-origin for value in cluster]
    stride = gcd(*offsets)
    scale = 100./(n*sample_width)
    point = sum(cluster)*scale
    if stride == 0:
        return [point, point, point]

    # With Q = P**n, comparing coefficients in P*Q' = n*P'*Q gives
    # k*p[0]*q[k] = sum(((n+1)*j-k)*p[j]*q[k-j] for positive j <= k).
    counts = Counter(offset//stride for offset in offsets)
    constant = counts.pop(0)
    terms = sorted(counts.items())
    coefficients = [constant**n]
    cumulative = coefficients[0]
    tail_divisor = 40*family
    total = n**n
    targets = total, (tail_divisor-1)*total
    endpoints = []

    for degree in range(n*terms[-1][0]+1):
        if degree:
            numerator = 0
            for offset, count in terms:
                if offset > degree:
                    break
                numerator += ((n+1)*offset-degree)*count*coefficients[degree-offset]
            coefficient, remainder = divmod(numerator, degree*constant)
            if remainder or coefficient < 0:
                raise ValueError('Invalid exact DAG bootstrap coefficient')
            coefficients.append(coefficient)
            cumulative += coefficient
        while len(endpoints) < len(targets) and cumulative*tail_divisor >= targets[len(endpoints)]:
            endpoints.append((n*origin+degree*stride)*scale)
        if len(endpoints) == len(targets):
            return [point, *endpoints]
    raise ValueError('Incomplete exact DAG bootstrap distribution')


def trajectory(config, entry, cell, schedule, fit, seed, root, reference):
    case_seed = evaluation_case_seed(config, entry, schedule)
    horizons = config['evaluation']['horizons']
    case = sample_case(entry, random.Random(case_seed), max(horizons), config['protocol'], schedule)
    graph, roots = case['program'], case['initial']
    public = context_text(graph, roots)
    edits = [edit_text(e['index'], e['new']) for e in case['edits']]
    predictions, work = candidate.execute(public, edits, fit['table'])
    vectors = [''.join(map(str, state)) for state in predictions]
    relative = f'seed_{seed}/evaluation/symbolic_shards/{cell}_{entry["id"]}_{schedule}.json'
    symbolic = read_checked_json(root/relative, reference['raw_shards'][relative], 'Exact reference shard changed')
    if (symbolic['seed_case'] != case_seed or symbolic['initial_inputs'] != roots
            or symbolic['public_edits'] != [{k: v for k, v in e.items() if k != 'old_private'} for e in case['edits']]):
        raise ValueError('Candidate and exact reference did not receive the same program instance')
    truth = evaluate(graph, roots)
    labels = [''.join(map(str, truth))]
    metric = TrajectoryMetrics(truth, predictions[0])
    rows = []
    for t, (e, state, used) in enumerate(zip(case['edits'], predictions[1:], work, strict=True), 1):
        address, value = e['index'], e['new']
        if roots[address] == value and used:
            raise ValueError('A no-op edit invoked a learned gate')
        roots = apply_edit(roots, address, value)
        truth = evaluate(graph, roots)
        labels.append(''.join(map(str, truth)))
        metric.step(truth, state, graph.reachable(address))
        if t in horizons:
            rows.append({'program_id': entry['id'], 'cell': cell, 'schedule': schedule, 'seed': seed,
                         'horizon': t, **metric.snapshot()})
    if symbolic['prediction_trace'] != labels:
        raise ValueError('The original exact reference disagrees with the raw program')
    return {'program_id': entry['id'], 'cell': cell, 'schedule': schedule, 'seed': seed, 'seed_case': case_seed,
            'initial_text': public, 'edits': edits, 'predictions': vectors, 'reference': labels,
            'gate_calls': work, 'vector_equivalence': vectors == labels}, rows


def panels(rows):
    groups = defaultdict(dict)
    for row in rows:
        bucket = groups[row['cell'], row['horizon']]
        key = row['program_id'], row['schedule'], row['seed']
        if key in bucket:
            raise ValueError('A paired DAG result contains a repeated trajectory')
        bucket[key] = row
    return groups


def counts(rows, keys, metric, shape):
    if metric in METRICS[:2]:
        hit = np.array([int(rows[key][metric]) for key in keys], dtype=np.int64).reshape(shape)
        return hit, np.ones(shape, dtype=np.int64)
    a, n = np.array([(rows[key][metric+'_numerator'], rows[key][metric+'_denominator']) for key in keys]).T
    return a.reshape(shape), n.reshape(shape)


def paired_row(a, b, n, draws, family):
    if not n.sum():
        return {'candidate_pct': None, 'baseline_pct': None, 'pp': None, 'verdict': 'undefined',
                'interval': 'zero_denominator', 'regressed_records': 0, 'improved_records': 0}
    diff = a-b
    den = n.sum(axis=(1, 2))
    per_program = diff.sum(axis=(1, 2))
    if family is not None:
        if not np.all(den == den[0]):
            raise ValueError('The exact DAG comparison requires equal program denominators')
        interval = exact_interval(tuple(sorted(map(int, per_program))), int(den[0]), family)
        ci = 'exact_program_cluster_bonferroni_95'
    elif not per_program.any():
        interval = [0., 0., 0.]
        ci = 'program_cluster_95'
    else:
        active = (draws @ den) > 0
        numerator = draws @ per_program
        denominator = draws @ den
        low, high = np.quantile(100.*numerator[active]/denominator[active], (.025, .975))
        interval = [100.*float(diff.sum()/n.sum()), float(low), float(high)]
        ci = 'program_cluster_95'
    point, low, high = interval
    verdict = 'win' if low > 0 else 'loss' if high < 0 else 'tie' if point == low == high == 0. else 'inconclusive'
    return {'candidate_pct': 100.*float(a.sum()/n.sum()), 'baseline_pct': 100.*float(b.sum()/n.sum()), 'pp': interval,
            'verdict': verdict, 'interval': ci, 'regressed_records': int((diff < 0).sum()),
            'improved_records': int((diff > 0).sum()), 'supported_records': int((n > 0).sum())}


def comparisons(config, closed, files):
    expected = config['methods'] + config['baselines']
    methods = {m: defaultdict(dict) for m in expected}
    for source, _ in files.values():
        for cell, rows in panels(source['records']).items():
            bucket = methods[source['method']][cell]
            if rows.keys() & bucket.keys():
                raise ValueError('Repeated seed/program in an audited DAG arm')
            bucket.update(rows)
    candidate_panels = panels(closed)
    horizons, edit_schedules = config['evaluation']['horizons'], schedules(config)
    seeds = config['seeds']
    cells = set(product(CELLS, horizons))
    if set(candidate_panels) != cells or any(set(m) != cells for m in methods.values()):
        raise ValueError('Incomplete DAG comparison groups or horizons')
    family = len(cells)*(len(expected)-1)
    output = []
    for cell in CELLS:
        for h in horizons:
            left = candidate_panels[cell, h]
            programs = sorted({pid for pid, _, _ in left})
            keys = list(product(programs, edit_schedules, seeds))
            if set(keys) != left.keys():
                raise ValueError('The candidate DAG programs do not cover every seed and schedule')
            shape = len(programs), len(edit_schedules), len(seeds)
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            draw = rng.multinomial(len(programs), np.full(len(programs), 1/len(programs)), size=DRAWS).astype(float)
            for metric in METRICS:
                a, n = counts(left, keys, metric, shape)
                for m in expected:
                    right = methods[m][cell, h]
                    if right.keys() != left.keys():
                        raise ValueError(f'Unpaired DAG trajectory for {m}, {cell}, {h}')
                    b, other = counts(right, keys, metric, shape)
                    if not np.array_equal(n, other):
                        raise ValueError(f'Unpaired DAG metric denominators for {m}, {cell}, {h}, {metric}')
                    primary = metric == PRIMARY and m != 'symbolic'
                    for index, s in enumerate((None, *edit_schedules)):
                        where = slice(None) if s is None else slice(index-1, index)
                        aa, bb, nn = a[:, where], b[:, where], n[:, where]
                        common = {'cell': cell, 'horizon': h, 'schedule': s, 'metric': metric,
                                  'control': m, 'programs': len(programs)}
                        result = paired_row(aa, bb, nn, draw, family if primary and s is None else None)
                        output.append({**common, 'seed_count': len(seeds), **result})
                        if len(seeds) > 1:
                            for j, seed in enumerate(seeds):
                                one = slice(j, j+1)
                                result = paired_row(aa[..., one], bb[..., one], nn[..., one], draw, None)
                                output.append({**common, 'seed': seed, 'seed_count': 1, **result})
    return family, output


def write(root, output, config, files, stage):
    """Publish all paired rows together with immutable candidate traces and fit receipts."""
    _, frozen, data, _ = read_frozen_run(root)
    if config != frozen:
        raise ValueError('DAG data and audited configuration differ')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.paired-dag-', dir=output.parent) as tmp:
        folder = Path(tmp)/'report'
        folder.mkdir()
        trace_path = folder/'candidate.jsonl.gz'
        records, fits, equivalent = [], {}, defaultdict(int)
        with trace_path.open('wb') as stream, gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as tape:
            for seed in config['seeds']:
                fit = original.supervised(root, config, data, seed)
                fits[str(seed)] = fit
                reference = files[f'seed_{seed}/evaluation/symbolic.json'][0]
                for cell in CELLS:
                    for entry, schedule in product(data['splits'][cell], schedules(config)):
                        trace, rows = trajectory(config, entry, cell, schedule, fit, seed, root, reference)
                        records.extend(rows)
                        equivalent['trajectories'] += 1
                        equivalent['matching_trajectories'] += trace['vector_equivalence']
                        equivalent['state_vectors'] += len(trace['predictions'])
                        equivalent['matching_state_vectors'] += sum(a == b for a, b in zip(trace['predictions'], trace['reference'], strict=True))
                        tape.write((json.dumps(trace, separators=(',', ':'))+'\n').encode())
        family, table = comparisons(config, records, files)
        csv_path = folder/'comparisons.csv'
        tabular = [{k: v for k, v in row.items() if k != 'pp'} |
                   dict(zip(('delta_pp', 'ci95_low_pp', 'ci95_high_pp'), row['pp'] or (None,)*3, strict=True))
                   for row in table]
        write_csv(csv_path, tabular)
        report = {'stage': stage, 'source': sha(__file__), 'solver': sha(candidate.__file__),
                  'fit_source': sha(original.__file__), 'data_sha256': data['sha256'], 'config_sha256': sha(root/'config.json'),
                  'evaluation_sha256': {path: digest for path, (_, digest) in files.items()}, 'fits': fits,
                  'candidate_trace_sha256': sha(trace_path), 'csv_sha256': sha(csv_path),
                  'exact_reference_equivalence': dict(equivalent),
                  'primary_family': family, 'descriptive_draws': DRAWS, 'descriptive_seed': BOOTSTRAP_SEED,
                  'comparison_rows': table}
        atomic_json(folder/'comparisons.json', report)
        folder.rename(output)
        sync_parent(output)
    return report


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    audit, config, files = read_audited_evaluations(args.root)
    if not audit['complete'] or not audit['strict_one_transition']:
        raise ValueError('The diagnostic needs a complete, audited single-transition DAG archive')
    write(args.root, args.output, config, files, 'archived_diagnostic')


if __name__ == '__main__':
    main()
