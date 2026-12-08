"""Measure the frozen DMR decoder and exact matching at identical plans."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import platform
from statistics import median
from time import perf_counter_ns
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from experiments.io import atomic_json, sha
from . import audit_edit_closure_dmr_matching as checked
from . import audit_edit_closure_dmr_read_signal as frozen


bench = frozen.bench
policy = bench.policy
REPEATS = 9
SEED = 21207
CHANNELS = ('truthful', 'sampled_iid25')
SOLVERS = {'closed': policy.closed_decode}


def matching_on_verified_scores(scores, groups):
    """Use address matching after an external check of the common value mode."""
    if len(groups) == 1:
        return policy.independent(scores)
    peak = scores.max(axis=2)
    chosen = peak.argmax(axis=1)
    by_group = defaultdict(list)
    for i, group in enumerate(groups):
        if group >= 0:
            by_group[group].append(i)
    for substates in by_group.values():
        with np.errstate(divide='ignore'):
            _, addresses = linear_sum_assignment(np.log(peak[substates]), maximize=True)
        chosen[substates] = addresses
    return tuple((int(a), int(scores[i, a].argmax())) for i, a in enumerate(chosen))


SOLVERS['matching'] = matching_on_verified_scores


def input_tensor(ctx, paid, response):
    tensors = []

    def capture(scores, groups):
        tensors.append((scores, groups))
        return SOLVERS['closed'](scores, groups)

    with patch.object(policy, 'closed_decode', capture):
        result = policy.decode(ctx, paid, response, selector_only=True)['candidate']
    if len(tensors) != 1:
        raise ValueError('A timed response did not issue exactly one candidate decode')
    return tensors[0], result


def evaluate_timing(solver, examples, mode):
    a = perf_counter_ns()
    with_solver = policy.decode
    if mode == 'solver':
        for _, _, _, inputs in examples:
            solver(*inputs)
    else:
        for ctx, q, y, _ in examples:
            with_solver(ctx, q, y, selector_only=True)
    return perf_counter_ns()-a


def time_batch(examples, mode):
    timings = {name: [] for name in SOLVERS}
    names = tuple(SOLVERS)
    for i in range(REPEATS+1):
        # Use the same frame order and an untallied warm-up for both solvers.
        for name in (names if i % 2 == 0 else names[::-1]):
            solver = SOLVERS[name]
            with patch.object(policy, 'closed_decode', solver):
                elapsed = evaluate_timing(solver, examples, mode)
            if i:
                timings[name].append(elapsed)
    medians = {name: median(values)/1e6 for name, values in timings.items()}
    return {'median_batch_ms': medians, 'matching_speedup': medians['closed']/medians['matching'],
            'per_repeat_batch_ns': timings}


def examples(name, panel, weights, model):
    paths, train, source, retained, archived, _ = panel
    keys = {tuple(row['key']): row for row in archived}
    if len(keys) != len(archived):
        raise ValueError('Frozen DMR rows repeat a frame')
    stimuli, receipt = defaultdict(list), []
    embedding_map = bench.task.features(paths.cache, train, source, weights)
    random = np.random.default_rng(SEED+(name == 'test'))
    for case, values, gold in bench.task.examples(retained):
        key = case.dialogue, case.turn
        row = keys.pop(key)
        ctx = policy.Context(case, embedding_map, model)
        q = ctx.select()['terminal']
        if row['reads']['terminal'] != [case.fields[q].turn, case.fields[q].node]:
            raise ValueError('The timed decoder must use the original one-read address')
        truth = values[q]
        support = ctx.support[case.fields[q].kind]
        replace = random.random() < policy.NOISE
        synthetic = ctx.values[int(random.choice(support))][1] if replace else truth
        names = ('all', 'conjunction' if any(g >= 0 for g in ctx.groups) else 'without_conjunction')
        for channel, response in zip(CHANNELS, (truth, synthetic), strict=True):
            (scores, groups), original = input_tensor(ctx, q, response)
            fast = matching_on_verified_scores(scores, groups)
            if fast != checked.matching(scores, groups) or ctx.materialize(fast, q, response) != original:
                raise ValueError(f'Timed solvers returned distinct plans at {key}/{channel}')
            factual_scores = bench.plan_hits(case, values, gold, original)
            if channel == 'truthful' and factual_scores.tolist() != row['scores']['candidate'][0]:
                raise ValueError('The original truthful result differs from the frozen archive')
            inputs = ctx, q, response, (scores, groups)
            for group in names:
                stimuli[channel, group].append(inputs)
            receipt.append({'key': list(key), 'channel': channel, 'address': row['reads']['terminal'],
                            'response_sha256': sha256(response.encode()).hexdigest(), 'matches_truth': response == truth,
                            'solver_output': [list(pair) for pair in fast], 'shape': list(scores.shape),
                            'joint_enumeration': names[1] == 'conjunction'})
    if keys or len(stimuli['truthful', 'all']) != len(archived):
        raise ValueError('A timed batch omitted an original DMR frame')
    return stimuli, receipt


def run(args):
    panels = {name: frozen.panel(args, name == 'test') for name in ('dev', 'test')}
    lock = {'stage': 'frozen_native_dmr_equal_output_cost', 'source': sha(__file__),
            'matching_check': sha(checked.__file__), 'source_panels': {n: panel[-1] for n, panel in panels.items()},
            'model': sha(args.heads), 'read_budget': 1, 'seed': SEED, 'repeats': REPEATS,
            'channels': list(CHANNELS), 'replacement_rate': policy.NOISE,
            'scope': ['solver uses the same preconstructed scores', 'post_read includes posterior, thresholding, solver and materialization'],
            'warmup_rounds_per_batch': 1, 'interleave': 'alternate first arm', 'cpu_threads': 1}
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output/'lock.json'
    atomic_json(lock_path, lock, replace=False)
    heads = joblib.load(args.heads)
    results, receipts = {}, {}
    with threadpool_limits(limits=1):
        for name, panel in panels.items():
            batches, receipts[name] = examples(name, panel, args.weights, heads)
            results[name] = {c: {} for c in CHANNELS}
            for (channel, cohort), rows in batches.items():
                if rows:
                    results[name][channel][cohort] = {'frames': len(rows), **{
                        mode: time_batch(rows, mode) for mode in ('solver', 'post_read')}}
            print(f'{name}: {len(receipts[name])} fixed responses have identical plans.', flush=True)
    path = args.output/'equal-plans.json'
    atomic_json(path, {'lock': sha(lock_path), 'panels': receipts}, replace=False)
    atomic_json(args.output/'times.json', {'lock': sha(lock_path), 'plans': sha(path), 'host': platform.machine(),
                'numpy': np.__version__, 'scipy': scipy.__version__, 'panels': results}, replace=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('train', 'dev', 'test', 'heads', 'fit', 'dev-cache', 'test-cache', 'weights', 'archive', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())
