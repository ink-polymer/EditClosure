"""Certify exact address matching or fall back to closed decoding on fixed inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_version_conflicts as prior


REPEATS = 9


def certified_decode(scores, groups):
    relaxed = prior.relaxed_matching(scores, groups)
    if prior.assignments_valid(relaxed, groups):
        return relaxed, 'direct'

    # The row-wise maxima give an upper bound over all shared assignments.
    # For the matched addresses, intersect the maximizing values of their users.
    common = {}
    for row, (address, _) in zip(scores, relaxed, strict=True):
        values = row[address]
        maximizers = values == values.max()
        if address in common:
            common[address] &= maximizers
            if not common[address].any():
                return prior.closed_decode(scores, groups), 'fallback'
        else:
            common[address] = maximizers
    return tuple((a, int(common[a].argmax())) for a, _ in relaxed), 'common_tied_mode'


def timing(inputs):
    results = {'closed': [], 'certified': []}
    for round_index in range(REPEATS+1):
        order = tuple(results) if round_index % 2 == 0 else tuple(reversed(results))
        for name in order:
            solver = prior.closed_decode if name == 'closed' else certified_decode
            start = perf_counter_ns()
            for scores, groups in inputs:
                solver(scores, groups)
            elapsed = perf_counter_ns()-start
            if round_index:
                results[name].append(elapsed)
    medians = {name: median(values)/1e6 for name, values in results.items()}
    return {'median_ms': medians, 'closed_over_certified': medians['closed']/medians['certified'],
            'rounds_ns': results}


def audit(archive, output):
    frozen_path = archive/'lock.json'
    scores_path = archive/'scores.json'
    programs_path = archive/'paired-programs.json'
    frozen = json.loads(frozen_path.read_text())
    archived = json.loads(scores_path.read_text())
    programs = json.loads(programs_path.read_text())
    implementation = Path(prior.__file__)
    if (frozen['seed'] != prior.SEED or frozen['cases_per_group'] != prior.CASES
            or frozen['implementation'] != sha(implementation)
            or frozen['closed_decoder'] != sha(implementation.with_name('edit_closure_dmr_policy.py'))
            or archived['lock'] != sha(frozen_path) or programs['lock'] != archived['lock']
            or archived['outputs'] != sha(programs_path)):
        raise ValueError('The original program generator, decoder or evidence changed')

    output.mkdir(parents=True, exist_ok=True)
    lock = output/'lock.json'
    atomic_json(lock, {'stage': 'frozen_version_conflict_matching_certificate', 'source': sha(__file__),
                       'archive_lock': sha(frozen_path), 'archive_scores': sha(scores_path),
                       'archive_programs': sha(programs_path), 'read_budget': frozen['read_budget'],
                       'timed_rounds': REPEATS, 'warmup_rounds': 1, 'cpu_threads': 1}, replace=False)
    rng = np.random.default_rng(prior.SEED)
    all_inputs, branch_records, summary = [], {}, {}
    for version, relation in prior.GROUPS:
        group = f'{version}/{relation}'
        branch_records[group] = []
        summary[group] = {channel: Counter() for channel in prior.CHANNELS}
        for program_index in range(prior.CASES):
            kinds, gold_plans, states, paid, probabilities, groups = prior.make_worlds(rng, version, relation)
            case = {channel: [] for channel in prior.CHANNELS}
            for c, (channel, noise) in enumerate(prior.CHANNELS.items()):
                replay = np.zeros((len(prior.METHODS), len(prior.METRICS)))
                for response in range(prior.VALUES):
                    weights = probabilities*((1.-noise)*(paid == response)+noise/prior.VALUES)
                    mass = weights.sum()
                    scores = prior.candidate_scores(gold_plans, states, weights/mass, len(kinds))
                    closed = prior.closed_decode(scores, groups)
                    relaxed = prior.relaxed_matching(scores, groups)
                    repaired = prior.repair_values(scores, relaxed)
                    certified, action = certified_decode(scores, groups)
                    if certified != closed or not prior.assignments_valid(certified, groups):
                        raise ValueError(f'Non-equivalent output at {group}/{program_index}/{channel}/{response}')
                    optimum = prior.objective(scores, closed)
                    from_matching = action != 'fallback'
                    if from_matching and abs(prior.objective(scores, relaxed)-optimum) > 1e-11:
                        raise ValueError('A matching certificate failed to attain the relaxation bound')
                    for i, plan in enumerate((closed, relaxed, repaired)):
                        replay[i] += prior.outcome(kinds, gold_plans, states, weights, plan, groups)
                    prior_modes = all(len(set(modes[active])) <= 1 for active, modes in
                                      zip((scores.max(axis=2) > 0.).T, scores.argmax(axis=2).T, strict=True))
                    summary[group][channel].update({action: 1, 'responses': 1,
                                                   'address_wide_certificate': int(prior_modes),
                                                   'additional_certificate': int(from_matching and not prior_modes),
                                                   'repair_already_optimal': int(optimum-prior.objective(scores, repaired) <= 1e-11)})
                    all_inputs.append((scores, groups))
                    case[channel].append({'action': action, 'optimum': optimum,
                                          'relaxed_bound': prior.objective(scores, relaxed), 'plan': certified})
                expected = programs['matrix'][group][program_index][c]
                np.testing.assert_allclose(replay, expected, atol=1e-12, rtol=0.)
            branch_records[group].append(case)
        print(f'{group}: {sum(n["responses"] for n in summary[group].values())} archived responses checked', flush=True)

    results = output/'branch-results.json'
    atomic_json(results, {'lock': sha(lock), 'groups': branch_records}, replace=False)
    with threadpool_limits(limits=1):
        elapsed = timing(all_inputs)
    atomic_json(output/'scores.json', {'lock': sha(lock), 'branches': sha(results), 'groups': summary,
                                       'timing': elapsed}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--archive', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    audit(args.archive, args.output)
