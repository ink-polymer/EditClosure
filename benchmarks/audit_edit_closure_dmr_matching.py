"""Compare the DMR decoder to generic maximum-weight bipartite matching."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_dmr as bench
from . import edit_closure_dmr_native as task
from . import edit_closure_dmr_policy as policy


def matching(scores, groups):
    peak = scores.max(axis=2)
    value = scores.argmax(axis=2)
    # Scores for each fixed address use the same conditional value law in DMR.
    # Reject applications where a field's maximizing value differs by endpoint.
    for col, mode in zip(peak.T, value.T, strict=True):
        if len(set(mode[col > 0.])) > 1:
            raise ValueError('Shared value choices prevent reduction to address matching')
    separate = peak.argmax(axis=1)
    by_group = defaultdict(list)
    for i, name in enumerate(groups):
        if name >= 0:
            by_group[name].append(i)
    for ids in by_group.values():
        with np.errstate(divide='ignore'):
            _, assigned = linear_sum_assignment(np.log(peak[ids]), maximize=True)
        separate[ids] = assigned
    return tuple((int(q), int(value[i, q])) for i, q in enumerate(separate))


def run(args):
    frozen, packet = (bench.read(args.output/p) for p in ('lock.json', 'prediction-scores.json'))
    if (packet['lock'] != sha(args.output/'lock.json') or frozen['head'] != sha(args.heads)
            or frozen['embedding_cache'] != sha(args.cache) or frozen['inputs']['dev'] != sha(args.dev)
            or frozen['inputs']['train'] != sha(args.train)):
        raise ValueError('Only the frozen DMR replays are valid for the matching comparison')
    training, panel = task.load(args.train), task.load(args.dev)
    embeddings = task.features(args.cache, training, panel, args.weights)
    model = joblib.load(args.heads)
    by_key = {tuple(r['key']): r for r in packet['rows']}
    objective_checks, branch_checks, different_plans, different_scores = 0, 0, 0, 0
    source_match = policy.closed_decode

    def checked(scores, groups):
        nonlocal objective_checks
        candidate = matching(scores, groups)
        original = source_match(scores, groups)
        if not np.isclose(sum(np.log(scores[i, a, v]) for i, (a, v) in enumerate(candidate)),
                          sum(np.log(scores[i, a, v]) for i, (a, v) in enumerate(original)), rtol=0., atol=1e-11):
            raise ValueError('Generic matching and closed decoding optimize different objectives')
        objective_checks += 1
        return candidate

    for case, values, gold in task.examples(panel):
        key = case.dialogue, case.turn
        if key not in by_key:
            continue
        frame = by_key.pop(key)
        ctx = policy.Context(case, embeddings, model)
        q = next(i for i, field in enumerate(case.fields) if [field.turn, field.node] == frame['reads']['terminal'])
        support = ctx.support[case.fields[q].kind]
        for response in dict.fromkeys((values[q], *(ctx.values[i][1] for i in support))):
            left = policy.decode(ctx, q, response, selector_only=True)['candidate']
            with patch.object(policy, 'closed_decode', checked):
                right = policy.decode(ctx, q, response, selector_only=True)['candidate']
            branch_checks += 1
            different_plans += left != right
            different_scores += not np.array_equal(bench.plan_hits(case, values, gold, left),
                                                   bench.plan_hits(case, values, gold, right))
    if by_key or objective_checks != branch_checks:
        raise ValueError('The matching comparison omitted locked frames')
    atomic_json(args.output/'generic-matching.json', {'frames': len(frozen['roster']), 'responses': branch_checks,
                'equal_log_objectives': objective_checks, 'different_plans': different_plans,
                'different_summary_scores': different_scores, 'selected_addresses_fixed': True,
                'predictions': sha(args.output/'prediction-scores.json')}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('output', 'train', 'dev', 'heads', 'cache', 'weights'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
