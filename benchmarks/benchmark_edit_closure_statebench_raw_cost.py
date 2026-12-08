"""Time matched CPU executors from original StateBench prompts with the frozen router."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from experiments.io import atomic_json, sha
from . import edit_closure_statebench_rescreen as statebench
from .audit_edit_closure_statebench_prefix_equivalence import originals
from .matched_torch import eval_projected, init_projector, program
from .matched_statebench_data import state_vector
from .run_raw_statebench import symbolic_replay


ROUNDS = 7


def timed(call):
    start = perf_counter()
    result = call()
    return result, 1000*(perf_counter()-start)


def run(campaign, checkpoint, output):
    paths = SimpleNamespace(lock=campaign/'freeze.json', roster=campaign/'roster.json',
                            routes=campaign/'routes.json', bundles=campaign/'bundles')
    locked, groups = statebench.routed_packet(paths)
    statebench.verify_inputs(locked, paths)
    if sha(checkpoint) != locked['models']['projected.pt']:
        raise ValueError('Expected the frozen projected gate weights')
    public, specs = statebench.read_public(paths.roster, paths.bundles)
    roles = statebench.read(statebench.DECISIONS)['results']
    tables = {group: {(row['shape'], row['registers'], row['literals']): row['decision']
                     for row in result['reader']} for group, result in roles.items()}
    gold = originals(paths.bundles)
    model, _ = init_projector()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.eval()

    def parse_route(key):
        group, _ = key
        _, ops, _ = statebench.shared_input(public[key], specs.get(group), tables.get(group))
        return tuple(map(tuple, ops))

    panel = {}
    for group, rows in groups.items():
        keys = [(group, r['id']) for r in rows]
        labels = [state_vector(gold[k].expected) for k in keys]
        routes = [parse_route(k) for k in keys]
        expected_routes = [tuple(map(tuple, row['route'])) for row in rows]
        if routes != expected_routes or any(not route for route in routes):
            raise ValueError(f'Frozen route changed in {group}')
        raw = [program(public[k]['prefix']+'\nFinal state:') for k in keys]
        route_only = sum(a == b for a,b in zip(raw, routes, strict=True))
        raw_correct = sum(state_vector(symbolic_replay(route)) == truth for route, truth in zip(raw, labels, strict=True))
        timings = defaultdict(list)
        for round_number in range(ROUNDS+1):
            active, elapsed = timed(lambda: [parse_route(k) for k in keys])
            if round_number:
                timings['routing_ms'].append(elapsed)
            learners = {'integer': lambda: [state_vector(symbolic_replay(p)) for p in active],
                        'projected': lambda: eval_projected(model, active, 'cpu')}
            order = list(learners) if round_number % 2 == 0 else list(reversed(learners))
            for name in order:
                predictions, elapsed_exec = timed(learners[name])
                if predictions != labels:
                    raise ValueError(f'Raw-text path prediction changed in {group}/{name}')
                if round_number:
                    timings[f'{name}_execute_ms'].append(elapsed_exec)
                    timings[f'{name}_total_ms'].append(elapsed+elapsed_exec)
        panel[group] = {'cases': len(keys), 'operations': sum(map(len, routes)), 'cached_role_route_exact': len(keys),
                        'unadapted_canonical_routes_equal': route_only, 'unadapted_canonical_terminal_exact': raw_correct,
                        'median_ms': {k: median(v) for k,v in timings.items()}, 'timing_samples_ms': dict(timings)}
    if sum(c['cases'] for c in panel.values()) != 500:
        raise ValueError('Expected all 500 locked programs')
    atomic_json(output, {'kind': 'raw text with cached frozen role lookup, then identical routed input',
                'code': sha(__file__), 'lock': sha(paths.lock), 'projected_weights': sha(checkpoint),
                'cpu': platform.machine(), 'torch': str(torch.__version__), 'threads': torch.get_num_threads(),
                'rounds': ROUNDS, 'groups': panel}, replace=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for item in ('campaign', 'checkpoint', 'output'):
        parser.add_argument('--'+item, type=Path, required=True)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
