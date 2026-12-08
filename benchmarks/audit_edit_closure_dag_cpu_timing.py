"""Time equal-output CPU DAG rollouts with the same learned local gate table."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

from experiments.data import Program, digest, evaluate
from experiments.io import atomic_json, sha
from . import dag, edit_closure_dag_screen as screen
from .edit_closure_dag_bitmap import BitmapDAG


METHODS = ('full_skip_noops', 'descendants_skip_noops', 'editclosure', 'editclosure_bitmap')
ROUNDS = 12


class Recompute:
    """Maintain the same state while ignoring whether descendants keep their values."""

    def __init__(self, graph, initial, gate, descendants):
        self.graph = graph
        self.gate = gate
        self.values = [*initial, *([0]*len(graph.rules))]
        full = tuple(range(graph.roots, graph.n))
        self.schedule = (tuple(tuple(sorted(graph.reachable(root)-{root})) for root in range(graph.roots))
                         if descendants else (full,)*graph.roots)
        self.recompute(full)

    def recompute(self, nodes):
        for node in nodes:
            operation, parents = self.graph.rules[node-self.graph.roots]
            self.values[node] = self.gate(operation, tuple(self.values[p] for p in parents))

    def update(self, root, value):
        if not 0 <= root < self.graph.roots or value not in (0, 1):
            raise ValueError('Expected a binary root assignment')
        if self.values[root] == value:
            return 0
        self.values[root] = value
        nodes = self.schedule[root]
        self.recompute(nodes)
        return len(nodes)

    def state(self):
        return tuple(self.values)


def learned_gate(table):
    truth = {(row['operation'], tuple(row['operands'])): row['output'] for row in table}

    def gate(op, inputs):
        return truth[op, inputs]

    return gate


def timed_trace(case, table, method):
    start = perf_counter_ns()
    graph, initial = screen.candidate.parse_context(case['initial_prompt'])
    gate = learned_gate(table)
    if method in ('editclosure', 'editclosure_bitmap'):
        implementation = dag.IncrementalDAG if method == 'editclosure' else BitmapDAG
        state = implementation(graph, initial, gate=gate)
    else:
        state = Recompute(graph, initial, gate, descendants=method == 'descendants_skip_noops')
    snapshots = [state.state()]
    initialized = perf_counter_ns()
    calls = 0
    for text in case['edit_prompts']:
        calls += state.update(*screen.candidate.parse_edit(text))
        snapshots.append(state.state())
    end = perf_counter_ns()
    return snapshots, calls, initialized-start, end-initialized


def inputs(args):
    lock, fit, roster = screen.inputs(args)
    expected = screen.read(args.predictions)
    screen.verify_packet(expected, lock, sha(args.lock))
    counts = screen.read(args.work)
    bound = {key: sha(getattr(args, key)) for key in ('fit', 'lock', 'predictions', 'roster')}
    if (expected['arm'] != screen.CANDIDATE or any(counts[k] != value for k, value in bound.items())
            or counts['scheduler'] != sha(dag.__file__) or counts['executor'] != sha(screen.candidate.__file__)):
        raise ValueError('The timing cases, learned table or gate counts changed from the verified audit')
    cases = []
    for case, row, work in zip(roster['cases'], expected['rows'], counts['trace_records'], strict=True):
        if screen.case_key(case) != row['key'] or work['key'] != row['key'] or row['input'] != digest(case):
            raise ValueError('The locked CPU timing cases are not aligned')
        states = [tuple(map(int, s)) for s in row['states']]
        calls = dict(zip(METHODS, (work['changed_full_recompute_calls'], work['reachability_recompute_calls'],
                                   work['gate_calls'], work['gate_calls']), strict=True))
        cases.append((case, states, calls))
    return cases, fit['fit']['table'], roster['entries'], bound


def verify_bitmap(entries, table):
    gate = learned_gate(table)
    checked = 0
    for rows in entries.values():
        for row in rows:
            graph = Program.from_dict(row['program'])
            for bits in product((0, 1), repeat=graph.roots):
                heap = dag.IncrementalDAG(graph, bits, gate=gate)
                bitmap = BitmapDAG(graph, bits, gate=gate)
                initial = tuple(evaluate(graph, bits))
                if bitmap.state() != heap.state() or bitmap.state() != initial:
                    raise ValueError('The bitmap schedule changed the initial state')
                for root, old in enumerate(bits):
                    for value in (0, 1):
                        expected = tuple(evaluate(graph, (*bits[:root], value, *bits[root+1:])))
                        if bitmap.update(root, value) != heap.update(root, value) or bitmap.state() != expected:
                            raise ValueError('The bitmap schedule changed a single-root transition')
                        if value != old:
                            if bitmap.update(root, old) != heap.update(root, old) or bitmap.state() != initial:
                                raise ValueError('The bitmap schedule changed a restored state')
                        checked += 1
    return checked


def round_times(cases, table, order):
    elapsed = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for method in order:
        for case, expected, calls in cases:
            states, work, initial, updates = timed_trace(case, table, method)
            if states != expected or work != calls[method]:
                raise ValueError(f'{method} did not reproduce the states or gate counts for {screen.case_key(case)}')
            group = elapsed[method][case['group']]
            group[0] += initial
            group[1] += updates
    return {m: dict(elapsed[m]) for m in METHODS}


def run(args):
    cases, table, entries, bound = inputs(args)
    exhaustive = verify_bitmap(entries, table)
    round_times(cases, table, METHODS)
    samples = []
    for i in range(ROUNDS):
        offset = i % len(METHODS)
        order = METHODS[offset:] + METHODS[:offset]
        elapsed = round_times(cases, table, order)
        samples.append({'order': order, 'elapsed_ns_by_group': elapsed})

    def summarize(group):
        methods = {}
        for method in METHODS:
            durations = [[sum(group_time[i] for key, group_time in sample['elapsed_ns_by_group'][method].items()
                              if group is None or key == group) for i in (0, 1)] for sample in samples]
            init, updates = zip(*durations, strict=True)
            methods[method] = {'init_ns_median': median(init), 'update_and_state_ns_median': median(updates),
                               'update_and_state_ns_range': [min(updates), max(updates)],
                               'total_ns_median': median([a+b for a, b in durations])}
        return methods

    result = summarize(None)
    bitmap_source = Path(__file__).with_name('edit_closure_dag_bitmap.py')
    atomic_json(args.output, {'stage': 'dag_closed_single_thread_cpu_timing', 'source': sha(__file__), **bound,
                              'scheduler': sha(dag.__file__), 'bitmap': sha(bitmap_source),
                              'bitmap_single_root_writes_checked': exhaustive, 'work': sha(args.work), 'host': platform.platform(),
                              'python': platform.python_version(), 'cases': len(cases), 'rounds': samples,
                              'summary': result, 'groups': {cell: summarize(cell)
                                                           for cell in dict.fromkeys(c['group'] for c, _, _ in cases)}})
    print({m: {'initialization_ms': result[m]['init_ns_median']/1e6,
               'updates_and_output_ms': result[m]['update_and_state_ns_median']/1e6,
               'total_ms': result[m]['total_ns_median']/1e6} for m in METHODS}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('roster', 'fit', 'lock', 'predictions', 'work', 'output'):
        cli.add_argument('--' + name, required=True, type=Path)
    run(cli.parse_args())
