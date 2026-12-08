"""Compare exact incremental execution with the existing full evaluator."""

from heapq import heappop, heappush
import json
from operator import and_, or_, xor
import random
from statistics import median
from time import perf_counter_ns

from experiments.data import evaluate, generate_program


BINARY = {'AND': and_, 'OR': or_, 'XOR': xor}


class IncrementalDAG:
    def __init__(self, program, initial, *, gate=None):
        self.program = program.validate()
        self.gate = gate
        if gate is None:
            self.values = evaluate(program, initial)
        else:
            if len(initial) != program.roots or any(value not in (0, 1) for value in initial):
                raise ValueError('Invalid root assignments')
            self.values = list(initial)
            for op, parents in program.rules:
                self.values.append(gate(op, tuple(self.values[p] for p in parents)))
        self.children = [[] for _ in range(program.n)]
        for node, (_, parents) in enumerate(program.rules, program.roots):
            for parent in set(parents):
                self.children[parent].append(node)

    def update(self, target, value):
        if not 0 <= target < self.program.roots or value not in (0, 1):
            raise ValueError('Expected a binary root assignment')
        if self.values[target] == value:
            return 0
        self.values[target] = value
        pending = []
        queued = set()

        def enqueue(parent):
            for child in self.children[parent]:
                if child not in queued:
                    queued.add(child)
                    heappush(pending, child)

        enqueue(target)
        evaluated = 0
        while pending:
            node = heappop(pending)
            op, parents = self.program.rules[node - self.program.roots]
            previous = self.values[node]
            if self.gate is not None:
                value = self.gate(op, tuple(self.values[p] for p in parents))
            elif op == 'COPY':
                value = self.values[parents[0]]
            elif op == 'NOT':
                value = 1 - self.values[parents[0]]
            else:
                value = BINARY[op](self.values[parents[0]], self.values[parents[1]])
            evaluated += 1
            if value != previous:
                self.values[node] = value
                enqueue(node)
        return evaluated

    def state(self):
        return tuple(self.values)


def verify(program, initial, edits):
    incremental = IncrementalDAG(program, initial)
    roots = list(initial)
    counts = {'gate_evaluations': 0, 'changed_edit_gate_evaluations': 0,
              'noop_edits': 0, 'changed_edits': 0}
    for target, value in edits:
        changed = roots[target] != value
        roots[target] = value
        cost = incremental.update(target, value)
        if incremental.state() != tuple(evaluate(program, roots)):
            raise RuntimeError('Incremental result differs from recomputation')
        counts['gate_evaluations'] += cost
        counts['changed_edit_gate_evaluations'] += cost if changed else 0
        counts['changed_edits' if changed else 'noop_edits'] += 1
    return counts


def time_rollout(program, initial, edits, incremental):
    start = perf_counter_ns()
    if incremental:
        state = IncrementalDAG(program, initial)
        state.state()
        initialized = perf_counter_ns()
        for target, value in edits:
            state.update(target, value)
            state.state()
    else:
        roots = list(initial)
        tuple(evaluate(program, roots))
        initialized = perf_counter_ns()
        for target, value in edits:
            roots[target] = value
            tuple(evaluate(program, roots))
    return initialized - start, perf_counter_ns() - initialized


def compare_dag():
    groups = []
    for size in (32, 128, 512):
        rng = random.Random(20261123 + size)
        totals = {'gate_evaluations': 0, 'changed_edit_gate_evaluations': 0,
                  'noop_edits': 0, 'changed_edits': 0}
        timing = {False: [0, 0], True: [0, 0]}
        payload = {False: 0, True: 0}
        count = 0
        programs = []
        for program_index in range(12):
            program = generate_program(rng, size, 8, 'fanout' if program_index % 2 else 'chains')
            initial = [rng.randrange(2) for _ in range(program.roots)]
            edits = [(rng.randrange(program.roots), rng.randrange(2)) for _ in range(256)]
            counts = verify(program, initial, edits)
            for key in totals:
                totals[key] += counts[key]
            state = IncrementalDAG(program, initial)
            static_bytes = len(json.dumps(program.public(), separators=(',', ':')).encode())
            index_bytes = 4 * (program.n + 1 + sum(map(len, state.children)))
            payload[False] += static_bytes + program.roots
            payload[True] += static_bytes + index_bytes + program.n
            samples = {False: [], True: []}
            for trial in range(5):
                for method in (False, True) if trial % 2 == 0 else (True, False):
                    samples[method].append(time_rollout(program, initial, edits, method))
            for method in timing:
                for part in range(2):
                    timing[method][part] += median(sample[part] for sample in samples[method])
            count += len(edits)
            programs.append({'program_id': program.template_hash(), **counts})
        groups.append({
            'nodes': size, 'programs': programs, 'edits': count, **totals,
            'full_gate_evaluations': count * (size - 8),
            'full_changed_edit_gate_evaluations': totals['changed_edits'] * (size - 8),
            'full_initialization_seconds': timing[False][0] / 1e9,
            'incremental_initialization_seconds': timing[True][0] / 1e9,
            'full_update_and_all_read_seconds': timing[False][1] / 1e9,
            'incremental_update_and_all_read_seconds': timing[True][1] / 1e9,
            'full_serialized_state_bytes_mean': payload[False] / len(programs),
            'incremental_serialized_state_bytes_mean': payload[True] / len(programs),
        })
    return groups
