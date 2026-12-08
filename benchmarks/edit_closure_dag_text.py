"""Fit closed Boolean gates from sampled labels and execute the public DAG grammar."""

from collections import Counter, defaultdict
from itertools import product
import re

from experiments.data import ARITY, Program
from .dag import IncrementalDAG


NODE = re.compile(r'v(0|[1-9][0-9]*)\Z')
BIT = re.compile(r'B([01])\Z')


def token_index(token, pattern):
    match = pattern.fullmatch(token)
    if match is None:
        raise ValueError(f'Invalid DAG token {token!r}')
    return int(match[1])


def parse_context(text):
    lines = text.splitlines()
    if len(lines) < 5 or lines[0] != 'PROGRAM' or lines[-2] != 'VALUES':
        raise ValueError('Expected a PROGRAM followed by its root VALUES')
    roots, rules = 0, []
    for i, line in enumerate(lines[1:-2]):
        words = line.split()
        if len(words) < 2 or token_index(words[0], NODE) != i:
            raise ValueError('DAG rules must have contiguous topological addresses')
        _, op, *args = words
        if op == 'INPUT' and not args and not rules:
            roots += 1
        elif op in ARITY and len(args) == ARITY[op]:
            rules.append((op, tuple(token_index(arg, NODE) for arg in args)))
        else:
            raise ValueError(f'Unexpected DAG operation {op!r}')
    program = Program(roots, tuple(rules)).validate()
    tokens = lines[-1].split()
    if len(tokens) != 2*roots or any(token_index(t, NODE) != i for i, t in enumerate(tokens[::2])):
        raise ValueError('Expected one ordered initial value per public root')
    return program, tuple(token_index(t, BIT) for t in tokens[1::2])


def parse_edit(text):
    words = text.split()
    if len(words) != 3 or words[0] != 'SET':
        raise ValueError('Expected one new-value SET instruction')
    return token_index(words[1], NODE), token_index(words[2], BIT)


def learn(examples, operators):
    """Read only nominated targets whose operand bits are public at this edit."""
    counts = defaultdict(Counter)
    labels = 0
    for context, edit, targets in examples:
        graph, roots = parse_context(context)
        index, value = parse_edit(edit)
        if index >= graph.roots:
            raise ValueError('Only roots may be edited')
        after = (*roots[:index], value, *roots[index+1:])
        for address, output in targets:
            labels += 1
            if not 0 <= address < graph.n or type(output) is not int or output not in (0, 1):
                raise ValueError('Invalid sampled target')
            if address < graph.roots:
                continue
            op, parents = graph.rules[address-graph.roots]
            if all(p < graph.roots for p in parents):
                counts[op, tuple(after[p] for p in parents)][output] += 1
    domain = {(op, values) for op in operators for values in product((0, 1), repeat=ARITY[op])}
    if domain != set(counts) or any(len(outcomes) != 1 for outcomes in counts.values()):
        raise ValueError('Sampled query labels do not identify one complete local truth table')
    return {'query_labels': labels, 'grounded_labels': sum(sum(c.values()) for c in counts.values()),
            'table': [{'operation': op, 'operands': values, 'output': next(iter(counts[op, values])),
                       'support': sum(counts[op, values].values())} for op, values in sorted(domain)]}


def execute(context, edits, table):
    graph, roots = parse_context(context)
    truth_table = {(r['operation'], tuple(r['operands'])): r['output'] for r in table}
    if len(truth_table) != len(table):
        raise ValueError('Duplicate learned local gate')

    def gate(op, operands):
        return truth_table[op, operands]

    state = IncrementalDAG(graph, roots, gate=gate)
    predictions, work = [state.state()], []
    for text in edits:
        work.append(state.update(*parse_edit(text)))
        predictions.append(state.state())
    return predictions, work
