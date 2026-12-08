from itertools import product

import pytest

from benchmarks.edit_closure_dag_bitmap import BitmapDAG
from benchmarks.edit_closure_dag_text import execute, learn, parse_context, parse_edit
from benchmarks.results.edit_closure_blind_intake_20261126.verify_dag_text import exact_interval
from experiments.data import Program, context_text


def test_learns_only_queried_gates_with_public_root_operands():
    p = Program(2, (('AND', (0, 1)), ('AND', (2, 0))))
    samples = [(context_text(p, [a, b]), f'SET v0 B{a}', [(2, a & b), (3, 1)]) for a, b in product((0, 1), repeat=2)]
    fit = learn(samples, ('AND',))
    assert fit['query_labels'] == 8 and fit['grounded_labels'] == 4
    states, calls = execute(context_text(p, [1, 0]), ['SET v1 B1', 'SET v1 B1', 'SET v0 B0'], fit['table'])
    assert states == [(1, 0, 0, 0), (1, 1, 1, 1), (1, 1, 1, 1), (0, 1, 0, 0)]
    assert calls == [2, 0, 2]
    with pytest.raises(ValueError, match='complete local truth table'):
        learn(samples[:-1], ('AND',))


def test_text_parser_rejects_future_sources_and_multiple_or_old_value_edits():
    with pytest.raises(ValueError, match='Non-topological'):
        parse_context('PROGRAM\nv0 INPUT\nv1 INPUT\nv2 AND v0 v2\nVALUES\nv0 B1 v1 B0')
    for edit in ('SET v0 B1 OLD B0', 'SET v0 B1\nSET v1 B0'):
        with pytest.raises(ValueError, match='one new-value SET'):
            parse_edit(edit)


def test_repeated_writes_do_not_propagate_through_canceled_reconvergence():
    program = Program(2, (('COPY', (0,)), ('NOT', (0,)), ('XOR', (2, 3)), ('AND', (4, 1)),
                          ('XOR', (2, 2)), ('COPY', (6,))))
    table = [{'operation': op, 'operands': values, 'output': output}
             for a in (0, 1) for op, values, output in (('COPY', (a,), a), ('NOT', (a,), 1-a))]
    table.extend({'operation': op, 'operands': (a, b), 'output': output}
                 for a, b in product((0, 1), repeat=2) for op, output in (('XOR', a ^ b), ('AND', a & b)))
    edits = ['SET v0 B1', 'SET v0 B1', 'SET v0 B0', 'SET v1 B1']
    states, calls = execute(context_text(program, [0, 0]), edits, table)
    assert calls == [4, 0, 4, 1]
    assert states[0] == states[3] == (0, 0, 0, 1, 1, 0, 0, 0)
    assert states[1] == states[2] == (1, 0, 1, 0, 1, 0, 0, 0)
    assert states[4] == (0, 1, 0, 1, 1, 1, 0, 0)


def test_bitmap_updates_keep_topological_order_across_machine_words():
    rules = tuple(('COPY', (i-1 if i > 2 else 0,)) for i in range(2, 71))
    program = Program(2, (*rules, ('XOR', (70, 70)), ('COPY', (71,))))

    def gate(operation, values):
        return values[0] if operation == 'COPY' else values[0] ^ values[1]

    state = BitmapDAG(program, [0, 0], gate=gate)
    assert state.update(0, 1) == 70
    assert state.state() == (1, 0, *((1,)*69), 0, 0)
    assert state.update(0, 1) == 0
    assert state.update(0, 0) == 70
    assert state.state() == (0,)*73


def test_exact_paired_distribution_exposes_unsupported_positive_lower_bound():
    assert exact_interval([0, 1], 1, 160) == [50., 0., 100.]
    assert exact_interval([1, 1], 1, 160) == [100., 100., 100.]
