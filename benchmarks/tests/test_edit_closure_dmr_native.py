from types import SimpleNamespace
from fractions import Fraction

import numpy as np

from benchmarks import benchmark_edit_closure_dmr as benchmark
from benchmarks import audit_edit_closure_dmr_matching as assignment
from benchmarks import benchmark_edit_closure_sparse_value as scale
from benchmarks import edit_closure_dmr_native as native
from benchmarks import edit_closure_dmr_policy as policy
from theory_editclosure.noisy_value import sparse_background_value


def test_current_reference_annotation_provides_only_placeholders_to_policy():
    graph = {'v1 / OrderIntent': {':order-item': 'v2 / large coke || DrinkItem'}}
    other = {'v1 / OrderIntent': {':order-item': 'v2 / sprite || DrinkItem'}}
    reference = {'v1 / OrderIntent': {':order-item': {'v2 / reference': {':refer': 'T:0 N:v2'}}}}
    dialogue = {'conversationId': 'test', 'turns': [
        {'turnNumber': n, 'authorRole': 'customer', 'content': text, 'annotation': annotation}
        for n, text, annotation in ((0, 'a coke', graph), (1, 'a sprite', other), (2, 'that too', reference))]}
    [(public, values, gold)] = list(native.examples([dialogue]))
    assert [f.turn for f in public.fields] == [0, 1]
    assert values == ('large coke', 'sprite') and gold == (0,)
    assert public.queries == (native.Query(2, 0, ':order-item', 0, 1),)
    assert 'coke' not in repr(public) and 'sprite' not in repr(public)


def test_probabilistic_one_read_uses_a_normalized_joint_response_law():
    ctx = policy.Context.__new__(policy.Context)
    ctx.case = SimpleNamespace(fields=[SimpleNamespace(kind='drink', turn=i) for i in range(2)])
    ctx.prior = {True: np.array([[.6, .4]])}
    ctx.values = (('drink', 'coke'), ('drink', 'sprite'), ('drink', policy.UNKNOWN))
    ctx.value_index = {value: i for i, value in enumerate(ctx.values)}
    ctx.support = {'drink': np.arange(3)}
    ctx.conditional = np.array([[.7, .2, .1], [.4, .5, .1]])
    ctx.background = np.array([[.5, .4, .1], [.4, .5, .1]])
    ctx.fallback = 0
    factual = ctx.posterior(0, 'coke', True)
    assert np.isclose(factual.sum(), 1.)
    assert factual[0, 0].sum() > .6
    assert set(ctx.select()).issubset(policy.SELECTORS)
    assert ctx.materialize(((0, 2),), 0, 'unseen soda') == ((0, 'drink', 'unseen soda'),)


def test_closed_plan_enforces_distinct_conjunction_and_shared_binding():
    scores = np.array([[[.8, .1], [.08, .02]], [[.1, .5], [.39, .01]]])
    assert policy.independent(scores) == ((0, 0), (0, 1))
    assert policy.closed_decode(scores, (0, 0)) == ((0, 0), (1, 0))
    assert policy.closed_decode(scores, (-1, -1)) == ((0, 0), (1, 0))


def test_generic_matching_reproduces_the_specialized_decoder_when_source_modes_agree():
    scores = np.array([[[.8, .1], [.08, .02]], [[.5, .1], [.39, .01]]])
    assert assignment.matching(scores, (0, 0)) == policy.closed_decode(scores, (0, 0))


def test_measured_sparse_and_dense_algorithms_match_exact_arithmetic():
    f = Fraction
    prior, keep, writes = (f(1, 4), f(1, 2), f(1, 4)), f(3, 4), (f(1, 16), f(1, 8), f(1, 16))
    background, mixture = (f(1, 2), f(1, 4), f(1, 4)), (f(1, 4), f(1, 2), f(1, 4))
    residual = [{0: f(1, 2), 1: f(1, 4)}, {1: f(1, 2)}, {0: f(1, 4), 2: f(1, 2)}]
    _, answer = sparse_background_value(prior, keep, writes, background, mixture, residual)
    entries = sorted((col, row, val) for row, vals in enumerate(residual) for col, val in vals.items())
    observed, source, sparse = zip(*entries, strict=True)
    args = (np.asarray(prior, dtype=float), float(keep), np.asarray(writes, dtype=float),
            np.asarray(background, dtype=float), np.asarray(mixture, dtype=float),
            np.asarray(source), np.asarray(observed), np.asarray(sparse, dtype=float))
    assert abs(scale.sparse(*args)-float(answer)) < 1e-14
    assert abs(scale.dense_rows(*args)-float(answer)) < 1e-14


def test_scoring_credits_reordered_conjuncts_and_separates_address_from_literal():
    fields = (native.Field(0, 'v2', 'drink', 'order-item', 'customer'),
              native.Field(1, 'v2', 'drink', 'order-item', 'customer'),
              native.Field(1, 'v3', 'drink', 'order-item', 'customer'))
    case = native.Case('test', 2, 'both', fields, (native.Query(2, 0, 'order-item', 0, 2),
                                                 native.Query(2, 0, 'order-item', 1, 2)))
    values, gold = ('coke', 'sprite', 'coke'), (0, 1)
    np.testing.assert_array_equal(benchmark.plan_hits(case, values, gold,
                                  ((1, 'drink', 'sprite'), (0, 'drink', 'coke'))), [1, 2, 2, 1])
    np.testing.assert_array_equal(benchmark.plan_hits(case, values, gold,
                                  ((1, 'drink', 'sprite'), (2, 'drink', 'coke'))), [1, 2, 1, 1])
