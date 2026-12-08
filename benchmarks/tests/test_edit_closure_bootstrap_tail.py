from itertools import product

import numpy as np
import pytest

from benchmarks import edit_closure_bootstrap_tail as tail
from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_integer_bootstrap_tail as integer_tail


def test_known_rare_zero_event_blocks_a_positive_formal_verdict(monkeypatch):
    rows = [{'key': [i], 'endpoints': 0} for i in range(129)]
    points = np.array([[1., 0.] if i < 11 else [1., 1.] for i in range(129)])[:, :, None]
    family = 13_149
    assert (118/129)**129 > .025/family
    monkeypatch.setattr(gate, 'sgd_intervals', lambda *args: (np.array([[8.53, .01, 20.]]), 129))
    rule = {'metrics': ['state'], 'controls': ['control']}
    result = gate.comparisons(rows, points, rule, family)['state']['comparisons']['control']
    assert result['ci_pp'] == [0., 20.]
    assert result['verdict'] == 'inconclusive'
    assert not result['passed']


def test_uses_dialogue_totals_and_handles_both_directions():
    rows = [{'key': [i]} for i in (1, 1, 2, 3)]
    diff = np.array([1., -1., 0., 1.])
    differences = np.column_stack((diff, -diff))[:, :, None]
    bands = np.array([[[25., 2., 50.]], [[-25., -50., -2.]]])
    expected = np.array([[[25., 0., 50.]], [[-25., -50., 0.]]])
    np.testing.assert_array_equal(tail.guard_zero(rows, differences, bands, 1), expected)


def test_enough_positive_dialogues_keep_a_positive_bound():
    rows = [{'key': [i]} for i in range(129)]
    diff = np.array([float(i < 13) for i in range(129)])[:, None, None]
    bands = np.array([[[10., .01, 20.]]])
    assert (116/129)**129 < .025/13_149
    np.testing.assert_array_equal(tail.guard_zero(rows, diff, bands, 13_149), bands)


def test_copy_replicates_without_labels_cannot_supply_evidence_of_zero():
    rows = [{'key': [i], 'endpoints': int(i == 0)} for i in range(3)]
    differences = np.array([[[1., 1.]], [[0., 0.]], [[0., 0.]]])
    bands = np.array([[[33., 1., 80.], [100., 100., 100.]]])
    adjusted = tail.guard_zero(rows, differences, bands, 1)
    np.testing.assert_array_equal(adjusted, [[[33., 0., 80.], [100., 100., 100.]]])


def test_mixed_tail_counts_a_disjoint_event_and_not_an_approximation():
    units = [-2, -1, 0, 1, 3]
    qualifying, nonpositive = 0, 0
    for sample in product(units, repeat=len(units)):
        positives = [v for v in sample if v > 0]
        qualifying += not positives or (len(positives) == 1 and (min(sample) <= -positives[0]
                                                                or sum(2*v <= -positives[0] for v in sample) >= 2))
        nonpositive += sum(sample) <= 0
    assert 0 < gate.nonpositive_draws(np.asarray(units)) == qualifying <= nonpositive


def test_integer_tail_coefficient_count_matches_enumerated_draws():
    totals = (-2, -1, 0, 0, 1, 5)
    counted = sum(sum(items) <= 0 for items in product(totals, repeat=len(totals)))
    assert integer_tail.nonpositive_integer_draws(totals) == counted
    assert integer_tail.nonpositive_integer_draws((0, 1, 2)) == 1
    assert integer_tail.nonpositive_integer_draws((-3, -1)) == 4


@pytest.mark.parametrize(('scale', 'loss_perturbation'), ((1., 0.), (.25, 0.), (.25, 1e-7)))
def test_original_sgd_draws_miss_a_tail_with_more_than_two_losses(scale, loss_perturbation):
    n, family = 128, 108
    cluster = (4,)*9 + (-1,)*2 + (0,)*(n-11)
    scores, rows = [], []
    for i, total in enumerate(cluster):
        for _ in range(max(1, abs(total))):
            rows.append({'key': [i], 'endpoints': 0})
            scores.append([[scale*int(total > 0)], [(scale+loss_perturbation)*int(total < 0)]])
    scores = np.asarray(scores)
    diff, units, labels = gate.paired_differences(rows, scores)
    raw = gate.sgd_intervals(rows, diff[:, :, 0], family)[0][:, None]
    previous = gate.guard_mixed_tail(units, labels, tail.guard_zero(rows, diff, raw, family), family)
    assert previous[0, 0, 1] > 0.
    exact = integer_tail.nonpositive_integer_draws(integer_tail.integer_lattice(scale*np.asarray(cluster)))
    assert exact*40*family > n**n
    if loss_perturbation:
        signed = units[:, 0, 0]
        assert integer_tail.nonpositive_integer_draws(integer_tail.integer_lattice(signed)) is None
        ratios = [float(value).as_integer_ratio() for value in signed]
        assert integer_tail.nonpositive_integer_draws(integer_tail.upper_lattice(ratios, 4)) == exact
    result = gate.comparisons(rows, scores, {'metrics': ['state'], 'controls': ['peer']}, family)
    observed = result['state']['comparisons']['peer']
    assert observed['ci_pp'] == [0., previous[0, 0, 2]]
    assert observed['verdict'] == 'inconclusive' and not observed['passed']


def test_upper_lattice_keeps_single_ulp_differences_when_rounding():
    values = (-.25, 0., .25, np.nextafter(.25, np.inf))
    ratios = [float(value).as_integer_ratio() for value in values]
    assert integer_tail.upper_lattice(ratios, 4) == (-1, 0, 1, 2)


def test_original_english_draws_miss_a_provable_mixed_tail():
    # This fixture uses the current 180-comparison English family and the
    # actual 500,000 paired draws. A small win and loss can cancel.
    n = 105
    rows = [{'key': [i], 'endpoints': 1} for i in range(n)]
    delta = np.r_[np.full(8, .75), .001, -.001, np.zeros(n-10)]
    points = np.column_stack((np.maximum(delta, 0.), np.maximum(-delta, 0.)))
    scores = np.repeat(points[:, :, None], 2, axis=2)
    diff, units, _ = gate.paired_differences(rows, scores)
    family = 180
    raw = gate.english_intervals(rows, diff, family).transpose(1, 2, 0)
    assert (tail.guard_zero(rows, diff, raw, family)[..., 1] > 0.).all()
    assert gate.nonpositive_draws(units[:, 0, 0])*40*family > n**n
    rule = {'metrics': ['state', 'copy_source'], 'controls': ['control']}
    for order, bound in ((slice(None), 0), (slice(None, None, -1), 1)):
        observed = gate.comparisons(rows, scores[:, order], rule, family)
        for metric in rule['metrics']:
            result = observed[metric]['comparisons']['control']
            assert result['verdict'] == 'inconclusive' and not result['passed']
            assert result['ci_pp'][bound] == 0.


def test_mixed_copy_tail_counts_only_draws_with_a_labeled_dialogue():
    signed = np.array([-1., 1., 1., 1., 1.])
    units = np.r_[signed, 0., 0.][:, None, None]
    units = np.repeat(units, 2, axis=2)
    labels = np.array([1, 1, 1, 1, 1, 0, 0])
    bands = np.array([[[35., 1., 100.], [35., 1., 100.]]])
    events = gate.nonpositive_draws(units[:, 0, 0])
    assert (events-2**7)/(7**7-2**7) < events/7**7
    for family in (1, 2, 180):
        got = gate.guard_mixed_tail(units, labels, bands.copy(), family)
        assert (got[0, 0, 1] == 0.) == (events*40*family > 7**7)
        assert (got[0, 1, 1] == 0.) == ((events-2**7)*40*family > 7**7-2**7)


def test_two_smaller_losses_can_refute_a_positive_lower_bound():
    n, family = 320, 180
    rows = [{'key': [i], 'endpoints': 1} for i in range(n)]
    delta = np.r_[np.full(8, .75), .125, -.0625, np.zeros(n-10)]
    points = np.column_stack((np.maximum(delta, 0.), np.maximum(-delta, 0.)))
    scores = np.repeat(points[:, :, None], 2, axis=2)
    diff, units, labels = gate.paired_differences(rows, scores)
    raw = gate.english_intervals(rows, diff, family).transpose(1, 2, 0)
    assert ((n-9)**n)*40*family < n**n
    assert gate.nonpositive_draws(units[:, 0, 0])*40*family > n**n
    assert (raw[..., 1] > 0.).all()
    fixed = gate.guard_mixed_tail(units, labels, raw.copy(), family)
    np.testing.assert_array_equal(fixed[..., 1], 0.)
    np.testing.assert_array_equal(fixed[..., (0, 2)], raw[..., (0, 2)])


def test_large_sparse_paired_tail_matches_binomial_and_detects_false_sign():
    from math import comb

    # Packed coefficient storage exceeds its size cap for this lattice.
    n = 626
    supp = (-1,)*300+(1,)*326
    expected = sum(comb(n,k)*326**k*300**(n-k) for k in range(n//2+1))
    assert integer_tail.nonpositive_integer_draws(supp) == expected
    # The observed pre-read diagnostic made the old Monte Carlo upper
    # endpoint negative on the 626-dialogue roster.
    deltas = np.r_[np.zeros(546), np.full(47,-1), np.ones(23), np.full(8,-2), -3, -6]
    bands = np.array([[[-2.62,-5.85,-.0024]]])
    corrected = integer_tail.guard_integer_tail(deltas[:,None,None],np.ones(n),bands,12224)
    assert corrected[0,0,2] == 0.
