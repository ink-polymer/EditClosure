import numpy as np

from benchmarks import benchmark_edit_closure_version_conflicts as experiment


def test_overwrite_preserves_version_specific_read_and_copy_values():
    rng = np.random.default_rng(123)
    for mode in ('same_value_overwrite', 'different_value_overwrite'):
        kinds, addresses, state, response, mass, groups = experiment.make_worlds(rng, mode, 'distinct_endpoints')
        assert tuple(kinds) == (0, 1, 2, 0)
        assert np.all(addresses[:, 0] == 3)
        assert np.all(addresses[:, 3] != addresses[:, 4])
        assert np.all((state[:, 0] == response) == (mode == 'same_value_overwrite'))
        for endpoint in (3, 4):
            copied_old_version = addresses[:, endpoint] == experiment.PAID
            assert np.any(copied_old_version)
            assert np.array_equal(state[copied_old_version, endpoint], response[copied_old_version])
        assert np.isclose(mass.sum(), 1.)
        assert groups[-2:] == (0, 0)


def test_same_literal_and_type_do_not_make_two_versions_the_same_address():
    state = np.array([[1, 0, 2, 1, 1]])
    old_and_new = np.array([[3, 1, 2, 0, 3]])
    groups = (-1, -1, -1, -1, -1)
    prediction = ((3, 1), (1, 0), (2, 2), (3, 1), (3, 1))
    hits = experiment.outcome(np.array([0, 1, 2, 0]), old_and_new, state, np.ones(1), prediction, groups)
    np.testing.assert_array_equal(hits, [1., 1., .5, 0.])


def test_shared_value_repair_alone_can_miss_the_global_optimum():
    scores = np.array([[[.98, .01], [.10, .10]], [[.01, .97], [.60, .01]]])
    groups = (-1, -1)
    relaxed = experiment.relaxed_matching(scores, groups)
    assert relaxed == ((0, 0), (0, 1))
    assert not experiment.assignments_valid(relaxed, groups)
    fixed = experiment.repair_values(scores, relaxed)
    assert experiment.assignments_valid(fixed, groups)
    exact = experiment.closed_decode(scores, groups)
    assert exact == experiment.generic_exact(scores, groups) == ((0, 0), (1, 0))
    assert experiment.objective(scores, exact) > experiment.objective(scores, fixed)
    assert np.isclose(experiment.exact_address_enumeration(scores, groups), experiment.objective(scores, exact))
