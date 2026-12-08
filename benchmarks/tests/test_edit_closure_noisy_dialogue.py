from dataclasses import replace
from itertools import combinations

import numpy as np

from benchmarks.edit_closure_noisy_dialogue import (
    Prefix, certificate, condition, design, ec2_remaining, joint_readout, reading, valid_prior,
)


def fixture():
    p = np.array([.01, .05, .18, .76])
    q = np.array([.32, .24, .32, .12])
    return Prefix('d', 's', 3, (p, q), ((0, (1, p, 1., np.zeros(4))), (1, (2, q, 1., np.zeros(4)))),
                  (2, 3), (2, 3))


def test_replacement_joint_matches_latent_enumeration():
    p = np.array([.1, .2, .2, .5])
    w = np.array([.1, .12, .06, .12])
    keep, epsilon = .6, .25
    usual = np.array([0., 0., .5, .5])
    sensor = (1-epsilon)*np.eye(4) + epsilon*usual
    update = keep*np.eye(4) + w
    exact = np.einsum('i,iy,iz->yz', p, sensor, update)
    table, masses, aware, _ = joint_readout(p, keep, w, epsilon)
    assert np.allclose(table, exact)
    assert np.allclose(table.sum(axis=1), masses)
    assert (aware == exact.argmax(axis=1)).all()


def test_ec2_matches_explicit_pair_count():
    j = np.array([[.2, .05], [.1, .65]])
    other = [.3, .7]
    worlds = [(y, (z, t), j[y, z]*other[t]) for y in range(2) for z in range(2) for t in range(2)]
    expected = 0.
    for y in range(2):
        block = [(label, w) for signal, label, w in worlds if signal == y]
        expected += j[y].sum()*sum(a*b for (z, a), (z2, b) in combinations(block, 2) if z != z2)
    assert np.isclose(ec2_remaining(j, j.sum(axis=1), np.sum(np.square(other))), expected)


def test_candidates_do_not_depend_on_hidden_values():
    row = fixture()
    a = design(row, .25)
    b = design(replace(row, fields=(3, 2), reference=(3, 2)), .25)
    assert a[:3] == b[:3]
    assert all(np.array_equal(x, y) for left, right in zip(a[3], b[3], strict=True)
               for x, y in zip(left, right, strict=True))


def test_schema_conditioning_affects_only_available_fields():
    row = replace(fixture(), anchors=fixture().anchors[:1], fields=(2,))
    adjusted = condition(row, 0.)
    assert np.allclose(adjusted.posterior[0], [0., 0., .18/.94, .76/.94])
    assert np.array_equal(adjusted.posterior[1], row.posterior[1])
    assert np.allclose(valid_prior(np.array([1., 0., 0., 0.]), .0), [0., 0., .5, .5])


def test_same_logged_field_reuses_one_corrupted_value():
    row = fixture()
    for kind in ('iid', 'burst', 'shift'):
        for seed in range(12):
            assert reading(row, 0, 4, .5, kind, seed) == reading(replace(row, turn=8), 0, 4, .5, kind, seed)


def test_certificate_uses_one_prefix_per_original_dialogue():
    rows = [{'dialogue': k, 'service': 's', 'turn': i,
             'audit': {'chosen_error': .2, 'max_error': .4, 'oracle_gap': .1}}
            for k in range(5) for i in range(4)]
    result = certificate(rows, .05)
    assert result['chosen_error']['n'] == 5
    assert len({k for k, _, _ in result['sample']}) == 5
    assert result['oracle_gap']['mean'] <= result['regret_upper'] <= 1
