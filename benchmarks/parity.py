"""Numerical rank witnesses and a learned multiplicative updater for overwrite parity."""

from math import isqrt

import numpy as np
import torch

from .updaters import cube, fit_finite_gate, sign_code


def walsh_witness(variables):
    base = np.array([[1., 1.], [1., -1.]])
    matrix = np.ones((1, 1))
    for _ in range(variables):
        matrix = np.kron(matrix, base)
    dimension = len(matrix)
    if not np.array_equal(matrix @ matrix.T, dimension * np.eye(dimension)):
        raise RuntimeError('Future-query matrix is not orthogonal')
    witness = []
    for retained in sorted({variables + 1, dimension // 4, dimension // 2, dimension}):
        approximation = matrix.copy()
        approximation[retained:] = 0
        rms = float(np.sqrt(np.mean((matrix - approximation) ** 2)))
        witness.append({'rank': retained, 'optimal_unconstrained_rank_rms_on_witness': rms})
    return witness


@torch.no_grad()
def parity_rollout(model, initial, targets, choices, seed):
    rng = torch.Generator().manual_seed(seed)
    batch = torch.arange(128)
    truth_bits = torch.as_tensor(initial, dtype=torch.float32).clone()
    state = torch.cat((truth_bits, truth_bits.prod(-1, keepdim=True)), -1)
    correct = torch.ones(len(batch), dtype=torch.bool)
    noiseless = state.clone()
    max_module_error = 0.
    for index, value in zip(torch.as_tensor(targets), torch.as_tensor(choices, dtype=torch.float32)):
        truth_bits[batch, index] = value
        expected = truth_bits.prod(-1)
        for measured, amplitude in ((state, 0.2), (noiseless, 0.)):
            scores = model(torch.stack((measured[:, -1], measured[batch, index], value), -1)).squeeze(-1)
            max_module_error = max(max_module_error, float((scores - expected).abs().max()))
            noise = torch.rand(len(batch), generator=rng).mul(2 * amplitude).sub(amplitude)
            measured[batch, index] = value
            measured[:, -1] = sign_code(scores + noise)
            correct &= measured[:, -1] == expected
    return {'sequences': len(batch), 'updates_per_sequence': 256, 'whole_trajectory_exact': int(correct.sum()),
            'float32_state_bytes': state[0].numel() * state.element_size(), 'max_raw_error': max_module_error,
            'injected_output_noise_bound': 0.2}


def walsh_rollout(initial, targets, choices, masks):
    """Use the exact Walsh coordinate updates, zeroing only unavailable coordinates."""
    bits = initial.copy()
    variables = bits.shape[1]
    features = np.array([np.prod(bits[:, [i for i in range(variables) if mask & (1 << i)]], axis=1)
                         for mask in masks]).T
    index_of = {mask: i for i, mask in enumerate(masks)}
    maps = []
    for i in range(variables):
        bit = 1 << i
        maps.append(np.array([index_of.get(mask & ~bit, len(masks)) for mask in masks]))
    ok = np.ones(len(bits), dtype=bool)
    batch = np.arange(len(bits))
    codes = np.asarray(masks)
    for target, values in zip(targets, choices):
        bits[batch, target] = values
        padded = np.pad(features, ((0, 0), (0, 1)))
        scale = np.where(codes[None, :] & (1 << target[:, None]), values[:, None], 1)
        features = np.take_along_axis(padded, np.asarray(maps)[target], axis=1) * scale
        ok &= features[:, index_of[(1 << variables) - 1]] == bits.prod(axis=1)
    return {'dimension': len(masks), 'sequences': len(bits), 'updates_per_sequence': 256,
            'whole_trajectory_exact': int(ok.sum())}


def compare_parity(seeds):
    domain = cube(3)
    gates = {seed: fit_finite_gate(domain, domain.prod(-1, keepdim=True), seed) for seed in seeds}
    results = []
    for variables in (3, 5, 7, 9):
        width = 2 ** variables
        runs = []
        for seed, (model, certificate) in gates.items():
            rng = np.random.default_rng(seed + variables * 100)
            initial = rng.choice((-1, 1), (128, variables))
            targets = rng.integers(variables, size=(256, 128))
            choices = rng.choice((-1, 1), targets.shape)
            runs.append({'seed': seed, 'gate': certificate,
                         'nonlinear': parity_rollout(model, initial, targets, choices, seed),
                         'linear_full': walsh_rollout(initial, targets, choices, list(range(width))),
                         'linear_truncated': walsh_rollout(initial, targets, choices,
                                                           [width - 1, *(1 << i for i in range(variables))])})
        results.append({'variables': variables, 'minimum_exact_linear_dimension_new_value_only': width,
                        'strict_sign_readout_linear_dimension_lower_bound': isqrt(width - 1) + 1,
                        'minimum_exact_linear_dimension_old_and_new_value': 1,
                        'unconstrained_rank_witness': walsh_witness(variables), 'runs': runs})
    return results
