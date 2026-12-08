"""Matched-weight writeback experiment with ex-ante horizons and disturbances."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from experiments.io import atomic_json, sha
from .updaters import ADD, COPY, LocalWriter, decode, encode, sign_code


HORIZONS = (32, 128, 512, 2048)
RADII = (0., .05, .15, .25, .40, .75)
MODULUS = 100
BITS = 7
REPLICATES = 128


def frozen_writer(certificate):
    gates = []
    for name, outputs in (('writer', 1), ('full_adder', 2)):
        gate = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, outputs))
        gate.load_state_dict({name: torch.tensor(vals) for name, vals in certificate[name]['weights'].items()})
        gates.append(gate)
    return LocalWriter(*gates, modulus=MODULUS, project=False).eval()


@torch.no_grad()
def experiment(writer, regime, replicates=REPLICATES, horizons=HORIZONS, radii=RADII):
    rng = torch.Generator().manual_seed(20261123)
    n = len(radii) * replicates
    radius = torch.tensor(radii).repeat_interleave(replicates)[:, None]
    initial = torch.randint(MODULUS, (replicates, 2), generator=rng).repeat(len(radii), 1)
    truth = initial.clone()
    state = encode(truth, BITS).repeat(2, 1, 1)
    survives = torch.ones(2 * n, dtype=torch.bool)
    row = torch.arange(2 * n)
    directed = torch.randint(2, (replicates, BITS), generator=rng).mul(2).sub(1)
    results = []
    for t in range(1, max(horizons) + 1):
        address = t % 2
        kind = ADD if regime == 'copy_and_increment' and t % 5 == 0 else COPY
        if kind == ADD:
            arg = torch.randint(MODULUS, (replicates,), generator=rng).repeat(len(radii))
            truth[:, address] = (truth[:, address] + arg) % MODULUS
        else:
            arg = torch.full((n,), 1 - address)
            truth[:, address] = truth[:, 1 - address]
        edits = torch.stack((torch.full_like(arg, kind), torch.full_like(arg, address), arg), -1).repeat(2, 1)
        raw = writer(state, edits)[row, address]
        if regime == 'copy_fixed_sign':
            unit = directed
        else:
            unit = torch.rand((replicates, BITS), generator=rng).mul(2).sub(1)
        noisy = raw + (radius * unit.repeat(len(radii), 1)).repeat(2, 1)
        state[:, address] = torch.cat((sign_code(noisy[:n]), noisy[n:]))
        exact = (decode(state) == truth.repeat(2, 1)).all(-1)
        survives &= exact
        if t in horizons:
            for m, name in enumerate(('projected', 'soft')):
                for k, rho in enumerate(radii):
                    cells = slice(m*n+k*replicates, m*n+(k+1)*replicates)
                    results.append({'regime': regime, 'rho': rho, 'steps': t, 'method': name,
                                    'final_exact': int(exact[cells].sum()),
                                    'whole_exact': int(survives[cells].sum()), 'cases': replicates})
    return results


def execute(source, output):
    torch.set_num_threads(1)
    data = json.loads(source.read_bytes())
    samples = []
    for run in data['runs']:
        cert = run['certificate']
        writer = frozen_writer(cert)
        writer_margin = 1 - cert['writer']['max_error']
        adder_margin = 1 - cert['full_adder']['max_error']
        for regime in ('copy_fixed_sign', 'copy_random', 'copy_and_increment'):
            rows = experiment(writer, regime)
            if any(r['whole_exact'] != REPLICATES for r in rows
                   if r['method'] == 'projected' and r['rho'] < writer_margin):
                raise RuntimeError('A projected runtime result contradicted the writeback margin prediction')
            samples.extend({'seed': run['seed'], **r} for r in rows)
        print({'seed': run['seed'], 'write_margin': writer_margin, 'carry_margin': adder_margin}, flush=True)
    atomic_json(output, {'input_sha256': sha(source), 'source_sha256': sha(__file__), 'torch': torch.__version__,
                         'replicates': REPLICATES, 'radii': RADII, 'horizons': HORIZONS,
                         'rows': samples})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    execute(args.source, args.output)
