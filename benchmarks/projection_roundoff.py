"""Compute an exact conservative roundoff bound for the exported two-layer gates."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from experiments.io import atomic_json, sha


UNIT = Fraction(1, 1 << 24)
HALF_SUBNORMAL = Fraction(1, 1 << 150)


def dot_roundoff(absolute_sum, inputs):
    # Covers any association of the dot product with separate or fused multiply-adds.
    operations = 2 * inputs + 1
    expansion = (1 + UNIT) ** operations
    return (expansion - 1) * absolute_sum + operations * HALF_SUBNORMAL * expansion


def gate_roundoff(weights):
    first = [[abs(Fraction(w)) for w in row] for row in weights['0.weight']]
    first_caps = [abs(Fraction(bias)) + sum(row) for row, bias in zip(first, weights['0.bias'], strict=True)]
    hidden_errors = [dot_roundoff(cap, len(row)) for cap, row in zip(first_caps, first, strict=True)]
    last = [[abs(Fraction(w)) for w in row] for row in weights['2.weight']]
    total_errors = []
    for row, bias in zip(last, weights['2.bias'], strict=True):
        retained = sum(w * e for w, e in zip(row, hidden_errors, strict=True))
        last_cap = abs(Fraction(bias)) + sum(w * (b + e) for w, b, e in zip(row, first_caps, hidden_errors, strict=True))
        if last_cap >= 2**100 or max(first_caps) >= 2**100:
            raise ValueError('Roundoff proof assumes no floating-point overflow')
        total_errors.append(retained + dot_roundoff(last_cap, len(row)))
    return max(total_errors)


def execute(source, output):
    results = []
    for run in json.loads(source.read_bytes())['runs']:
        for name, gate in run['certificate'].items():
            eta = gate_roundoff(gate['weights'])
            radius = 1 - Fraction(gate['max_error_exact']) - eta
            if radius <= 0:
                raise ValueError('Saved gate has no IEEE-754 binary32 sign certificate')
            results.append({'seed': run['seed'], 'gate': name, 'roundoff_max': float(eta),
                            'roundoff_max_exact': str(eta), 'residual_margin': float(radius),
                            'residual_margin_exact': str(radius)})
    atomic_json(output, {'input_sha256': sha(source), 'source_sha256': sha(__file__),
                         'scope': 'binary32 round to nearest, separated mul/add or FMA, gradual underflow, exact signed-bit inputs',
                         'gates': results})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    execute(args.source, args.output)
