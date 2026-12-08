"""Measure sparse overwrite-channel valuation against dense Bayes evaluation."""

from argparse import ArgumentParser
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np

from experiments.io import atomic_json, sha
from theory_editclosure.noisy_value import upper_envelope


REPEATS = 9
DIMENSIONS = (64, 256, 1024, 4096)
DEGREES = (1, 4, 16)
SEED = 72511


def instance(d, degree, rng):
    keep = .65
    normalize = lambda p: p/p.sum()
    prior = normalize(rng.lognormal(size=d))
    writes = (1.-keep)*normalize(rng.lognormal(size=d))
    background = normalize(rng.lognormal(size=d))
    mixture = rng.uniform(.05, .85, size=d)
    source = np.repeat(np.arange(d), degree)
    observed = ((3*np.arange(d)[:, None] + np.arange(degree)[None, :]) % d).ravel()
    residual = rng.random((d, degree))
    residual *= ((1.-mixture)/residual.sum(axis=1))[:, None]
    order = np.argsort(observed, kind='stable')
    return prior, keep, writes, background, mixture, source[order], observed[order], residual.ravel()[order]


def common_mass(prior, background, mixture, source, observed, residual):
    correction = prior[source]*residual
    masses = background*np.dot(prior, mixture)+np.bincount(observed, correction, len(background))
    return masses, correction


def sparse(prior, keep, writes, background, mixture, source, observed, residual):
    masses, correction = common_mass(prior, background, mixture, source, observed, residual)
    slopes = keep*prior*mixture
    lines, cuts = upper_envelope(slopes, writes)
    envelope = np.asarray(lines)[np.searchsorted(cuts, background/masses, side='right')]
    best = masses*envelope[:, 1]+envelope[:, 0]*background
    repaired = writes[source]*masses[observed]+slopes[source]*background[observed]+keep*correction
    np.maximum.at(best, observed, repaired)
    return float(best.sum())


def dense_rows(prior, keep, writes, background, mixture, source, observed, residual):
    masses, correction = common_mass(prior, background, mixture, source, observed, residual)
    slopes = keep*prior*mixture
    accuracy = 0.
    for start in range(0, len(background), 128):
        stop = min(start+128, len(background))
        lo, hi = np.searchsorted(observed, [start, stop])
        rows = np.outer(masses[start:stop], writes)+np.outer(background[start:stop], slopes)
        np.add.at(rows, (observed[lo:hi]-start, source[lo:hi]), keep*correction[lo:hi])
        accuracy += rows.max(axis=1).sum()
    return float(accuracy)


def bench():
    rng = np.random.default_rng(SEED)
    rows = []
    for d in DIMENSIONS:
        for degree in DEGREES:
            args = instance(d, degree, rng)
            accuracy = [f(*args) for f in (sparse, dense_rows)]
            if not np.isclose(*accuracy, atol=1e-13, rtol=1e-13):
                raise ValueError('The fast algorithm changed the Bayes value')
            elapsed = {f.__name__: [] for f in (sparse, dense_rows)}
            for i in range(REPEATS):
                for f in ((sparse, dense_rows) if i % 2 == 0 else (dense_rows, sparse)):
                    start = perf_counter()
                    f(*args)
                    elapsed[f.__name__].append(1000*(perf_counter()-start))
            peaks = {}
            for f in (sparse, dense_rows):
                tracemalloc.start()
                try:
                    f(*args)
                    peaks[f.__name__] = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
            rows.append({'alphabet': d, 'residual_entries_per_input': degree, 'scores': accuracy,
                         'timing_ms': elapsed, 'median_ms': {k: median(v) for k, v in elapsed.items()},
                         'allocated_peak_bytes': peaks})
    return {'seed': SEED, 'repeats': REPEATS, 'platform': platform.platform(), 'float': 'binary64',
            'dense_batch_rows': 128, 'implementation': sha(__file__), 'rows': rows}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    atomic_json(args.output, bench(), replace=False)
