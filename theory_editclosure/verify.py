"""Finite, exact-rational checks of the proof statements and counterexamples."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import random

from noisy_value import replacement_value, sparse_background_value, zero_value_noise


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def simplex(size, denominator):
    for counts in product(range(denominator+1), repeat=size-1):
        remaining = denominator-sum(counts)
        if remaining >= 0:
            yield tuple(F(x, denominator) for x in (*counts, remaining))


def replacement(background, noise):
    return tuple(tuple((1-noise)*(x == y)+noise*q for y, q in enumerate(background))
                 for x in range(len(background)))


def reset(keep, writes):
    return tuple(tuple(r+keep*(i == j) for j, r in enumerate(writes)) for i in range(len(writes)))


def oracle(prior, transitions, channel):
    """Enumerate all latent-value, observation, and terminal-state triples."""
    size = len(prior)
    scores = [[F(0) for _ in prior] for _ in channel[0]]
    for x, y, z in product(range(size), range(len(scores)), range(size)):
        scores[y][z] += prior[x]*channel[x][y]*transitions[x][z]
    baseline = max(map(sum, zip(*scores)))
    return baseline, sum(map(max, scores)), scores


def tv(left, right):
    return sum(abs(a-b) for a, b in zip(left, right, strict=True))/2


def audit_replacement():
    counts = Counter()
    for size, denominator in ((2, 3), (3, 2)):
        vectors = tuple(simplex(size, denominator))
        for p, target, q, k in product(vectors, vectors, vectors, (F(0), F(1, 3), F(1, 2), F(1))):
            w = tuple((1-k)*x for x in target)
            matrix = reset(k, w)
            unobserved, perfect, _ = oracle(p, matrix, replacement(q, F(0)))
            threshold = zero_value_noise(p, k, w, q)
            require(0 <= threshold <= 1, 'Noise threshold outside [0,1]')
            levels = sorted({F(0), F(1, 4), F(1, 2), F(3, 4), F(1),
                             threshold, threshold/2, (threshold+1)/2})
            previous = perfect
            for eps in levels:
                m, a, _ = oracle(p, matrix, replacement(q, eps))
                require(replacement_value(p, k, w, q, eps) == (m, a), 'Upper envelope disagrees with enumeration')
                require(m == unobserved and m <= a <= previous, 'Bayes value not monotone')
                require(a-m <= (1-eps)*(perfect-m), 'Replacement-noise linear upper bound fails')
                require((a == m) == (eps >= threshold), 'Critical-noise threshold fails')
                previous = a
                counts['replacement_readouts'] += 1
            counts['critical_thresholds'] += 1
    return counts


def audit_channels(rng):
    counts = Counter()
    for size, outputs in ((2, 3), (3, 2), (4, 4)):
        vectors = tuple(simplex(size, 3))
        channels = tuple(simplex(outputs, 3))
        for _ in range(120):
            p, target = rng.choice(vectors), rng.choice(vectors)
            k = rng.choice((F(0), F(1, 3), F(2, 3), F(1)))
            w = tuple((1-k)*x for x in target)
            q = tuple(rng.choice(channels) for _ in p)
            other = tuple(rng.choice(channels) for _ in p)
            matrix = reset(k, w)
            m, a, _ = oracle(p, matrix, q)
            _, other_accuracy, _ = oracle(p, matrix, other)
            masses = tuple(sum(p[i]*q[i][y] for i in range(size)) for y in range(outputs))
            posterior_shift = sum(
                mass*tv(tuple(p[i]*q[i][y]/mass for i in range(size)), p)
                for y, mass in enumerate(masses) if mass)
            require(0 <= a-m <= k*posterior_shift, 'Persistence-aware gain bound fails')
            weighted_channel_error = sum(pi*tv(row, other_row) for pi, row, other_row in zip(p, q, other, strict=True))
            require(abs(a-other_accuracy) <= min(1, 2*k)*weighted_channel_error, 'Channel-stability bound fails')
            garble = tuple(rng.choice(channels) for _ in range(outputs))
            degraded = tuple(tuple(sum(row[y]*garble[y][z] for y in range(outputs)) for z in range(outputs))
                             for row in q)
            _, worse, _ = oracle(p, matrix, degraded)
            require(worse <= a, 'Garbling improved Bayes accuracy')
            counts['arbitrary_channel_triplets'] += 1
    return counts


def audit_sparse(rng):
    for size, outputs in ((2, 1), (3, 4), (4, 3)):
        vectors = tuple(simplex(size, 3))
        reports = tuple(simplex(outputs, 2))
        for _ in range(120):
            p, target = rng.choice(vectors), rng.choice(vectors)
            q = rng.choice(reports)
            k = rng.choice((F(0), F(1, 3), F(2, 3), F(1)))
            w = tuple((1-k)*x for x in target)
            background = tuple(rng.choice((F(0), F(1, 3), F(2, 3), F(1))) for _ in p)
            corrections = [{y: (1-a)*x for y, x in enumerate(rng.choice(reports)) if x}
                           for a in background]
            channel = tuple(tuple(a*x+row.get(y, 0) for y, x in enumerate(q))
                            for a, row in zip(background, corrections, strict=True))
            baseline, value, _ = oracle(p, reset(k, w), channel)
            require(sparse_background_value(p, k, w, q, background, corrections) == (baseline, value),
                    'Sparse estimator disagrees with the dense oracle')
    return Counter({'sparse_channel_oracles': 360})


def all_subsets(costs, budget):
    for size in range(len(costs)+1):
        for indexes in combinations(range(len(costs)), size):
            if sum(costs[i] for i in indexes) <= budget:
                yield indexes


def fixed_score(worlds, indices):
    groups = defaultdict(Counter)
    for (ys, answer), mass in worlds.items():
        groups[tuple(ys[i] for i in indices)][answer] += mass
    return sum(max(group.values()) for group in groups.values())


def adaptive_score(worlds, remaining, costs, budget):
    best = fixed_score(worlds, ())
    for index in remaining:
        if costs[index] > budget:
            continue
        branches = defaultdict(dict)
        for event, mass in worlds.items():
            branches[event[0][index]][event] = mass
        following = tuple(i for i in remaining if i != index)
        score = sum(adaptive_score(branch, following, costs, budget-costs[index])
                    for branch in branches.values())
        best = max(best, score)
    return best


def audit_budget(rng):
    vectors = tuple(simplex(2, 3))
    for _ in range(96):
        overall = F(1)
        ratios, local = [], []
        fields = rng.choice((2, 3))
        for _ in range(fields):
            p, target = rng.choice(vectors), rng.choice(vectors)
            k = rng.choice((F(0), F(1, 3), F(2, 3), F(1)))
            m, a, rows = oracle(p, reset(k, tuple((1-k)*z for z in target)),
                                tuple(rng.choice(vectors) for _ in p))
            overall *= m
            ratios.append(a/m)
            local.append({(y, z): weight for y, row in enumerate(rows) for z, weight in enumerate(row) if weight})
        worlds = {}
        for outcomes in product(*(d.items() for d in local)):
            observations, labels, mass = [], [], F(1)
            for (y, z), pm in outcomes:
                observations.append(y)
                labels.append(z)
                mass *= pm
            worlds[tuple(observations), tuple(labels)] = mass
        costs = tuple(rng.choice((1, 2)) for _ in local)
        budget = rng.randrange(sum(costs)+1)
        best = [overall]*(budget+1)
        for cost, ratio in zip(costs, ratios, strict=True):
            for index in range(budget, cost-1, -1):
                best[index] = max(best[index], ratio*best[index-cost])
        explicit = max(fixed_score(worlds, s) for s in all_subsets(costs, budget))
        adaptive = adaptive_score(worlds, tuple(range(fields)), costs, budget)
        require(best[-1] == explicit == adaptive, 'Exact budget result disagrees with explicit world DP')
    return Counter({'independent_budget_oracles': 96})


def transform(p, matrix):
    return tuple(sum(pi*row[j] for pi, row in zip(p, matrix, strict=True)) for j in range(len(p)))


def audit_recency_and_error(rng):
    values = tuple(simplex(3, 2))
    counts = Counter()
    for _ in range(150):
        p, q = rng.choice(values), rng.choice(values)
        before, after, true_q, keep = p, q, q, F(1)
        composed_rows = tuple(tuple(F(i == j) for j in range(len(p))) for i in range(len(p)))
        writes = (F(0),)*len(p)
        bound = tv(p, q)
        for _ in range(5):
            k = rng.choice((F(0), F(1, 3), F(2, 3), F(1)))
            w = tuple((1-k)*x for x in rng.choice(values))
            t = reset(k, w)
            t_alt = tuple(rng.choice(values) for _ in before)
            delta = max(tv(a, b) for a, b in zip(t, t_alt, strict=True))
            before = transform(before, t)
            after = transform(after, t_alt)
            true_q = transform(true_q, t)
            bound = k*bound+delta
            composed_rows = tuple(transform(row, t) for row in composed_rows)
            writes = tuple(k*previous+new for previous, new in zip(writes, w, strict=True))
            keep *= k
            require(tv(before, after) <= bound, 'Accumulated transition error exceeds bound')
            require(tv(before, true_q) == keep*tv(p, q), 'Contraction is not exactly the product')
            counts['discounted_error_steps'] += 1
        old = reset(keep, writes)
        require(old == composed_rows, 'Overwrite closure fails on the composed kernel')
        k = rng.choice((F(0), F(1, 3), F(2, 3), F(1)))
        end = reset(k, tuple((1-k)*x for x in rng.choice(values)))
        composed = tuple(transform(row, end) for row in old)
        identity = replacement((F(1, 3),)*3, F(0))
        _, earlier_read, _ = oracle(p, composed, identity)
        _, later_read, _ = oracle(before, end, identity)
        require(later_read >= earlier_read, 'Later truthful read loses value')
        counts['overwrite_closure_and_recency'] += 1
    return counts


def counterexamples():
    states = ((0, 0, 0), (0, 1, 0), (1, 0, 0), (1, 0, 1))
    worlds = {(s, s): F(1, 4) for s in states}
    costs = (1, 1, 1)
    best = max(fixed_score(worlds, ss) for ss in all_subsets(costs, 2))
    adaptive = adaptive_score(worlds, (0, 1, 2), costs, 2)
    require((best, adaptive) == (F(3, 4), F(1)), 'Correlated adaptivity counterexample fails')
    p, k, w = (F(1, 2),)*2, F(1), (F(0),)*2
    old = replacement_value(p, k, w, p, F(0))[1]
    recent = replacement_value(p, k, w, p, F(1))[1]
    require((old, recent) == (F(1), F(1, 2)), 'Noisy recency counterexample fails')
    p = (F(3, 4), F(1, 4))
    require(zero_value_noise(p, k, w, (F(1, 2),)*2) == F(1, 2), 'Noise plateau example fails')
    return {'correlated_slots': {'fixed': str(best), 'adaptive': str(adaptive)},
            'noisy_recency': {'older_truthful': str(old), 'newer_noise_only': str(recent)},
            'noise_plateau_threshold': '1/2'}

def audit_calibrator(rng):
    """In arbitrary finite environments, compare true conditional utility with certificate variables."""
    counts = Counter()
    for _ in range(256):
        probabilities = rng.choice(tuple(simplex(3, 4)))
        scores = tuple(F(rng.randrange(-4, 5), 4) for _ in range(3))
        best = max(range(3), key=scores.__getitem__)
        baseline = tuple(rng.randrange(2) for _ in probabilities)
        posterior_success = tuple(tuple(F(rng.randrange(5), 4) for _ in range(3)) for _ in probabilities)
        conditional = tuple(sum(p*(row[i]-base) for p, row, base in
                                zip(probabilities, posterior_success, baseline, strict=True))
                            for i in range(3))
        bound_selected = sum(p*abs(scores[best] - (r[best]-b)) for p, r, b in
                             zip(probabilities, posterior_success, baseline, strict=True))
        bound_max = sum(p*max(abs(s-(a-b)) for s, a in zip(scores, r, strict=True)) for p, r, b in
                        zip(probabilities, posterior_success, baseline, strict=True))
        bound_oracle = sum(p*(max(b, *r)-r[best]) for p, r, b in
                           zip(probabilities, posterior_success, baseline, strict=True))
        require(abs(scores[best]-conditional[best]) <= bound_selected, 'Selected-field calibration bound failed')
        require(max(abs(a-b) for a, b in zip(scores, conditional, strict=True)) <= bound_max,
                'Max-candidate calibration bound failed')
        require(max(conditional)-conditional[best] <= 2*bound_max, 'One-read policy regret bound failed')
        require(max(0,*conditional)-conditional[best] <= bound_oracle, 'Optional-read policy regret bound failed')
        counts['calibration_and_regret_oracles'] += 1
    return counts


def main(output):
    rng = random.Random(20261124)
    counts = (audit_replacement()+audit_channels(rng)+audit_sparse(rng)+audit_budget(rng)
              +audit_recency_and_error(rng)+audit_calibrator(rng))
    result = {'arithmetic': 'Python fractions, exact', 'seed': 20261124, 'checks': dict(counts),
              'counterexamples': counterexamples(),
              'sha256': {p.name: sha256(p.read_bytes()).hexdigest()
                         for p in (Path(__file__), Path(__file__).with_name('noisy_value.py'))}}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
