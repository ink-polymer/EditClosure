"""Test one-read snapshot bindings beyond the address-matching reduction."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix, csr_matrix

from experiments.io import atomic_json, sha
from .edit_closure_dmr_policy import closed_decode


SEED = 730705
CASES = 256
DRAWS = 500_000
COST_REPEATS = 7
VALUES = 3
PAID = 0
VERSIONS = ('no_overwrite', 'same_value_overwrite', 'different_value_overwrite')
GROUPS = tuple(product(VERSIONS, ('can_share', 'distinct_endpoints')))
CHANNELS = {'truthful': 0., 'iid25': .25}
METHODS = ('closed', 'address_matching', 'matching_value_repair')
METRICS = ('five_slot_exact', 'copy_source_type', 'copy_exact_address', 'infeasible')
FAMILY = 1044 + len(GROUPS)*len(CHANNELS)*(len(METHODS)-1)*len(METRICS)


def make_worlds(rng, version, relation):
    overwritten = version != 'no_overwrite'
    kinds = np.array((0, 1, 2, 0) if overwritten else (0, 1, 2))
    addresses = len(kinds)
    residents = (3 if overwritten else 0, 1, 2)
    groups = (-1, -1, -1, 0, 0) if relation == 'distinct_endpoints' else (-1,)*5

    # Physical addresses 0,1,2 are written first. The optional overwrite of
    # venue zero creates address 3. COPY then chooses from the entire prior log.
    literals = np.array(list(product(range(VALUES), repeat=addresses)))
    if overwritten:
        same = literals[:, 0] == literals[:, 3]
        literals = literals[same == (version == 'same_value_overwrite')]
    pairs = np.array([(a, b) for a, b in product(range(addresses), repeat=2)
                      if relation == 'can_share' or a != b])
    values = np.repeat(literals, len(pairs), axis=0)
    endpoints = np.tile(pairs, (len(literals), 1))
    plan = np.column_stack((np.broadcast_to(residents, (len(values), 3)), endpoints))
    state = np.take_along_axis(values, plan, axis=1)

    # Public evidence is row-specific. True physical values remain common to
    # copies of an address. There is no gold-trained or holdout-tuned model.
    lexical = rng.dirichlet(np.full(VALUES, 1.6), size=addresses)
    prefer_address = rng.dirichlet(np.full(addresses, 1.5), size=2)
    evidence = rng.uniform(.05, 1., size=(5, addresses, VALUES))
    weight = lexical[np.arange(addresses), values].prod(axis=1)
    weight *= prefer_address[np.arange(2), endpoints].prod(axis=1)
    weight *= evidence[np.arange(5), plan, state].prod(axis=1)
    return kinds, plan, state, values[:, PAID], weight/weight.sum(), groups


def candidate_scores(plan, state, weight, addresses):
    histogram = np.zeros((5, addresses, VALUES))
    for i in range(len(histogram)):
        np.add.at(histogram[i], (plan[:, i], state[:, i]), weight)
    return histogram


def relaxed_matching(scores, groups):
    peak = scores.max(axis=2)
    modes = scores.argmax(axis=2)
    addresses = peak.argmax(axis=1)
    members = defaultdict(list)
    for i, g in enumerate(groups):
        if g >= 0:
            members[g].append(i)
    for indices in members.values():
        with np.errstate(divide='ignore'):
            _, addresses[indices] = linear_sum_assignment(np.log(peak[indices]), maximize=True)
    return tuple((int(a), int(modes[i, a])) for i, a in enumerate(addresses))


def repair_values(scores, plan):
    members = defaultdict(list)
    for i, (a, _) in enumerate(plan):
        members[a].append(i)
    with np.errstate(divide='ignore'):
        summed = {a: np.log(scores[indices, a]).sum(axis=0) for a, indices in members.items()}
    if any(not np.isfinite(choices).any() for choices in summed.values()):
        raise ValueError('No shared value is possible for an assigned address')
    return tuple((a, int(summed[a].argmax())) for a, _ in plan)


def assignments_valid(plan, groups):
    values, seen = {}, set()
    for (a, v), group in zip(plan, groups, strict=True):
        if (a in values and values[a] != v) or (group >= 0 and (group, a) in seen):
            return False
        values[a] = v
        seen.add((group, a))
    return True


def objective(scores, plan):
    return float(sum(np.log(scores[i, a, v]) for i, (a, v) in enumerate(plan)))


def exact_address_enumeration(scores, groups):
    choices = [np.flatnonzero(available.any(axis=1)) for available in scores > 0.]
    best = -np.inf
    for addresses in product(*choices):
        pairs = [(g, a) for g, a in zip(groups, addresses, strict=True) if g >= 0]
        if len(set(pairs)) != len(pairs):
            continue
        with np.errstate(divide='ignore'):
            score = sum(np.log(scores[[i for i, src in enumerate(addresses) if src == a], a]).sum(axis=0).max()
                        for a in set(addresses))
        best = max(best, score)
    return best


def outcome(kinds, true_plan, state, weights, plan, groups):
    a, v = map(np.array, zip(*plan, strict=True))
    return np.array([weights @ (state == v).all(axis=1),
                     weights @ (kinds[true_plan[:, 3:]] == kinds[a[3:]]).mean(axis=1),
                     weights @ (true_plan[:, 3:] == a[3:]).mean(axis=1),
                     weights.sum()*(not assignments_valid(plan, groups))])


def evaluate(worlds, noise):
    kinds, plan, state, paid, prior, groups = worlds
    points = np.zeros((len(METHODS), len(METRICS)))
    checks = Counter()
    for response in range(VALUES):
        weights = prior*((1.-noise)*(paid == response) + noise/VALUES)
        mass = weights.sum()
        scores = candidate_scores(plan, state, weights/mass, len(kinds))
        closed = closed_decode(scores, groups)
        relaxed = relaxed_matching(scores, groups)
        fixed = repair_values(scores, relaxed)
        expected = exact_address_enumeration(scores, groups)
        observed = objective(scores, closed)
        if not np.isclose(observed, expected, atol=1e-11, rtol=0.) or not assignments_valid(closed, groups):
            raise ValueError('Closed search failed the independent optimum check')
        if objective(scores, relaxed) < observed-1e-11 or objective(scores, fixed) > observed+1e-11:
            raise ValueError('Relaxed or repaired scores violate the objective bounds')
        compatible = all(len(set(modes[active])) <= 1 for active, modes in
                         zip((scores.max(axis=2) > 0.).T, scores.argmax(axis=2).T, strict=True))
        if compatible and (not assignments_valid(relaxed, groups)
                           or abs(objective(scores, relaxed)-observed) > 1e-11):
            raise ValueError('The factorized equal-mode control did not reduce to matching')
        checks['branches'] += 1
        checks['all_address_modes_compatible'] += compatible
        checks['relaxed_infeasible'] += not assignments_valid(relaxed, groups)
        checks['repaired_strictly_suboptimal'] += observed-objective(scores, fixed) > 1e-11
        checks['alias_score_discrepancy_sum'] += mass*max(0., observed-objective(scores, fixed))
        for i, pick in enumerate((closed, relaxed, fixed)):
            points[i] += outcome(kinds, plan, state, weights, pick, groups)
    return points, checks


def paired(points, seed):
    delta = 100*(points[:, :, :1] - points[:, :, 1:])
    flat = delta.reshape(len(points), -1)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(DRAWS//2000):
        n = len(flat)
        idx = rng.integers(n, size=2000*n)
        design = csr_matrix((np.ones(len(idx)), idx, np.arange(0, (2000+1)*n, n)), shape=(2000, n))
        samples.append((design @ flat)/n)
    ci = np.quantile(np.concatenate(samples), (.025/FAMILY, 1.-.025/FAMILY), axis=0).T
    ci = np.column_stack((flat.mean(axis=0), ci)).reshape(*delta.shape[1:], 3)
    ci[np.abs(ci) < 1e-10] = 0.
    return {c: {m: dict(zip(METRICS, ci[i, j].tolist(), strict=True)) for j, m in enumerate(METHODS[1:])}
            for i, c in enumerate(CHANNELS)}


def generic_exact(scores, groups):
    # One x variable per legal row/address/value, one z for each address/value.
    n, a, v = scores.shape
    choices = list(zip(*np.nonzero(scores), strict=True))
    n_x = len(choices)
    objective_coeff = np.r_[-np.log([scores[i, j, k] for i, j, k in choices]), np.zeros(a*v)]
    group_keys = list(dict.fromkeys((groups[i], j) for i, j, k in choices if groups[i] >= 0))
    group_rows = {key: n+a+index for index, key in enumerate(group_keys)}
    link_start = n+a+len(group_rows)
    rows, cols, coefficients = [], [], []

    def add(row, col, weight=1.):
        rows.append(row)
        cols.append(col)
        coefficients.append(weight)

    for x, (i, j, k) in enumerate(choices):
        add(i, x)
        if groups[i] >= 0:
            add(group_rows[groups[i], j], x)
        add(link_start+x, x)
        add(link_start+x, n_x+j*v+k, -1.)
    for j in range(a):
        for k in range(v):
            add(n+j, n_x+j*v+k)
    size = link_start+n_x
    matrix = coo_matrix((coefficients, (rows, cols)), shape=(size, n_x+a*v)).tocsc()
    lower = np.r_[np.ones(n), np.full(size-n, -np.inf)]
    upper = np.r_[np.ones(link_start), np.zeros(n_x)]
    result = milp(objective_coeff, integrality=np.ones(n_x+a*v), bounds=Bounds(0., 1.),
                  constraints=LinearConstraint(matrix, lower, upper), options={'mip_rel_gap': 0.})
    if not result.success:
        raise ValueError('The generic exact optimizer did not certify an optimum')
    selected = [choices[i] for i in np.flatnonzero(result.x[:n_x] > .5)]
    if [i for i, _, _ in selected] != list(range(n)):
        raise ValueError('The exact optimizer result did not assign every slot')
    return tuple((int(a), int(v)) for _, a, v in selected)


def execution_cost(rng):
    results = []
    for endpoints in (2, 4, 6, 8):
        samples = defaultdict(list)
        checks, equal_plans = 0, 0
        solvers = {'closed': closed_decode, 'generic_milp': generic_exact}
        for rep in range(COST_REPEATS):
            n = endpoints+3
            scores = rng.uniform(.05, 1., size=(n, 5, VALUES))
            for i, a in enumerate((3, 1, 2)):
                scores[i, np.arange(5) != a] = 0.
            groups = (-1, -1, -1, *(i//2 for i in range(endpoints)))
            plans = {}
            for name in (solvers if rep % 2 == 0 else reversed(solvers)):
                start = perf_counter()
                plans[name] = solvers[name](scores, groups)
                samples[name].append(1000*(perf_counter()-start))
            plan, exact = (plans[name] for name in solvers)
            if not assignments_valid(exact, groups) or not np.isclose(objective(scores, plan), objective(scores, exact),
                                                                      atol=1e-10, rtol=0.):
                raise ValueError('Equal-objective cost comparison failed')
            checks += 1
            equal_plans += plan == exact
        results.append({'endpoint_rows': endpoints, 'addresses': 5, 'matched_objectives': checks,
                        'matched_complete_plans': equal_plans,
                        'timing_ms': dict(samples), 'median_ms': {k: median(v) for k, v in samples.items()}})
    return results


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/'lock.json'
    atomic_json(manifest, {'stage': 'synthetic_version_conflicts', 'implementation': sha(__file__),
                           'closed_decoder': sha(Path(__file__).with_name('edit_closure_dmr_policy.py')),
                           'seed': SEED, 'cases_per_group': CASES, 'bootstrap_draws': DRAWS,
                           'groups': GROUPS, 'channels': CHANNELS, 'methods': METHODS, 'family': FAMILY,
                           'read_budget': 1, 'paid_physical_address': PAID, 'noise_on_one_address': True}, replace=False)
    rng = np.random.default_rng(SEED)
    rows, summaries = {}, {}
    for i, (version, relation) in enumerate(GROUPS):
        group = f'{version}/{relation}'
        checks = {channel: Counter() for channel in CHANNELS}
        subjects = []
        for _ in range(CASES):
            worlds = make_worlds(rng, version, relation)
            responses = []
            for channel, noise in CHANNELS.items():
                points, audit = evaluate(worlds, noise)
                responses.append(points)
                checks[channel].update(audit)
            subjects.append(responses)
        matrix = np.asarray(subjects)
        rows[group] = matrix.tolist()
        points = 100*matrix.mean(axis=0)
        summaries[group] = {
            'case_count': len(matrix), 'audit': checks,
            'scores_pct': {c: {m: dict(zip(METRICS, points[j, k].tolist(), strict=True)) for k, m in enumerate(METHODS)}
                           for j, c in enumerate(CHANNELS)},
            'closed_minus_control_pp': paired(matrix, SEED+1+i)}
        print(f'Checked {group} on {CASES} paired programs', flush=True)
    raw = output/'paired-programs.json'
    atomic_json(raw, {'lock': sha(manifest), 'channel_order': list(CHANNELS), 'method_order': METHODS,
                      'metric_order': METRICS, 'matrix': rows}, replace=False)
    atomic_json(output/'scores.json', {'lock': sha(manifest), 'outputs': sha(raw), 'groups': summaries,
                                       'matcher_exact_cost': execution_cost(rng)}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args().output)
