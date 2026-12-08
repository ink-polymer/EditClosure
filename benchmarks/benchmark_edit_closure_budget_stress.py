"""Evaluate budgeted acquisition by exhaustive integration in a five-field model."""

from functools import lru_cache
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from experiments.io import atomic_json, sha


ROOT = Path(__file__).parent / 'results' / 'edit_closure_budget_stress_20261207'
SEED = 7122026
INSTANCES = 256
DRAWS = 30000
BUDGETS = (1, 2, 3)
FAMILIES = ('independent', 'branch_correlated')
COSTS = {'unit': (1, 1, 1, 1, 1), 'mixed': (1, 2, 1, 2, 1)}
CONTROLS = ('factorized', 'historical_mi', 'terminal_mi', 'ec2', 'adaptive_greedy', 'adaptive_exact')
ADJUSTMENT = len(FAMILIES) * len(COSTS) * len(BUDGETS) * len(CONTROLS)
BITS = np.asarray(list(product((0, 1), repeat=5)))


def entropy(mass):
    positive = np.asarray(mass)[np.asarray(mass) > 0]
    return float(-positive @ np.log2(positive))


def product_prior(probabilities):
    return np.where(BITS, probabilities, 1. - np.asarray(probabilities)).prod(axis=1)


def instance(rng, family):
    p = rng.uniform(.10, .90, size=5)
    retention = rng.uniform(.75, .98, size=5)
    order = rng.permutation(5)
    retention[order[3:]] = rng.uniform(.03, .35, size=2)
    overwrite = rng.uniform(.08, .92, size=5)
    flip = rng.uniform(.08, .35, size=5) / 2
    if family == 'independent':
        prior = product_prior(p)
    else:
        root, left, right = order[:3]
        branch_a, branch_b = p.copy(), p.copy()
        branch_a[root], branch_b[root] = 0., 1.
        branch_a[left], branch_a[right] = rng.uniform(.4, .6), rng.uniform(.01, .08)
        branch_b[left], branch_b[right] = rng.uniform(.92, .99), rng.uniform(.4, .6)
        prior = (1. - p[root]) * product_prior(branch_a) + p[root] * product_prior(branch_b)
    keeps = BITS[:, None, :] == BITS[None, :, :]
    writes = np.where(BITS, overwrite, 1. - overwrite)
    joint = prior[:, None] * (retention * keeps + (1. - retention) * writes).prod(axis=2)
    np.testing.assert_allclose(joint.sum(), 1., rtol=0., atol=1e-14)
    return joint, flip


class Model:
    def __init__(self, joint, flip):
        self.joint = joint
        self.flip = flip
        self.z_prior = joint.sum(axis=0)
        self.cond_entropy = tuple(entropy([x, 1. - x]) for x in flip)
        self.zero = float(self.z_prior.max())

    @lru_cache(maxsize=None)
    def joint_observation(self, history):
        likelihood = np.ones(len(BITS))
        for i, response in history:
            likelihood *= np.where(BITS[:, i] == response, 1. - self.flip[i], self.flip[i])
        return likelihood @ self.joint

    def terminal_utility(self, history):
        return float(self.joint_observation(history).max())

    def edge_measure(self, history):
        joint = self.joint_observation(history)
        mass = float(joint.sum())
        return mass, (mass**2 - float(joint @ joint)) / 2

    @lru_cache(maxsize=None)
    def set_metrics(self, selected):
        joint = np.stack([self.joint_observation(tuple(zip(selected, response, strict=True)))
                          for response in product((0, 1), repeat=len(selected))])
        masses = joint.sum(axis=1)
        terminal_score = float(joint.max(axis=1).sum())
        historic_information = entropy(masses) - sum(self.cond_entropy[i] for i in selected)
        terminal_information = entropy(masses) + entropy(self.z_prior) - entropy(joint.ravel())
        return terminal_score, historic_information, terminal_information

    def factorized_ratios(self):
        result = []
        for i in range(BITS.shape[1]):
            marginal = np.asarray([self.z_prior[BITS[:, i] == z].sum() for z in (0, 1)])
            read = 0.
            for response in (0, 1):
                conditional = self.joint_observation(((i, response),))
                read += max(conditional[BITS[:, i] == z].sum() for z in (0, 1))
            result.append(read / marginal.max())
        return np.asarray(result)

    def compare(self, costs, budget):
        fields = range(len(costs))
        subsets = [s for k in range(len(costs) + 1) for s in combinations(fields, k)
                   if sum(costs[i] for i in s) <= budget]
        ratios = self.factorized_ratios()
        plans = [max(subsets, key=lambda s: np.prod(ratios[list(s)])),
                 *(max(subsets, key=lambda s: self.set_metrics(s)[k]) for k in (1, 2, 0))]

        def add(history, field, value):
            return tuple(sorted((*history, (field, value))))

        @lru_cache(maxsize=None)
        def adaptive(history, remaining, rule):
            here = self.terminal_utility(history)
            unseen = set(fields) - {i for i, _ in history}
            actions = [(i, tuple(add(history, i, z) for z in (0, 1)))
                       for i in sorted(unseen) if costs[i] <= remaining]
            if not actions:
                return here
            if rule == 'ec2':
                mass, edges = self.edge_measure(history)

                def ec2_gain(action):
                    field, branches = action
                    residual = sum(m * e for m, e in map(self.edge_measure, branches))
                    return (mass * edges - residual) / costs[field]

                field, branches = max(actions, key=ec2_gain)
                return sum(adaptive(x, remaining - costs[field], rule) for x in branches)
            if rule == 'value':
                field, branches = max(actions, key=lambda a: (sum(map(self.terminal_utility, a[1])) - here)/costs[a[0]])
                return sum(adaptive(x, remaining - costs[field], rule) for x in branches)
            return max(here, max(sum(adaptive(x, remaining - costs[i], rule) for x in branches)
                                 for i, branches in actions))

        factor, historical, terminal, fixed = (self.set_metrics(s)[0] for s in plans)
        ec2, greedy, optimal = (adaptive((), budget, rule) for rule in ('ec2', 'value', 'optimal'))
        assert fixed >= max(factor, historical, terminal) - 1e-13
        assert optimal >= max(fixed, ec2, greedy) - 1e-13
        return dict(no_read=self.zero, fixed_exact=fixed, factorized=factor, historical_mi=historical,
                    terminal_mi=terminal, ec2=ec2, adaptive_greedy=greedy, adaptive_exact=optimal,
                    historical_disagrees=plans[1] != plans[3])


def summarise(rows, indices):
    keys = ['no_read','fixed_exact',*CONTROLS]
    data = 100*np.asarray([[r[k] for k in keys] for r in rows])
    paired = data[:, 1, None] - data[:, 2:]
    paired[np.abs(paired) < 1e-10] = 0.  # Ignore double-precision summation differences.
    bounds = [.025/ADJUSTMENT, 1-.025/ADJUSTMENT]
    intervals = [np.quantile(paired[:, i][indices].mean(axis=1), bounds).tolist() for i in range(len(CONTROLS))]
    return dict(means=dict(zip(keys, data.mean(axis=0), strict=True)),
                deltas={control: dict(delta_pp=float(paired[:, i].mean()), ci_pp=intervals[i],
                                      nonzero_instances=int((np.abs(paired[:, i]) > 1e-9).sum()))
                        for i, control in enumerate(CONTROLS)},
                historical_disagrees=sum(r['historical_disagrees'] for r in rows))


def main():
    def store(name, value):
        target = ROOT / name
        if target.exists():
            assert json.loads(target.read_text()) == json.loads(json.dumps(value))
        else:
            atomic_json(target, value, replace=False)

    store('protocol.json', dict(code=sha(__file__), seed=SEED, instances=INSTANCES, bootstrap=DRAWS,
          families=FAMILIES, costs=COSTS, budgets=BUDGETS, controls=CONTROLS, adjustment=ADJUSTMENT,
          primary='Expected joint terminal exact match, numerically integrated over all possible '
          'states and responses. All selectors share posterior-MAP output, true channel and pathwise '
          'cost. The factorized policy uses marginal accuracy ratios, historical and terminal MI '
          'each optimize over all feasible fixed sets, EC2 greedily cuts edges between terminal '
          'states per unit cost, and adaptive policies buy each address at most '
          'once. Bootstrap paired model draws. Synthetic controlled stress only.'))
    rng = np.random.default_rng(SEED)
    bootstrap = np.random.default_rng(SEED+1).integers(INSTANCES, size=(DRAWS, INSTANCES), dtype=np.int16)
    records = {}
    tables = {}
    for family in FAMILIES:
        inputs = [instance(rng, family) for _ in range(INSTANCES)]
        for name, costs in COSTS.items():
            for budget in BUDGETS:
                key = f'{family}-{name}-{budget}'
                values = []
                for joint, flip in inputs:
                    model = Model(joint, flip)
                    values.append(model.compare(costs, budget))
                    model.joint_observation.cache_clear()
                    model.set_metrics.cache_clear()
                if family == 'independent':
                    for v in values:
                        np.testing.assert_allclose([v['factorized'], v['adaptive_exact']], v['fixed_exact'], atol=2e-13, rtol=0.)
                records[key] = values
                tables[key] = summarise(values, bootstrap)
    store('rows.json', records)
    store('scores.json', dict(protocol=sha(ROOT/'protocol.json'), rows=sha(ROOT/'rows.json'), tables=tables))


if __name__ == '__main__':
    main()
