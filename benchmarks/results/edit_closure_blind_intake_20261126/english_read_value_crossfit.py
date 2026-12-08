"""Cross-fit a conservative switch on public, per-address decoder value."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from benchmarks.edit_closure_holdout_intake import read
from benchmarks.results.edit_closure_directed_endpoints_20261124.verify import intervals
from experiments.io import atomic_json, sha


POLICIES = ('calibrated_gain', 'guarded_gain')
CONTROLS = ('frozen', 'ec2', 'mi', 'analytic')


def original_dialogue(row):
    return row['key'][0].split(':', 1)[1]


def design(row):
    choices = row['selected']
    paid = choices['frozen']
    state = np.asarray(row['public_value'])
    fields = np.asarray(row['fields'])
    n = len(fields)
    age = 1. / (1. + row['key'][1]-fields[:, 1])
    types = fields[:, 0, None] == np.arange(3)
    votes = np.arange(n)[:, None] == [choices[c] for c in CONTROLS[1:]]
    matrix = np.column_stack((state, state-state[paid], types, age, age-age[paid], votes, np.full(n, n)))
    actual = np.asarray(row['expected'])
    gain = actual-actual[paid]
    targets = np.column_stack((np.maximum(gain[:, 0], 0.), np.maximum(-gain[:, 0], 0.), gain[:, 1]))
    return matrix, targets


def choose(forecast, paid, kind):
    positive, negative, source = np.asarray(forecast).T
    gain = np.clip(positive, 0., 1.)-np.clip(negative, 0., 1.)*(2. if kind == 'guarded_gain' else 1.)
    if kind == 'guarded_gain':
        gain[source < -1e-12] = -np.inf
    gain[paid] = 0.
    q = int(gain.argmax())
    return q if gain[q] > 1e-12 else paid


def predict(rows):
    labels = [original_dialogue(r) for r in rows]
    parts = [design(r) for r in rows]
    receipts, folds = {}, []
    for train, held in GroupKFold(n_splits=5).split(rows, groups=labels):
        fit, evaluation = {labels[i] for i in train}, {labels[i] for i in held}
        if fit & evaluation:
            raise ValueError('A source dialogue straddles the fit and held-out fold')
        count = Counter(labels[i] for i in train)
        xs, targets, weights = [], [], []
        for i in train:
            x, y = parts[i]
            eligible = np.arange(len(x)) != rows[i]['selected']['frozen']
            xs.append(x[eligible])
            targets.append(y[eligible])
            weights.extend([1./(count[labels[i]] * eligible.sum())]*eligible.sum())
        matrix, targets = np.concatenate(xs), np.concatenate(targets)
        scaler = StandardScaler().fit(matrix, sample_weight=weights)
        model = Ridge(alpha=20.).fit(scaler.transform(matrix), targets, sample_weight=weights)
        folds.append({'fit_dialogues': len(fit), 'held_dialogues': sorted(evaluation), 'fit_address_rows': len(matrix)})
        for i in held:
            row = rows[i]
            estimated = model.predict(scaler.transform(parts[i][0]))
            choices = {p: choose(estimated, row['selected']['frozen'], p) for p in POLICIES}
            receipts[tuple(row['key'])] = {'choices': choices, 'forecast': estimated.tolist()}
    if len(receipts) != len(rows):
        raise ValueError('The cross-fit replay omitted a development frame')
    return receipts, folds


def evaluate(rows, predictions, family):
    columns = [(p, c) for p in POLICIES for c in CONTROLS]
    decisions = [{**row['selected'], **predictions[tuple(row['key'])]['choices']} for row in rows]
    scores = np.asarray([[row['expected'][decisions[i][m]] for m in (*POLICIES, *CONTROLS)]
                         for i, row in enumerate(rows)])
    delta = np.asarray([scores[:, POLICIES.index(p)]-scores[:, len(POLICIES)+CONTROLS.index(c)] for p, c in columns]).transpose(1, 0, 2)
    delta[np.abs(delta) < 1e-12] = 0.
    bands = intervals(rows, delta, family).transpose(1, 2, 0)
    counts = [len(rows), sum(r['endpoints'] for r in rows)]
    by_method = {}
    for i, (p, c) in enumerate(columns):
        by_method[f'{p}/{c}'] = {'paired_pp': bands[i].tolist(), 'repairs': (delta[:, i] > 0.).sum(axis=0).tolist(),
                                 'regressions': (delta[:, i] < 0.).sum(axis=0).tolist()}
    return {'percent': dict(zip((*POLICIES, *CONTROLS), (100.*scores.sum(axis=0)/counts).tolist(), strict=True)),
            'contrasts': by_method,
            'changes_vs_frozen': {p: sum(d[p] != d['frozen'] for d in decisions) for p in POLICIES},
            'records': [{'key': row['key'], **predictions[tuple(row['key'])]} for row in rows]}


def frontier(rows):
    """Use labels only here to find the exact feasible one-address envelope."""
    gates = ('unconstrained', 'preserve_expected_copy', 'preserve_copy_and_factual_state')
    points = []
    for r in rows:
        paid = r['selected']['frozen']
        expected, factual = np.asarray(r['expected']), np.asarray(r['clean'])
        source_ok = expected[:, 1] >= expected[paid, 1]-1e-12
        factual_ok = (factual >= factual[paid]).all(axis=1)
        admissible = (np.ones(len(expected), dtype=bool), source_ok, source_ok & factual_ok)
        best = [max(np.flatnonzero(ok), key=lambda q: (expected[q, 0], expected[q, 1], q == paid)) for ok in admissible]
        points.append(expected[best]-expected[paid])
    data = np.asarray(points)
    counts = [len(rows), sum(row['endpoints'] for row in rows)]
    report = {}
    for i, regime in enumerate(gates):
        positive = {original_dialogue(r) for r, change in zip(rows, data[:, i, 0], strict=True) if change > 1e-12}
        report[regime] = {'headroom_pp': (100.*data[:, i].sum(axis=0)/counts).tolist(),
                          'improving_dialogues': len(positive)}
    return report


def run(source, output):
    archive = read(source)
    if archive['stage'] != 'development_diagnostic' or archive['read_budget'] != 1:
        raise ValueError('Expected the original development menu replay')
    groups = archive['groups']
    rows = [r for group in groups.values() for r in group['records']]
    pred, folds = predict(rows)
    family = archive['family']+2*len(POLICIES)*len(CONTROLS)*len(groups)
    views = {g: evaluate(group['records'], pred, family) for g, group in groups.items()}
    for g, values in views.items():
        values['label_oracle'] = frontier(groups[g]['records'])
        print(g, values['percent'], {k: v for k, v in values['contrasts'].items() if k.endswith('/frozen')}, flush=True)
        print(g, 'fixed decoder headroom', values['label_oracle'], flush=True)
    atomic_json(output, {'stage': 'cross_fitted_development_diagnostic', 'source': sha(source),
                         'implementation': sha(__file__), 'family': family, 'folds': folds, 'groups': views})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--input', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.input, args.output)
