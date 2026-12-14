"""Screen switches under public clean-state and COPY agreement after training-only fit."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks.edit_closure_holdout_intake import read
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_read_stability_fit as fitted
from benchmarks.replays.edit_closure_directed_endpoints_20261124.verify import intervals
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha


HERE = artifact_path(__file__).parent
POLICIES = ('clean_agreement', 'state_and_copy_agreement', 'uniform_agreement')
CONTROLS = (*fitted.earlier.CONTROLS, 'split_guarded')
EPS = 1e-12


def decide(view, witnessed, forecast, paid):
    # A unit agreement against the incumbent's clean distribution certifies
    # one common simulated clean state when both names are text-witnessed.
    clean = witnessed & witnessed[paid] & np.isclose(view[:, 4], 1., atol=EPS, rtol=0.)
    # Each candidate's cross-domain peer mixture includes the other candidate
    # or they share the mixture. Within a single-domain menu, each includes
    # every other address. Unit mass in both checks therefore identifies one
    # common COPY signature under the two simulated response laws.
    stable = np.isclose(view[:, 2:4], 1., atol=EPS, rtol=0.).all(axis=1)
    joint = clean & stable & stable[paid]
    q = []
    for keep in (clean, joint):
        guarded = forecast.copy()
        guarded[~keep, 4] = -np.inf
        q.append(fitted.choose(guarded, paid, guard=True))
    joint[paid] = True
    q.append(fitted.select(view[:, 5], paid, joint))
    return q


def analyze(rows, public, forecasts, family):
    expected, clean, decisions = [], [], []
    for row in rows:
        key = tuple(row['key'])
        view, forecast = public.pop(key), forecasts.pop(key)
        paid = row['selected']['frozen']
        if view['fields'] != row['fields'] or view['frozen'] != paid:
            raise ValueError('The public comparison altered the read menu')
        x = np.asarray(view['stability'])
        choices = decide(x, np.asarray(view['witnessed']), np.asarray(forecast['feature_forecasts']), paid)
        reference = {**row['selected'], 'split_guarded': forecast['choices']['split_guarded']}
        cols = [*choices, *(reference[c] for c in CONTROLS)]
        expected.append(np.asarray(row['expected'])[cols])
        clean.append(np.asarray(row['clean'])[cols])
        decisions.append({'key': key, 'choices': dict(zip(POLICIES, choices, strict=True))})
    if public or forecasts:
        raise ValueError('A public development roster was not covered')
    expected, clean = np.asarray(expected), np.asarray(clean)
    delta = (expected[:, :len(POLICIES), None]-expected[:, None, len(POLICIES):]).reshape(len(rows), -1, 2)
    delta[np.abs(delta) < EPS] = 0.
    bounds = intervals(rows, delta, family).transpose(1, 2, 0)
    columns = [(pi, ci, m, b) for pi, m in enumerate(POLICIES) for ci, b in enumerate(CONTROLS, len(POLICIES))]
    contrasts = {f'{m}/{b}': {'paired_pp': bounds[j].tolist(), 'regressions': (delta[:, j] < 0.).sum(axis=0).tolist(),
                              'improvements': (delta[:, j] > 0.).sum(axis=0).tolist(),
                              'clean_regressions': (clean[:, pi] < clean[:, ci]).sum(axis=0).tolist()}
                 for j, (pi, ci, m, b) in enumerate(columns)}
    counts = [len(rows), sum(row['endpoints'] for row in rows)]
    return {'accuracy': dict(zip((*POLICIES, *CONTROLS), (100.*expected.sum(axis=0)/counts).tolist(), strict=True)),
            'contrasts': contrasts, 'decisions': decisions}


def run(output):
    inputs = {'scores': HERE/'english-read-value-development.json', 'features': HERE/'english-read-stability-features.json',
              'training_only': HERE/'english-read-stability-training-evaluation.json',
              'freeze': HERE/'english-read-stability-training-freeze.json',
              'old_fit': HERE/'english-read-stability-crossfit.json', 'temporal': HERE/'english-read-stability-temporal.json'}
    digests = {k: sha(p) for k, p in inputs.items()}
    raw = {k: read(v) for k, v in inputs.items() if k != 'freeze'}
    asset = raw['training_only']
    if (asset['stage'] != 'disjoint_development_diagnostic' or asset['freeze'] != digests['freeze']
            or asset['earlier'] != digests['old_fit'] or raw['old_fit']['address_scores'] != digests['scores']
            or raw['old_fit']['features'] != digests['features'] or raw['temporal']['input'] != digests['old_fit']):
        raise ValueError('The validation, one-read features or frozen training fit changed')
    groups = raw['scores']['groups']
    family = asset['family']+raw['temporal']['family']-raw['old_fit']['family']+2*len(groups)*len(POLICIES)*len(CONTROLS)
    results = {}
    for view, report in groups.items():
        public = {tuple(r['key']): r for r in raw['features']['groups'][view]}
        predictions = {tuple(r['key']): r for r in asset['groups'][view]['records']}
        result = analyze(report['records'], public, predictions, family)
        results[view] = result
        print(view, result['accuracy'], {k: v for k, v in result['contrasts'].items() if k.endswith('/frozen')}, flush=True)
    atomic_json(output, {'stage': 'post_hoc_development_guard_diagnostic', 'family': family,
                         'source': sha(__file__), 'inputs': digests, 'groups': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use an unused output path')
    run(args.output)
