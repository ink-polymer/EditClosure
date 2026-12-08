"""Ablate transition calibration and causal presence filtering on SGD API reads."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax

from experiments.io import atomic_json, sha
from .edit_closure_dialogue import control_inputs, delayed_snapshots, fit_reader, plans, read_split
from .edit_closure_noisy_dialogue import (
    Prefix, SEEDS, actual_expected, condition, design, fingerprint, fit, future_outcomes,
    hash_rng, reading, valid_prior,
)
from .edit_closure_value import advance, compose


IDENTITY = (1., 0., 1., 0., 0.)
ARMS = ('original', 'presence_filter', 'transition_calibration', 'combined')
SCENARIOS = (('clean', 0., 'iid'), ('iid10', .10, 'iid'), ('iid25', .25, 'iid'),
             ('iid40', .40, 'iid'), ('shift25', .25, 'shift'))
METHODS = ('none', 'random', 'recent', 'entropy', 'ec2', 'learned_control', 'calibrated', 'analytic')


def action_logits(weights):
    keep = np.clip(weights[:, 0], 1e-15, 1-1e-15)
    return np.log(keep)-np.log1p(-keep), np.log(np.maximum(1e-300, weights[:, 1:]))


def calibrate(logits, parameters):
    log_odds, writes = logits
    slope, offset, temperature, erase, indifferent = parameters
    keep = expit(slope*log_odds+offset)
    adjusted = temperature*writes
    adjusted[:, 0] += erase
    adjusted[:, 1] += indifferent
    return np.column_stack((keep, (1-keep[:, None])*softmax(adjusted, axis=1)))


def fit_transitions(trajectories):
    examples = defaultdict(list)
    labels = defaultdict(list)
    for dialogue, turn_plans in trajectories:
        previous = (0,)*len(dialogue.slots)
        for turn, edits in zip(dialogue.turns, turn_plans, strict=True):
            for before, after, (keep, writes) in zip(previous, turn.reference, edits, strict=True):
                examples[len(writes)].append(np.r_[keep, writes])
                labels[len(writes)].append(0 if before == after else 1+after)
            previous = turn.reference
    batches = [(action_logits(np.asarray(v)), np.asarray(labels[width]), np.arange(len(v)))
               for width, v in sorted(examples.items())]
    n = sum(len(y) for _, y, _ in batches)

    def objective(parameters):
        slope, offset, temperature, erase, indifferent = parameters
        log_likelihood = 0.
        for (log_odds, writes), y, indices in batches:
            keep_logit = slope*log_odds+offset
            adjusted = temperature*writes
            adjusted[:, 0] += erase
            adjusted[:, 1] += indifferent
            hold = -np.logaddexp(0., -keep_logit)
            write = -np.logaddexp(0., keep_logit) + log_softmax(adjusted, axis=1)[indices, y-1]
            log_likelihood += np.where(y == 0, hold, write).sum()
        return -log_likelihood/n

    solution = minimize(objective, IDENTITY, method='L-BFGS-B',
                        bounds=((.10, 4.), (-8., 8.), (.10, 4.), (-8., 8.), (-8., 8.)))
    if not solution.success or not np.isfinite(solution.fun):
        raise ValueError(f'Transition calibration failed: {solution.message}')
    return solution.x, {'slot_transition_labels': n, 'nll_original': objective(IDENTITY),
                        'nll_calibrated': float(solution.fun), 'parameters': solution.x.tolist()}


def recalibrate(turn_plans, parameters):
    flat = defaultdict(list)
    for edits in turn_plans:
        for keep, writes in edits:
            flat[len(writes)].append(np.r_[keep, writes])
    adjusted = {width: iter(calibrate(action_logits(np.asarray(rows)), parameters))
                for width, rows in flat.items()}
    for edits in turn_plans:
        weights = [next(adjusted[len(writes)]) for _, writes in edits]
        yield [(float(w[0]), w[1:]) for w in weights]


def filter_snapshots(slots, domains, calls, turn_plans):
    """Filter on each public presence event before applying the next user edit."""
    prior = [np.eye(1, len(d))[0] for d in domains]
    anchors = {}
    for t, (payload, updates) in enumerate(zip(calls, turn_plans, strict=True)):
        for i, name in enumerate(slots):
            if name in payload:
                prior[i] = valid_prior(prior[i], 0.)
                anchors[i] = (t, prior[i], 1., np.zeros_like(prior[i]))
        for i, (time, at_anchor, keep, writes) in anchors.items():
            next_keep, next_writes = compose(keep, writes, *updates[i])
            anchors[i] = (time, at_anchor, next_keep, next_writes)
        prior = [advance(p, *update) for p, update in zip(prior, updates, strict=True)]
        yield t, anchors, prior.copy()


def prefixes(trajectories, arm, parameters):
    filtered = arm in ('presence_filter', 'combined')
    snapshots = filter_snapshots if filtered else delayed_snapshots
    for dialogue, turn_plans in trajectories:
        calls = [turn.earlier_call for turn in dialogue.turns]
        edits = recalibrate(turn_plans, parameters) if arm in ('transition_calibration', 'combined') else turn_plans
        for t, anchors, posterior in snapshots(dialogue.slots, dialogue.domains, calls, edits):
            entries = tuple(sorted(anchors.items()))
            fields = tuple(dialogue.domains[i].index(calls[a[0]][dialogue.slots[i]]) for i, a in entries)
            if any(value < 2 for value in fields):
                raise ValueError('Historical values must belong to the reportable categorical vocabulary')
            prefix = Prefix(dialogue.cluster, dialogue.service, t, tuple(posterior), entries,
                            dialogue.turns[t].reference, fields)
            yield prefix if filtered else condition(prefix, 0.)


def score(prefix, rate, kind, treatment, control):
    # All choices are made from text and public field metadata before any value is read.
    features, _, ranks, decoders = design(prefix, rate)
    n = len(ranks)
    selected = dict.fromkeys(METHODS)
    if n == 1:
        selected.update(dict.fromkeys(METHODS[1:], 0))
    if n >= 2:
        selected.update({
            'random': hash_rng('rank-random', prefix.cluster, prefix.service, prefix.turn).randrange(n),
            'recent': max(range(n), key=lambda i: ranks[i][:2]),
            'entropy': max(range(n), key=lambda i: ranks[i][1]),
            'ec2': max(range(n), key=lambda i: ranks[i][2]),
            'learned_control': int(np.clip(control.predict([control_inputs(x) for x in features]), -1., 1.).argmax()),
            'calibrated': int(np.clip(treatment.predict(features), -1., 1.).argmax()),
            'analytic': max(range(n), key=lambda i: ranks[i][3]),
        })
    base, aware, _ = future_outcomes(prefix, decoders)
    expected = [actual_expected(r, y, rate, kind) for r, y in zip(aware, prefix.fields, strict=True)]
    samples = {i: [int(aware[i][reading(prefix, i, len(aware[i]), rate, kind, seed)]) for seed in SEEDS]
               for i in set(selected.values())-{None}}
    base_errors = sum(int(p.argmax()) != y for p, y in zip(prefix.posterior, prefix.reference, strict=True))
    return {'fields': n, 'expected': {m: base if i is None else expected[i] for m, i in selected.items()},
            'realized': {m: [base]*len(SEEDS) if i is None else samples[i] for m, i in selected.items()},
            'oracle_one': max(expected, default=base), 'oracle_skip': max([base, *expected]),
            'base_errors': base_errors, 'selected': selected}


def evaluate(examples, arm, name, rate, kind, models):
    treatment, control, _ = models
    frames = [(p.cluster, p.service, p.turn, score(p, rate, kind, treatment, control)) for p in examples]
    multiple = [r[3] for r in frames if r[3]['fields'] >= 2]
    print(arm, name, 'all', len(examples), 'multiple', len(multiple),
          {m: round(100*np.mean([r['expected'][m] for r in multiple]), 3) for m in METHODS}, flush=True)
    return frames


def aggregate(arms, cohort):
    names = list(arms)
    reference = arms['original']
    if any([r[:3] for r in frames] != [r[:3] for r in reference] for frames in arms.values()):
        raise ValueError('Architecture variants have different evaluation keys')
    keep = [i for i, r in enumerate(reference) if cohort == 'all' or r[3]['fields'] >= 2]
    if not keep:
        raise ValueError('Empty evaluation cohort')
    stats = {}
    grouped = defaultdict(lambda: np.zeros(1+len(names)*len(METHODS)))
    for j, (name, frames) in enumerate(arms.items()):
        selected = [frames[i] for i in keep]
        rows = [r[3] for r in selected]
        reads = sum(r['fields'] > 0 for r in rows)
        stats[name] = {'expected': {m: float(np.mean([r['expected'][m] for r in rows])) for m in METHODS},
                       'realized': {m: np.mean([r['realized'][m] for r in rows], axis=0).tolist() for m in METHODS},
                       'oracle_one': float(np.mean([r['oracle_one'] for r in rows])),
                       'oracle_skip': float(np.mean([r['oracle_skip'] for r in rows])),
                       'two_or_more_base_errors': sum(r['base_errors'] >= 2 for r in rows),
                       'reads_per_method': reads}
        for cluster, _, _, r in selected:
            if r['fields'] and any(r['selected'][m] is None for m in METHODS[1:]):
                raise ValueError('One-read policy skipped a frame with an available field')
            g = grouped[cluster]
            g[0] += (j == 0)
            g[1+j*len(METHODS):1+(j+1)*len(METHODS)] += [r['expected'][m] for m in METHODS]
    arr = np.asarray([grouped[key] for key in sorted(grouped)])
    rng = np.random.default_rng(1833)
    ids = rng.integers(len(arr), size=(3000, len(arr)))
    sampled = np.column_stack([arr[ids, j].sum(axis=1) for j in range(arr.shape[1])])

    def index(arm, method):
        return 1+names.index(arm)*len(METHODS)+METHODS.index(method)

    comparisons = {}
    for name in names:
        for other, method in [(name, 'ec2'), (name, 'learned_control'), ('original', 'analytic')]:
            left, right = index(name, 'analytic'), index(other, method)
            comparisons[f'{name}.analytic-{other}.{method}'] = {
                'difference': float((arr[:, left]-arr[:, right]).sum()/len(keep)),
                'ci95': np.quantile((sampled[:, left]-sampled[:, right])/sampled[:, 0], [.025, .975]).tolist()}
    return {'frames': len(keep), 'dialogues': len(arr), 'arms': stats, 'contrasts': comparisons}


def run(data, output, stage, choice):
    train, _, train_manifest = read_split(data/'train')
    dev, _, dev_manifest = read_split(data/'dev')
    target_multi, _, test_manifest = read_split(data/stage, multi=True)
    cohorts = {'multi': target_multi}
    if stage == 'test':
        cohorts['single'], _, single_manifest = read_split(data/stage)
    else:
        single_manifest = None
    fit_text = {fingerprint(d) for d in [*train, *dev]}
    if any(fit_text & {fingerprint(d) for d in split} for split in cohorts.values()):
        raise ValueError('A held-out service trajectory repeats fitting text')
    hasher, reader, training = fit_reader(train)
    dev_plans = list(plans(dev, hasher, reader))
    parameters, calibration = fit_transitions(dev_plans)
    print('Original reader', training, 'transition recalibration', calibration, flush=True)
    arms = ARMS if stage == 'dev' else tuple(dict.fromkeys(('original', choice, *ARMS)))
    scenarios = (SCENARIOS[2],) if stage == 'dev' else SCENARIOS
    ranks = {}
    for arm in arms:
        fit_examples = list(prefixes(dev_plans, arm, parameters))
        ranks[arm] = {rate: fit(fit_examples, rate) for rate in sorted({rate for _, rate, _ in scenarios})}
    match = {arm: {str(rate): model[2] for rate, model in models.items()} for arm, models in ranks.items()}
    results, records = {}, {}
    for name, split in cohorts.items():
        target_plans = list(plans(split, hasher, reader))
        examples = {arm: list(prefixes(target_plans, arm, parameters)) for arm in arms}
        results[name], records[name] = {}, {}
        for scenario, rate, kind in scenarios:
            raw = {arm: evaluate(examples[arm], arm, scenario, rate, kind, ranks[arm][rate]) for arm in arms}
            results[name][scenario] = {cohort: aggregate(raw, cohort) for cohort in ('all', 'multiple')}
            records[name][scenario] = [(r[0], r[1], r[2], {arm: rows[i][3] for arm, rows in raw.items()})
                                       for i, r in enumerate(raw['original']) if r[3]['fields'] >= 2]
    source_files = [Path(__file__).with_name(name) for name in
                    (Path(__file__).name, 'edit_closure_dialogue.py', 'edit_closure_noisy_dialogue.py', 'edit_closure_value.py')]
    atomic_json(output, {'results': results, 'multiple_field_records': records, 'stage': stage,
                         'dev_selected_arm': choice, 'calibration': calibration, 'training': training,
                         'ranking_supervision': match, 'seeds': SEEDS,
                         'dataset_revision': (data/'REVISION').read_text().strip(),
                         'datasets': {'train': train_manifest, 'dev': dev_manifest,
                                      'eval_multi': test_manifest, 'eval_single': single_manifest},
                         'sources': {p.name: sha(p) for p in source_files}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('dev', 'test'), default='dev')
    parser.add_argument('--choice', choices=ARMS)
    args = parser.parse_args()
    if (args.stage == 'test') != (args.choice is not None):
        parser.error('The test stage requires the arm selected on dev')
    run(args.data, args.output, args.stage, args.choice)
