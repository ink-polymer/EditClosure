"""Verify only the candidate a frozen decoder would actually commit."""

import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_acceptance as paired
from . import benchmark_edit_closure_open_update as expanded
from .benchmark_edit_closure_replan import source_signature
from .edit_closure_acceptance import model_inputs, paired_bounds
from .edit_closure_open_replan import materialize


FAMILIES = ('ridge', 'trees')
RULES = [('retain', 0., 0.), *product(FAMILIES, (1., 1.5, 2.5), (0., .025, .06, .12))]


def proposals(trial, scores, old):
    _, mechanism, margin, _, _ = old['best']['setting']
    for field, rows in enumerate(trial.outcomes):
        offset, found = 0, []
        for row in rows:
            forecast = scores[field][offset:offset+len(row.features)]
            offset += len(row.features)
            proposal = None
            if len(forecast):
                allowed = np.ones(len(forecast), dtype=bool)
                if mechanism != 'both':
                    allowed = row.features[:, int(mechanism == 'text')] == 0
                utility = np.where(allowed, forecast, -np.inf)
                top = int(utility.argmax())
                if utility[top] > margin:
                    margin_over_second = float(utility[top] - max([margin, *np.delete(utility, top)]))
                    data = np.r_[model_inputs(row.features[top:top+1])[0], trial.inputs[field],
                                 utility[top], margin_over_second, np.log1p(allowed.sum())]
                    proposal = (top+1, data)
            found.append(proposal)
        assert offset == len(scores[field])
        yield found


def envelope(rows, old, model):
    forecast = expanded.predicted(rows, model)
    return [list(proposals(t, s, old)) for t, s in zip(rows, forecast, strict=True)]


def fit_gate(trials, issued, family):
    x, y, w = [], [], []
    for trial, view in zip(trials, issued, strict=True):
        for terms, observations in zip(view, trial.outcomes, strict=True):
            for proposal, row in zip(terms, observations, strict=True):
                if proposal is not None:
                    index, features = proposal
                    gain, harm, _ = paired_bounds(row)
                    x.append(features)
                    y.append([gain[index-1]/row.weight, harm[index-1]/row.weight])
                    w.append(row.weight/len(trial.fields))
    y = np.array(y)
    if len(x) < 3:
        raise ValueError('Insufficient proposed changes to fit a verifier')
    if family == 'ridge':
        estimator = make_pipeline(StandardScaler(), Ridge(alpha=15.))
        models = (estimator.fit(x, y, ridge__sample_weight=w),)
    else:
        def fit(column):
            m = HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=7, min_samples_leaf=22,
                                              learning_rate=.07, l2_regularization=1.3, random_state=870,
                                              early_stopping=False)
            return m.fit(x, column, sample_weight=w)
        models = tuple(fit(column) for column in y.T)
    return models, {'cases': len(x), 'possible_repairs': int(np.count_nonzero(y[:, 0])),
                    'possible_corruptions': int(np.count_nonzero(y[:, 1]))}


def gate_predictions(issued, models):
    features = [form[1] for trial in issued for row in trial for form in row if form is not None]
    values = (models[0].predict(features) if len(models) == 1 else np.column_stack([m.predict(features) for m in models]))
    score = iter(np.clip(values, 0., 1.))
    return [[[next(score) if form else None for form in row] for row in trial] for trial in issued]


def measure(trial, field, options, forecasts, penalty, threshold, details=False, always=False):
    exact, source, fixed, corrupted, switched = 0., 0., 0, 0, 0
    clean = None
    for row, form, estimate in zip(trial.outcomes[field], options[field], forecasts[field], strict=True):
        choose = form is not None and (always or (estimate is not None and estimate[0]-penalty*estimate[1] > threshold))
        index = form[0] if choose else 0
        exact += row.exact[index]
        source += row.source[index]
        if row.clean is None:
            continue
        _, _, answer_correct = paired_bounds(row)
        fixed = int(not answer_correct[0] and answer_correct[index])
        corrupted = int(answer_correct[0] and not answer_correct[index])
        world = row.worlds[index]
        answer = materialize(world, row.field, row.clean)
        before = materialize(row.worlds[0], row.field, row.clean)
        switched = int(answer != before)
        if details:
            all_states = any(all(v in g for v, g in zip(materialize(w, row.field, row.clean), trial.labels, strict=True))
                             for w in row.worlds)
            clean = {'field': row.field, 'value': row.clean, 'plan': world.plan, 'answer': answer, 'correct': bool(answer_correct[index]),
                     'sources': source_signature(world), 'old_sources': source_signature(row.worlds[0]),
                     'old_answer': before, 'covered': all_states}
    return {'exact': exact, 'source': source, 'fixed': fixed, 'corrupted': corrupted, 'switched': switched, 'clean': clean}


def out_of_fold(trials, old):
    groups = [t.key[0].split(':', 1)[1] for t in trials]
    proposed = [None]*len(trials)
    for train, valid in GroupKFold(n_splits=4).split(trials, groups=groups):
        ranker, _ = expanded.train_updates([trials[i] for i in train], 'boosted')
        for i, proposals_ in zip(valid, envelope([trials[j] for j in valid], old, ranker), strict=True):
            proposed[i] = proposals_
    return proposed


def develop(trials, old):
    groups = [t.key[0].split(':', 1)[1] for t in trials]
    strata = np.asarray([t.section for t in trials])
    traces = np.zeros((len(RULES), len(trials), 4))
    for step, (train, val) in enumerate(GroupKFold(n_splits=5).split(trials, groups=groups), 1):
        fitting, scored = [trials[i] for i in train], [trials[i] for i in val]
        proposed = out_of_fold(fitting, old)
        ranker, _ = expanded.train_updates(fitting, 'boosted')
        candidates = envelope(scored, old, ranker)
        models = {f: fit_gate(fitting, proposed, f) for f in FAMILIES}
        estimates = {f: gate_predictions(candidates, m[0]) for f, m in models.items()}
        for j, t, p in zip(val, scored, candidates, strict=True):
            field = t.choices['frozen']
            base = expanded.original(t)[field][0]
            null = [[None for _ in values] for values in p]
            for k, (family, cost, margin) in enumerate(RULES):
                guesses = estimates[family][list(val).index(j)] if family != 'retain' else null
                r = measure(t, field, p, guesses, cost, margin)
                traces[k, j] = r['exact']-base, r['fixed'], r['corrupted'], r['switched']
        print('nested proposal development fold', step, models['ridge'][1], flush=True)
    report = []
    for setting, matrix in zip(RULES, traces, strict=True):
        cells = {s: matrix[strata == s] for s in dict.fromkeys(strata)}
        stats = {s: {'gain': float(a[:, 0].mean()), 'fixed': int(a[:, 1].sum()), 'lost': int(a[:, 2].sum()),
                     'switched': int(a[:, 3].sum()), 'frames': len(a)} for s, a in cells.items()}
        report.append({'setting': setting, 'strata': stats, 'gain': float(matrix[:, 0].mean()),
                       'worst': min(v['gain'] for v in stats.values()), 'worst_harm': max(v['lost']/v['frames'] for v in stats.values()),
                       'fixed': int(matrix[:, 1].sum()), 'lost': int(matrix[:, 2].sum())})
    safe = [x for x in report if all(v['fixed'] >= v['lost'] for v in x['strata'].values())]
    winner = max(safe, key=lambda x: (x['gain']-.5*x['worst_harm'], x['gain'], x['worst']))
    print('freeze selective repair', winner, flush=True)
    family = winner['setting'][0]
    model, counts = fit_gate(trials, out_of_fold(trials, old), family if family != 'retain' else 'ridge')
    return {'winner': winner, 'model': model, 'counts': counts}, report


def confirm(trials, fitted, opened):
    trials = list(trials)
    issued = envelope(trials, opened, opened['decoder'])
    signals = gate_predictions(issued, fitted['model'])
    family, penalty, threshold = fitted['winner']['setting']
    records = {}
    for t, proposals_, scores in zip(trials, issued, signals, strict=True):
        nulled = [[None for _ in fields] for fields in proposals_]
        chosen = scores if family != 'retain' else nulled
        field = t.choices['frozen']
        prev = measure(t, field, proposals_, nulled, penalty, threshold, True)
        current = measure(t, field, proposals_, chosen, penalty, threshold, True)
        previous_open = measure(t, field, proposals_, nulled, penalty, threshold, True, always=True)
        same = {m: measure(t, t.choices[m], proposals_, chosen, penalty, threshold, True) for m in paired.FIELDS[1:]}
        records.setdefault(t.stratum, []).append({'dialogue': t.key[0], 'turn': t.key[1], 'candidates': t.fields,
                        'reference': [sorted(g) for g in t.labels], 'sources': t.sources,
                        'methods': {'replan': current, 'previous': prev, 'frozen': current, **same},
                        'unguarded': previous_open, 'higher_recall': previous_open})
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('develop', 'confirm'))
    for name in ('data', 'past', 'weights', 'features', 'cache', 'reader', 'artifact', 'prior', 'spans', 'open_model', 'model', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() or (args.stage == 'develop' and args.model.exists()):
        cli.error('Use a new result path')
    old = joblib.load(args.open_model)
    trace = {'inputs': paired.identity(args), 'selector': sha(Path(__file__))}
    if old['integrity'] != trace['inputs']['expanded']:
        raise ValueError('The original model inputs changed')
    trials = expanded.examples(args, args.stage == 'develop', joblib.load(args.spans), expanded.models(args.artifact), joblib.load(args.prior))
    if args.stage == 'develop':
        fitted, report = develop(list(trials), old)
        joblib.dump({**fitted, 'integrity': trace}, args.model)
        atomic_json(args.output, {**{k: v for k, v in fitted.items() if k != 'model'}, 'alternatives': report,
                                  'model': sha(args.model), **trace})
    else:
        frozen = joblib.load(args.model)
        if frozen['integrity'] != trace:
            raise ValueError('Use the frozen selective repair bundle')
        records = confirm(trials, frozen, old)
        atomic_json(args.output, {'records': records, 'model': sha(args.model), **trace})
