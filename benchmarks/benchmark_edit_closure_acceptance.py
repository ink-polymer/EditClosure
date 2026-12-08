"""Calibrate a paired repair-versus-corruption guard for frozen one-read candidates."""

import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_open_update as expanded
from .benchmark_edit_closure_replan import source_signature
from .edit_closure_acceptance import choose, model_inputs, paired_bounds
from .edit_closure_open_replan import materialize


RULES = ('any', 'witness', 'protect', 'paid')
SETTINGS = (('retain', 'any', 0., 0.),
            *[('margin', e, 0., m) for e, m in product(RULES, (.04, .08, .14, .22))],
            *[(f, e, c, m) for f, e, c, m in product(('paired', 'consensus'), RULES, (1.25, 2., 3.), (.005, .025, .07))])
FIELDS = ('frozen', 'ec2', 'mi', 'analytic')


def fit_pairs(trials):
    x, positive, negative, weights = [], [], [], []
    for t in trials:
        for query in t.outcomes:
            for row in query:
                if not len(row.features):
                    continue
                p, n, _ = paired_bounds(row)
                x.extend(model_inputs(row.features))
                positive.extend(p/row.weight)
                negative.extend(n/row.weight)
                weights.extend([row.weight/(len(t.fields)*len(p))]*len(p))
    matrix = np.asarray(x)
    def fit(target):
        model = HistGradientBoostingRegressor(max_iter=105, learning_rate=.08, max_leaf_nodes=14, min_samples_leaf=75,
                                               l2_regularization=1., random_state=601, early_stopping=False)
        return model.fit(matrix, target, sample_weight=weights)
    return (fit(positive), fit(negative)), {'rows': len(positive), 'possible_repairs': int(np.count_nonzero(positive)),
                                          'possible_corruptions': int(np.count_nonzero(negative))}


def forecast(trials, pairs, boost):
    rows = [row.features for t in trials for q in t.outcomes for row in q if len(row.features)]
    matrix = np.concatenate(rows)
    data = model_inputs(matrix)
    estimates = np.column_stack((boost.predict(matrix), *[np.clip(p.predict(data), 0., 1.) for p in pairs]))
    offset, output = 0, []
    for t in trials:
        table = []
        for q in t.outcomes:
            values = []
            for row in q:
                size = len(row.features)
                values.append(estimates[offset:offset+size])
                offset += size
            table.append(values)
        output.append(table)
    assert offset == len(estimates)
    return output


def replay(trial, index, estimates, setting, details=False):
    exact, source, fixed, corrupted, switched = 0., 0., 0, 0, 0
    clean_view = None
    for row, confidence in zip(trial.outcomes[index], estimates[index], strict=True):
        choice = choose(row.features, confidence, setting)
        exact += row.exact[choice]
        source += row.source[choice]
        if row.clean is None:
            continue
        _, _, clean = paired_bounds(row)
        fixed = int(not clean[0] and clean[choice])
        corrupted = int(clean[0] and not clean[choice])
        world = row.worlds[choice]
        answer = materialize(world, row.field, row.clean)
        base = materialize(row.worlds[0], row.field, row.clean)
        switched = int(answer != base)
        if details:
            covered = any(all(v in g for v, g in zip(materialize(w, row.field, row.clean), trial.labels, strict=True))
                          for w in row.worlds)
            clean_view = {'field': row.field, 'value': row.clean, 'plan': world.plan, 'answer': answer,
                          'sources': source_signature(world), 'old_sources': source_signature(row.worlds[0]),
                          'old_answer': base, 'correct': bool(clean[choice]), 'covered': covered}
    return {'exact': exact, 'source': source, 'clean': clean_view,
            'fixed': fixed, 'corrupted': corrupted, 'switched': switched}


def develop(trials, old):
    groups = [t.key[0].split(':', 1)[1] for t in trials]
    sections = np.asarray([t.section for t in trials])
    quality = np.zeros((len(SETTINGS), len(trials), 4))
    for fold, (train, validation) in enumerate(GroupKFold(n_splits=5).split(trials, groups=groups), 1):
        fit = [trials[i] for i in train]
        scored = [trials[i] for i in validation]
        paired, size = fit_pairs(fit)
        boost, _ = expanded.train_updates(fit, 'boosted')
        predictions = forecast(scored, paired, boost)
        for j, t, prediction in zip(validation, scored, predictions, strict=True):
            index = t.choices['frozen']
            baseline = expanded.original(t)[index]
            for k, setting in enumerate(SETTINGS):
                score = replay(t, index, prediction, setting)
                quality[k, j] = score['exact']-baseline[0], score['fixed'], score['corrupted'], score['switched']
        print('paired development fold', fold, size, flush=True)
    candidates = []
    for settings, y in zip(SETTINGS, quality, strict=True):
        rows = {section: y[sections == section] for section in dict.fromkeys(sections)}
        reports = {section: {'delta': float(row[:, 0].mean()), 'fixed': int(row[:, 1].sum()),
                             'corrupted': int(row[:, 2].sum()), 'switches': int(row[:, 3].sum()), 'frames': len(row)}
                   for section, row in rows.items()}
        candidates.append({'settings': settings, 'strata': reports, 'delta': float(y[:, 0].mean()),
                           'corrupted': int(y[:, 2].sum()), 'fixed': int(y[:, 1].sum()),
                           'minimum': min(row['delta'] for row in reports.values()),
                           'harm_rate': max(row['corrupted']/row['frames'] for row in reports.values())})
    # Reject settings with a net loss on clean data in either view. Price the observed
    # clean corruptions separately from the average noisy exact-accuracy loss.
    admissible = [r for r in candidates if r['delta'] >= -1e-12 and all(
        item['fixed'] >= item['corrupted'] for item in r['strata'].values())]
    winner = max(admissible, key=lambda r: (r['delta']-r['harm_rate'], r['delta'],
                                           -sum(v['switches'] for v in r['strata'].values())))
    high_gain = max(candidates, key=lambda r: (r['minimum'] >= -1e-12, r['delta']))
    print('freeze acceptance rule', winner, flush=True)
    print('freeze higher-recall diagnostic', high_gain, flush=True)
    paired, size = fit_pairs(trials)
    return {'pairs': paired, 'boost': old['decoder'], 'winner': winner, 'high_gain': high_gain}, candidates, size


def confirm(trials, decision, old):
    trials = list(trials)
    paired = forecast(trials, decision['pairs'], decision['boost'])
    old_predictions = expanded.predicted(trials, old['decoder'])
    _, mechanism, margin, _, _ = old['best']['setting']
    records = {}
    for t, guesses, base_guesses in zip(trials, paired, old_predictions, strict=True):
        q = t.choices['frozen']
        saved = replay(t, q, guesses, ('retain', 'any', 0., 0.), True)
        main = replay(t, q, guesses, decision['winner']['settings'], True)
        unguarded = expanded.evaluate(t, base_guesses, mechanism, margin, details=True)[q]
        old_answer = unguarded[2]
        peers = {m: replay(t, t.choices[m], guesses, decision['winner']['settings'], True) for m in FIELDS[1:]}
        diagnostic = replay(t, q, guesses, decision['high_gain']['settings'], True)
        records.setdefault(t.stratum, []).append({'dialogue': t.key[0], 'turn': t.key[1],
             'candidates': t.fields, 'reference': [sorted(g) for g in t.labels], 'sources': t.sources,
             'methods': {'replan': main, 'previous': saved, 'frozen': main, **peers},
             'higher_recall': diagnostic,
             'unguarded': {'exact': unguarded[0], 'source': unguarded[1], 'clean': old_answer,
                           'fixed': int(not saved['clean']['correct'] and old_answer['correct']),
                           'corrupted': int(saved['clean']['correct'] and not old_answer['correct']),
                           'switched': int(old_answer['answer'] != saved['clean']['answer'])}})

    def summarize(rows):
        methods = set(rows[0]['methods'])-{'frozen'}
        values = {m: [r['methods'][m] for r in rows] for m in methods}
        values['unguarded'] = [r['unguarded'] for r in rows]
        values['higher_recall'] = [r['higher_recall'] for r in rows]
        denominator = sum(s >= 0 for r in rows for s in r['sources'])
        return {m: {'exact': float(np.mean([r['exact'] for r in data])), 'source': sum(r['source'] for r in data)/denominator,
                    **{k: sum(r[k] for r in data) for k in ('fixed', 'corrupted', 'switched')}} for m, data in sorted(values.items())}

    strata = {k: summarize(rows) for k, rows in records.items()}
    pooled = summarize([r for rows in records.values() for r in rows])
    print('paired confirmation', {'strata': strata, 'pooled': pooled}, flush=True)
    return {'strata': strata, 'pooled': pooled, 'records': records}


def identity(paths):
    integrity = expanded.integrity(paths)
    return {'expanded': integrity, 'folded_open_model': sha(paths.open_model),
            'source': {p: sha(Path(__file__).with_name(p)) for p in ('benchmark_edit_closure_acceptance.py', 'edit_closure_acceptance.py')}}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('develop', 'confirm'))
    for name in ('data', 'past', 'weights', 'features', 'cache', 'reader', 'artifact', 'prior', 'spans', 'open_model', 'model', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() or (args.stage == 'develop' and args.model.exists()):
        cli.error('Use a new result path')
    old = joblib.load(args.open_model)
    trace = identity(args)
    if old['integrity'] != trace['expanded']:
        raise ValueError('The original open-candidate model did not match its inputs')
    trials = expanded.examples(args, args.stage == 'develop', joblib.load(args.spans), expanded.models(args.artifact), joblib.load(args.prior))
    if args.stage == 'develop':
        model, candidates, count = develop(list(trials), old)
        joblib.dump({**model, 'integrity': trace}, args.model)
        atomic_json(args.output, {'winner': model['winner'], 'higher_recall': model['high_gain'], 'alternatives': candidates, 'fit': count,
                                  'model': sha(args.model), **trace})
    else:
        frozen = joblib.load(args.model)
        if frozen['integrity'] != trace:
            raise ValueError('This run must use the frozen acceptance rule')
        atomic_json(args.output, {**confirm(trials, frozen, old), 'model': sha(args.model), **trace})
