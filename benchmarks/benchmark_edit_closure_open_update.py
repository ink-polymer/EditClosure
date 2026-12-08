"""Fit open candidates and a missing-slot query policy on pinned dialogue splits."""

import argparse
from dataclasses import dataclass, replace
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
from . import benchmark_edit_closure_complete as complete
from .benchmark_edit_closure_copy_rank import RATE, other_queries
from .benchmark_edit_closure_lineage import SUPPORT
from .benchmark_edit_closure_replan import source_signature
from .benchmark_edit_closure_source_verifier import make_frames
from .benchmark_edit_closure_state_correction import agreement as original_trace, class_success, models
from .edit_closure_crosswoz import load, public_frames, read_split
from .edit_closure_open_replan import OPEN, materialize
from .edit_closure_open_spans import field_text_hints, fit_spans, predict_spans, visible_prefix
from .edit_closure_open_update import OpenUpdate, query_features
from .edit_closure_policy_portfolio import relative_features, switch
from .edit_closure_state_correction import StateCorrection, preserves_sources
from .results.edit_closure_source_verifier_20261124.route_recovery import masked_development


MECHANISMS = ('text', 'paid', 'both')
MARGINS = (.005, .04, .10)
QUERY = (('frozen', 0.), ('learned', .06), ('learned', .14))
LEARNERS = ('ridge', 'boosted')
CONTROLS = ('frozen', 'ec2', 'mi', 'analytic')


@dataclass
class Outcome:
    weight: float
    exact: np.ndarray
    source: np.ndarray
    features: np.ndarray
    field: tuple
    clean: str | None
    worlds: tuple


@dataclass
class Trial:
    key: tuple
    section: str
    fields: tuple
    choices: dict
    inputs: np.ndarray
    outcomes: list
    labels: tuple
    sources: tuple
    stratum: str


def with_response(world, field, sample):
    if dict(world.assignment).get(field) != sample:
        return world
    pending = (OPEN, field)
    return replace(world, answer=tuple(pending if k == field else v for k, v in zip(world.plan, world.answer, strict=True)),
                   assignment=tuple((k, pending if k == field else v) for k, v in world.assignment))


def outcomes(update):
    read, case = update.correction.read, update.frame.case
    groups = {}
    for value in read.names:
        groups.setdefault(update.response_class(value), []).append(value)
    paid = case.hidden[read.key]
    correct_group = update.response_class(paid)
    groups.setdefault(correct_group, [])
    for key, names in groups.items():
        clean = paid if key == correct_group else None
        sample = names[0] if names else paid
        proposals = update.alternatives(sample)
        worlds = tuple(with_response(w, read.key, sample) for w in (proposals.base, *proposals.alternatives))
        weight = RATE*len(names)/len(read.names)+(1.-RATE)*int(clean is not None)
        exact = np.asarray([class_success(w, read.key, case.reference, names, clean, len(read.names)) for w in worlds])
        converted = [source_signature(w) for w in worlds]
        if not all(preserves_sources(converted[0], s) for s in converted):
            raise ValueError('A proposal lost a COPY source within the same read')
        count = np.asarray([sum(a == b and b >= 0 for a, b in zip(s, case.sources, strict=True)) for s in converted])
        yield Outcome(weight, exact, count*weight, proposals.features, read.key, clean, worlds)


def examples(paths, training, spans, parsed, prior_state):
    parser, old, prior, frozen = parsed
    vectorizer = joblib.load(paths.reader)['vectorizer']
    strata = []
    if training:
        original, _, _ = read_split(paths.data, 'val')
        d, x, trace, _, _ = load(paths.data, paths.features/'embeddings', 'val', vectorizer, parser['weight_sha'],
                                  parser['routes']['vocab'], parser['routes']['places'])
        if trace != parser['dev']:
            raise ValueError('Mismatched validation features')
        ordinary = make_frames(d, x, parser)
        strata.append(('ordinary', 'ordinary', original, ordinary))
        raw, acts, cues, _, originals = masked_development(paths.data)
        d, x, _ = complete.projection(raw, acts, vectorizer, paths.weights, paths.cache/'alias-dev', parser, cues)
        support = complete.route_support(raw, originals)
        strata.append(('metadata', 'metadata', raw,
                       complete.verified_frames(d, x, parser, support, frozen['configuration']['metadata']['boost'])))
    else:
        for name in complete.TESTS:
            raw, acts, cues, support, _ = complete.cohort(paths.data, paths.past, name, parser)
            d, x, _ = complete.projection(raw, acts, vectorizer, paths.weights, paths.cache/name, parser, cues)
            section = 'metadata' if cues is not None else 'ordinary'
            strata.append((name, section, raw, complete.verified_frames(d, x, parser, support, frozen['configuration'][section]['boost'])))
    for name, section, raw, frames in strata:
        by_key = {d['dialogue_id']: d for d in raw}
        decoder = frozen['configuration'][section]['decoder']
        for f in frames:
            prefix = visible_prefix(by_key[f.case.dialogue], f.case.turn)
            public_spans = predict_spans(spans, prefix)
            available = f.case.fields
            hints = field_text_hints(prefix, available, public_spans)
            features = query_features(f, available, public_spans, hints, section == 'metadata')
            controls = {m: available.index(a) for m, a in other_queries(f.rank).items()}
            public_old = [complete.features(f, a, parser, old, decoder, section == 'metadata') for a in available]
            controls['frozen'] = frozen['select'].choose(public_old, controls)
            features = np.column_stack((features, public_old, frozen['select'].scores(public_old)))
            rows = []
            for field in available:
                correction = StateCorrection(f, field, parser, old, decoder, SUPPORT, section == 'metadata')
                rows.append(list(outcomes(OpenUpdate(correction, prior_state, public_spans, hints))))
            yield Trial((f.case.dialogue, f.case.turn), section, available, controls, features, rows,
                        f.case.reference, f.case.sources, name)
        print(name, 'compiled cases', len(frames), flush=True)


def train_updates(trials, family):
    x, y, w = [], [], []
    for frame in trials:
        for query in frame.outcomes:
            for case in query:
                if len(case.features):
                    x.extend(case.features)
                    y.extend((case.exact[1:]-case.exact[0])/case.weight)
                    w.extend([case.weight/(len(frame.outcomes)*len(case.features))]*len(case.features))
    if family == 'ridge':
        learner = make_pipeline(StandardScaler(), Ridge(alpha=5.)).fit(x, y, ridge__sample_weight=w)
    else:
        learner = HistGradientBoostingRegressor(max_iter=100, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=90,
                                               l2_regularization=1., random_state=341, early_stopping=False)
        learner.fit(x, y, sample_weight=w)
    return learner, {'rows': len(y), 'beneficial': int(np.count_nonzero(np.asarray(y) > 0))}


def predicted(trials, model):
    matrices = [row.features for t in trials for group in t.outcomes for row in group if len(row.features)]
    linear = model.predict(np.concatenate(matrices)) if matrices else np.empty(0)
    offset, result = 0, []
    for t in trials:
        table = []
        for group in t.outcomes:
            count = sum(len(row.features) for row in group)
            table.append(linear[offset:offset+count])
            offset += count
        result.append(table)
    return result


def evaluate(trial, estimates, mechanism, margin, details=False):
    scores = []
    for groups, forecast in zip(trial.outcomes, estimates, strict=True):
        gains = iter(forecast)
        exact, source = 0., 0.
        clean = None
        for row in groups:
            utilities = np.asarray([next(gains) for _ in row.features])
            allowed = np.ones(len(utilities), dtype=bool)
            if len(utilities) and mechanism != 'both':
                column = 1 if mechanism == 'text' else 0
                allowed = row.features[:, column] == 0
            index = 0
            if allowed.any():
                candidate = int(np.argmax(np.where(allowed, utilities, -np.inf)))
                if utilities[candidate] > margin:
                    index = candidate+1
            exact += row.exact[index]
            source += row.source[index]
            if details and row.clean is not None:
                w = row.worlds[index]
                z = materialize(w, row.field, row.clean)
                success = all(v in g for v, g in zip(z, trial.labels, strict=True))
                old = materialize(row.worlds[0], row.field, row.clean)
                admitted = [0, *(np.flatnonzero(allowed)+1).tolist()]
                coverage = any(all(v in g for v, g in zip(materialize(row.worlds[i], row.field, row.clean), trial.labels, strict=True))
                               for i in admitted)
                clean = {'field': row.field, 'value': row.clean, 'plan': w.plan, 'answer': z, 'sources': source_signature(w),
                         'correct': bool(success), 'old_answer': old, 'old_sources': source_signature(row.worlds[0]),
                         'covered': coverage}
        scores.append((exact, source, clean))
    return scores


def query_matrix(trial):
    relative = relative_features(trial.inputs)
    return np.column_stack((relative, trial.inputs-trial.inputs[trial.choices['frozen']]))


def train_query(trials, points):
    x = np.concatenate([query_matrix(t) for t in trials])
    values = [np.asarray([r[0] for r in point]) for point in points]
    r = np.concatenate([v-v.mean() for v in values])
    w = np.concatenate([np.full(len(v), 1./len(v)) for v in values])
    learner = make_pipeline(StandardScaler(), Ridge(alpha=3.))
    return learner.fit(x, r, ridge__sample_weight=w)


def original(trial):
    return np.asarray([[sum(row.exact[0] for row in group), sum(row.source[0] for row in group)] for group in trial.outcomes])


def develop(trials):
    sections = np.asarray([t.section for t in trials])
    settings = [(family, m, d, mode, gap) for family in LEARNERS for m in MECHANISMS for d in MARGINS for mode, gap in QUERY]
    scores = np.zeros((len(settings), len(trials), 3))
    groups = [t.key[0].split(':', 1)[1] for t in trials]
    for i, (train, test) in enumerate(GroupKFold(n_splits=5).split(trials, groups=groups), 1):
        train_rows = [trials[j] for j in train]
        for family in LEARNERS:
            model, sizes = train_updates(train_rows, family)
            guesses = predicted(trials, model)
            for branch in MECHANISMS:
                for threshold in MARGINS:
                    query = train_query(train_rows, [evaluate(trials[j], guesses[j], branch, threshold) for j in train])
                    for j in test:
                        sample = trials[j]
                        table = evaluate(sample, guesses[j], branch, threshold)
                        base_index = sample.choices['frozen']
                        estimates = query.predict(query_matrix(sample))
                        base = original(sample)[base_index]
                        for mode, gap in QUERY:
                            k = settings.index((family, branch, threshold, mode, gap))
                            index = switch(estimates, base_index, gap) if mode == 'learned' else base_index
                            reward = table[index]
                            scores[k, j] = (reward[0]-base[0], reward[1]-base[1],
                                            min(reward[0]-table[sample.choices[m]][0] for m in ('ec2', 'mi')))
        print('grouped fit', i, sizes, flush=True)
    audit = []
    for setting, scoreset in zip(settings, scores, strict=True):
        values = {s: scoreset[sections == s].mean(axis=0).tolist() for s in dict.fromkeys(sections)}
        audit.append({'setting': setting, 'strata': values, 'main_delta': float(scoreset[:, 0].mean()),
                      'safe': all(v[0] >= -1e-12 and v[1] >= -1e-12 for v in values.values()),
                      'worst': min(v[0] for v in values.values())})
    best = max(audit, key=lambda r: (r['safe'], r['main_delta'], r['worst']))
    print('selected development setting', best, flush=True)
    family, branch, threshold, mode, _ = best['setting']
    model, sizes = train_updates(trials, family)
    query = (train_query(trials, [evaluate(t, g, branch, threshold) for t,g in zip(trials,predicted(trials,model),strict=True)])
             if mode == 'learned' else None)
    return {'decoder': model, 'selector': query, 'best': best}, audit, sizes


def integrity(paths):
    previous = original_trace(paths)
    files = ('benchmark_edit_closure_open_update.py', 'edit_closure_open_update.py', 'edit_closure_open_spans.py')
    return {'original': previous, 'prior_sha': sha(paths.prior), 'span_sha': sha(paths.spans),
            'source': {name: sha(Path(__file__).with_name(name)) for name in files}}


def confirmation(trials, package):
    _, branch, threshold, mode, gap = package['best']['setting']
    strata = {}
    trials = list(trials)
    for t, guesses in zip(trials, predicted(trials, package['decoder']), strict=True):
        result = evaluate(t, guesses, branch, threshold, details=True)
        previous = original(t)
        selected = t.choices['frozen']
        if mode == 'learned':
            selected = switch(package['selector'].predict(query_matrix(t)), selected, gap)
        methods = {'replan': selected, **{c:t.choices[c] for c in CONTROLS}}
        ledger = {m: {'exact': result[i][0], 'source': result[i][1], 'clean': result[i][2]} for m, i in methods.items()}
        i = t.choices['frozen']
        clean = next(row for row in t.outcomes[i] if row.clean is not None)
        answer = materialize(clean.worlds[0], clean.field, clean.clean)
        ledger['previous'] = {'exact': previous[i, 0], 'source': previous[i, 1], 'clean': {'field': clean.field,
                             'value': clean.clean, 'answer': answer, 'correct': all(v in g for v, g in zip(answer, t.labels, strict=True))}}
        strata.setdefault(t.stratum, []).append({'dialogue': t.key[0], 'turn': t.key[1], 'methods': ledger,
                                              'candidates': t.fields, 'reference': [sorted(s) for s in t.labels],
                                              'sources': t.sources})
    methods = ('replan', *CONTROLS, 'previous')
    def summary(rows):
        answer = {m: float(np.mean([row['methods'][m]['exact'] for row in rows])) for m in methods}
        denominator = sum(s >= 0 for r in rows for s in r['sources'])
        source = {m: sum(row['methods'][m]['source'] for row in rows)/denominator for m in methods}
        return {'frames': len(rows), 'endpoints': denominator, 'accuracy': answer, 'source': source}
    info = {name: summary(rows) for name, rows in strata.items()}
    pooled = summary([row for rows in strata.values() for row in rows])
    print('held-out scores', info, 'pooled', pooled, flush=True)
    return {'strata': info, 'pooled': pooled, 'records': strata}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('spans', 'develop', 'confirm'))
    names = ('data', 'past', 'weights', 'features', 'cache', 'reader', 'artifact', 'prior', 'spans', 'model', 'output')
    for name in names:
        cli.add_argument('--'+name, type=Path, required=True)
    paths = cli.parse_args()
    if paths.output.exists() or (paths.stage == 'develop' and paths.model.exists()):
        cli.error('Use a new output path')
    if paths.stage == 'spans':
        if paths.spans.exists():
            cli.error('Use a new span-model path')
        raw, acts, _ = read_split(paths.data, 'train')
        eligible = {d['dialogue_id']: set(public_frames(d, acts[d['dialogue_id']])) for d in raw}
        fitted, report = fit_spans(raw, eligible)
        joblib.dump(fitted, paths.spans)
        atomic_json(paths.output, {**report, 'span_sha': sha(paths.spans)})
    else:
        prior = joblib.load(paths.prior)
        trace = integrity(paths)
        if prior['integrity'] != trace['original']:
            raise ValueError('The previous state decoder did not match its frozen inputs')
        if paths.stage == 'develop':
            trials = list(examples(paths, True, joblib.load(paths.spans), models(paths.artifact), prior))
            fitted, audit, sizes = develop(trials)
            joblib.dump({**fitted, 'integrity': trace}, paths.model)
            atomic_json(paths.output, {'selected': fitted['best'], 'tried': audit, 'fit': sizes, 'model': sha(paths.model), **trace})
        else:
            fitted = joblib.load(paths.model)
            if fitted['integrity'] != trace:
                raise ValueError('The fitted expansion no longer matches its frozen inputs')
            result = confirmation(examples(paths, False, joblib.load(paths.spans), models(paths.artifact), prior), fitted)
            atomic_json(paths.output, {**result, 'model': sha(paths.model), **trace})
