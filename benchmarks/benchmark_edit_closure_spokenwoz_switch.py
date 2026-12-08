"""Learn when a legal one-read plan improves on the incumbent exact state."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_decision as decision
from .benchmark_edit_closure_copy_rank import other_queries
from .edit_closure_copy_rank import fit_reranker, rank_after_read
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize


lex, study, reader, guard = decision.lex, decision.study, decision.reader, decision.guard
INNER_FOLDS = 2
MARGIN = .02
MAX_ACTIVE_RISK = .02
LIMIT_PER_OUTCOME = 5
CONTROLS = decision.CONTROLS
RISK_ARMS = tuple(f'risk_{method}' for method in CONTROLS)
ARMS = (*CONTROLS, *RISK_ARMS, 'closed_zero_margin', 'previous_closed', 'previous_ec2', 'previous_independent', 'previous_mi')


@dataclass(frozen=True)
class Replacement:
    incumbent: int
    candidates: np.ndarray
    states: tuple
    features: np.ndarray


def replacement(view, value, legacy, activity, requests, local):
    frame, read = view.frame, view.read
    worlds = frame.case.worlds
    context = decision.response_context(view, value)
    features, eligible, changes = decision.response_design(view, context)
    if local:
        eligible &= changes <= 1
    choices = frame.previous[read.key]
    before = (choices.independent if local else choices.joint)[context[0]]
    proposal = rank_after_read(frame, read, value, legacy, guard.paid.BLEND, local=local, evidence=context[2])
    first = materialize(worlds[before], read.key, value)
    proposed = materialize(worlds[proposal], read.key, value)
    blocked = any(not a and b and not guard.supports_fill(i, b, worlds[proposal].plan, activity, requests,
                                                          read.key, value, context[2])
                  for i, (a, b) in enumerate(zip(first, proposed, strict=True)))
    incumbent, original = (before, first) if blocked else (proposal, proposed)
    if not eligible[incumbent]:
        raise ValueError('The shared incumbent violated the single-read or independent constraint')
    feasible = np.flatnonzero(eligible)
    materialized = tuple(materialize(worlds[i], read.key, value) for i in feasible)
    changed = np.asarray([answer != original for answer in materialized])
    candidates = feasible[changed]
    states = (original, *(answer for answer, use in zip(materialized, changed, strict=True) if use))
    alternatives = features[candidates]
    relative = np.column_stack((alternatives, alternatives-features[incumbent]))
    return Replacement(incumbent, candidates, states, relative)


def fit_reader(training, parser):
    routes = parser['routes']
    names = lex.lexicon(training)
    extractor = lex.ExactNames(names | routes['places'] | set().union(*routes['vocab']), routes['vocab'])
    model = reader.fit(training, extractor)
    masks = study.fit_masks(training, model['scaler'])
    prepared = [study.prepare(r, extractor, model, masks, parser)[0] for r in training]
    legacy, pairs = fit_reranker(prepared, parser['trust'], guard.NOISE)
    return (extractor, model, masks), legacy, pairs, sorted(names)


def training_comparisons(rows, fitted, legacy, parser):
    matrices, targets, risks, weights = [], [], [], []
    rng = np.random.default_rng(150240)
    for raw in rows:
        frame, activity, requests, options, _ = study.prepare(raw, *fitted, parser)
        prefix = decision.public_evidence(raw, options)
        active = any('' not in slot for slot in frame.case.reference)
        for q in frame.case.fields:
            view = decision.decision_view(frame, q, parser['trust'], prefix)
            analogue = view.read.names[rng.integers(len(view.read.names))]
            for local in (False, True):
                for value, weight in ((frame.case.hidden[q], 1.-guard.NOISE), (analogue, guard.NOISE)):
                    pair = replacement(view, value, legacy, activity, requests, local)
                    if not len(pair.candidates):
                        continue
                    answer = [int(valid(s, frame.case.reference)) for s in pair.states]
                    delta = np.asarray(answer[1:])-answer[0]
                    for outcome in (-1, 0, 1):
                        possible = np.flatnonzero(delta == outcome)
                        if not len(possible):
                            continue
                        keep = rng.choice(possible, min(len(possible), LIMIT_PER_OUTCOME), replace=False)
                        matrices.append(pair.features[keep].astype(np.float32))
                        targets.append(delta[keep].astype(np.int8))
                        risks.append(np.full(len(keep), active and outcome < 0))
                        scale = weight * len(possible)/(len(keep)*len(delta)*len(frame.case.fields)*2)
                        weights.append(np.full(len(keep), scale))
    return np.concatenate(matrices), np.concatenate(targets), np.concatenate(risks), np.concatenate(weights)


def select_plan(pair, gains, margin):
    if not len(gains):
        return pair.incumbent
    best = int(np.argmax(gains))
    return int(pair.candidates[best]) if gains[best] > margin else pair.incumbent


def observation_key(view, value, requests, literals):
    return (decision.response_context(view, value), tuple(req is not None and req.name == value for req in requests),
            value if value in literals else None)


def replay(frame, q, trust, prefix, legacy, models, activity, requests, local):
    view = decision.decision_view(frame, q, trust, prefix)
    actual = frame.case.hidden[q]
    values = (*view.read.names, actual)
    literals = {v for world in frame.case.worlds for v in world.plan if isinstance(v, str)}
    contexts = [observation_key(view, v, requests, literals) for v in values]
    representatives = dict(zip(contexts, values, strict=True))
    pairs = {key: replacement(view, v, legacy, activity, requests, local) for key, v in representatives.items()}
    counts = [len(pair.candidates) for pair in pairs.values()]
    layout = np.concatenate([pair.features for pair in pairs.values()])
    estimate, risk_model = models
    gains = estimate.predict(layout) if len(layout) else np.empty(0)
    risks = risk_model.predict_proba(layout)[:, 1] if len(layout) else np.empty(0)
    split = np.cumsum(counts)[:-1]
    selected = {key: (pair.incumbent, select_plan(pair, scores, MARGIN), select_plan(pair, scores, 0.),
                      select_plan(pair, np.where(risk <= MAX_ACTIVE_RISK, scores, -np.inf), MARGIN))
                for (key, pair), scores, risk in zip(pairs.items(), np.split(gains, split), np.split(risks, split), strict=True)}
    correct = []
    for ctx, value in zip(contexts, values, strict=True):
        plans = tuple(frame.case.worlds[i] for i in selected[ctx])
        answers = tuple(materialize(w, q, value) for w in plans)
        correct.append([int(valid(a, frame.case.reference)) for a in answers])
    exact = np.asarray(correct)
    totals = np.column_stack(((1.-guard.NOISE)*exact[-1]+guard.NOISE*exact[:-1].mean(axis=0), exact[-1]))
    final = tuple(frame.case.worlds[i].plan for i in selected[contexts[-1]])
    return totals.tolist(), final


def evaluate(raw, baseline, fitted, legacy, learner, parser):
    frame, activity, requests, options, _ = study.prepare(raw, *fitted, parser)
    q_map = other_queries(frame)
    fields = dict(zip(CONTROLS, (q_map[k] for k in ('analytic', 'ec2', 'local_analytic', 'mi', 'analytic')), strict=True))
    if [list(q) for q in frame.case.fields] != baseline['addresses'] or any(tuple(baseline['reads'][m]) != q for m, q in fields.items()):
        raise ValueError('The decoder changed a frozen acquisition decision')
    prefix = decision.public_evidence(raw, options)
    cache, scores, plans = {}, {}, {}
    for m, value in fields.items():
        local = m in ('independent', 'same_read_independent')
        key = value, local
        if key not in cache:
            cache[key] = replay(frame, value, parser['trust'], prefix, legacy, learner, activity, requests, local)
        measures, predictions = cache[key]
        np.testing.assert_allclose(measures[0], baseline['scores'][m], rtol=0., atol=1e-12)
        scores[m], plans[m] = measures[1], predictions[1]
        scores[f'risk_{m}'], plans[f'risk_{m}'] = measures[3], predictions[3]
        if m == 'closed':
            scores['closed_zero_margin'], plans['closed_zero_margin'] = measures[2], predictions[2]
            previous, proposed = predictions[:2]
    scores.update({f'previous_{m}': baseline['scores'][m] for m in ('closed', 'ec2', 'independent', 'mi')})
    return {'key': raw.key, 'active': baseline['active'], 'addresses': baseline['addresses'], 'reads': fields,
            'previous_plan': previous, 'new_plan': proposed, 'clean_plans': plans,
            'scores': scores, 'reference': baseline['reference']}


def summarize(rows):
    panels = {}
    for name, accept in lex.SLICES.items():
        subset = [r for r in rows if accept(r['active'])]
        values = {k: np.asarray([r['scores'][k] for r in subset]) for k in ARMS}
        comparisons = [(m, k) for m in ('closed', 'risk_closed') for k in ARMS if k != m]
        delta = np.column_stack([values[m]-values[k] for m, k in comparisons])
        delta[np.abs(delta) < 1e-12] = 0.
        groups, totals = reader.previous.independent_units([r['key'] for r in subset], delta)
        intervals = reader.previous.intervals(groups, totals)
        events = Counter((int(r['scores']['previous_closed'][1]), int(r['scores']['closed'][1])) for r in subset)
        risk_events = Counter((int(r['scores']['previous_closed'][1]), int(r['scores']['risk_closed'][1])) for r in subset)
        comparison_results = dict(zip(comparisons, intervals.tolist(), strict=True))
        panels[name] = {'frames': len(subset), 'dialogues': len(groups),
                        'percent': {k: (100*v.mean(axis=0)).tolist() for k, v in values.items()},
                        'paired_pp': {k: v for (m, k), v in comparison_results.items() if m == 'closed'},
                        'risk_paired_pp': {k: v for (m, k), v in comparison_results.items() if m == 'risk_closed'},
                        'changed_clean_plans': sum(r['previous_plan'] != r['new_plan'] for r in subset),
                        'clean_repairs': events[0, 1], 'clean_regressions': events[1, 0],
                        'risk_changed_clean_plans': sum(r['previous_plan'] != r['clean_plans']['risk_closed'] for r in subset),
                        'risk_clean_repairs': risk_events[0, 1], 'risk_clean_regressions': risk_events[1, 0]}
    return panels


def train_switch(rows, parser):
    groups = [r.key[0] for r in rows]
    folds = list(GroupKFold(INNER_FOLDS).split(rows, groups=groups))
    data, receipts = [], []
    for train, hold in folds:
        fitted, legacy, _, _ = fit_reader([rows[i] for i in train], parser)
        features = training_comparisons([rows[i] for i in hold], fitted, legacy, parser)
        data.append(features)
        receipts.append({'fit': sorted({groups[i] for i in train}), 'scored': sorted({groups[i] for i in hold}),
                         'comparisons': len(features[1]),
                         'active_regressions': int(features[2].sum()),
                         'outcome_counts': {str(k): int((features[1] == k).sum()) for k in (-1, 0, 1)}})
        print('inner switch comparisons', receipts[-1]['outcome_counts'], flush=True)
    x, y, regressions, weights = (np.concatenate(v) for v in zip(*data, strict=True))
    params = dict(max_iter=90, max_leaf_nodes=15, min_samples_leaf=100, learning_rate=.07,
                  l2_regularization=4., early_stopping=False, random_state=8591)
    model = HistGradientBoostingRegressor(**params).fit(x, y, sample_weight=weights*32.)
    risk = HistGradientBoostingClassifier(**params).fit(x, regressions, sample_weight=weights*32.)
    return (model, risk), receipts


def run(paths):
    old_file = paths.prior/'freeze.json'
    old = reader.read(old_file)
    roster = paths.split/'roster.json'
    if (old['source'] != sha(lex.__file__) or old['split'] != sha(roster) or old['noise'] != .25
            or old['catalog_source'] != sha(Path(lex.__file__).parent/'edit_closure_route_evidence.py') or old['read_budget'] != 1):
        raise ValueError('The candidate, split or acquisition protocol changed')
    parser = joblib.load(reader.PARSER)
    rows = list(reader.corpus(paths.split, paths.cache, 'fit', reader.read(roster), parser))
    groups = [r.key[0] for r in rows]
    folds = list(GroupKFold(guard.FOLDS).split(rows, groups=groups))
    manifest = [{'fit': sorted({groups[i] for i in train}), 'held_out': sorted({groups[i] for i in hold})}
                for train, hold in folds]
    if len(rows) != 1834 or manifest != old['folds']:
        raise ValueError('The trained or evaluated dialogues changed')
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    old_paths = tuple(paths.prior/f'fold-{i}.json' for i in range(1, len(folds)+1))
    atomic_json(lock, {'source': sha(__file__), 'lexical_source': sha(lex.__file__), 'decision_source': sha(decision.__file__),
                       'prior': sha(old_file), 'old_folds': [sha(p) for p in old_paths], 'parser': sha(reader.PARSER),
                       'split': sha(roster), 'folds': manifest, 'stage': 'nested_grouped_development', 'read_budget': 1,
                       'noise': guard.NOISE, 'ci_family': reader.previous.FAMILY, 'safety_margin': MARGIN,
                       'fit_inner_folds': INNER_FOLDS, 'comparisons_sample_per_outcome': LIMIT_PER_OUTCOME,
                       'maximum_predicted_active_regression': MAX_ACTIVE_RISK})
    records = []
    for i, ((train, held), prior_file) in enumerate(zip(folds, old_paths, strict=True), 1):
        baseline = reader.read(prior_file)
        matches = {tuple(r['key']): r for r in baseline['records']}
        if baseline['freeze'] != sha(old_file) or set(matches) != {rows[k].key for k in held}:
            raise ValueError('The paired comparison is missing original held data')
        training = [rows[k] for k in train]
        print('fit switch fold', i, len(training), flush=True)
        model, inner = train_switch(training, parser)
        fitted, legacy, count, names = fit_reader(training, parser)
        if count != baseline['training_pairs'] or names != baseline['learned_names']:
            raise ValueError('The outer incumbent used different supervision')
        scored = [evaluate(rows[k], matches[rows[k].key], fitted, legacy, model, parser) for k in held]
        atomic_json(paths.output/f'fold-{i}.json', {'freeze': sha(lock), 'inner': inner, 'records': scored})
        records.extend(scored)
        print('sealed scored fold', i, len(scored), flush=True)
    result = summarize(records)
    atomic_json(paths.output/'results.json', {'freeze': sha(lock), 'records': len(records), 'panels': result})
    print({k: v['paired_pp']['previous_closed'] for k, v in result.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
