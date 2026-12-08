"""Calibrate a one-read destination extension without changing venue occupancy."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_factorized as factor
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize


reserve, reader, decision, guard = factor.reserve, factor.reader, factor.decision, factor.guard
METHODS = factor.METHODS
MODES = ('destination', 'route')
CONTROL = ('reserve', *METHODS[1:])
FAMILY = 5*len(reserve.SLICES)*len(MODES)*len(CONTROL)*2
PICKUP, DESTINATION = (int(v) for v in factor.study.BITS[3:5])
THRESHOLDS = (.4, .5, .6, .7, .8, .9, .95, 1.)


@dataclass(frozen=True)
class Proposal:
    plan: int
    features: np.ndarray
    allowed_codes: tuple


def extension_masks(original):
    if original == 0 or original & DESTINATION:
        return ()
    destination = original | DESTINATION
    return (destination,) if original & PICKUP else (destination, destination | PICKUP)


def candidates(case, q, trust, heads, frozen, local, values):
    frame = case.frame
    worlds = frame.case.worlds
    view = decision.decision_view(frame, q, trust, case.prefix)
    original = factor.frozen_choices(case, view, values, frozen, local)
    keys = [(decision.response_context(view, value), bool(value)) for value in values]
    layouts = {}
    for key in dict.fromkeys(keys):
        ctx, filled = key
        x, allowed, changes = decision.response_design(view, ctx)
        masks, codes, posterior = factor.mask_layout(case, view, ctx, filled, allowed)
        if local:
            allowed &= changes <= 1
        layouts[key] = x, masks, codes, posterior, allowed
    rows = np.concatenate([v[0] for v in layouts.values()])
    masks = np.concatenate([v[1] for v in layouts.values()])
    scores = heads['entity'].predict_proba(rows)[:, 1].reshape(len(layouts), len(worlds))
    probabilities = heads['mask'].predict_proba(masks)[:, 1].reshape(len(layouts), -1)
    by_key = dict(zip(layouts, zip(scores, probabilities, strict=True), strict=True))
    output = []
    for value, key, incumbent in zip(values, keys, original, strict=True):
        ctx = key[0]
        _, _, codes, posterior, allowed = layouts[key]
        score, mask_score = by_key[key]
        old = int(codes[incumbent])
        possible = extension_masks(old)
        realized = []
        for domain in (possible[:1], possible):
            available = tuple(m for m in domain if np.any(allowed & (codes == m)))
            if not available:
                realized.append(None)
                continue
            pick = max(available, key=lambda m: (mask_score[m], -m))
            at = factor.pick_entity(score, posterior, allowed & (codes == pick))
            proposal = materialize(worlds[at], q, value)
            if factor.occupied(proposal) != pick or factor.occupied(materialize(worlds[incumbent], q, value)) != old:
                raise ValueError('The extension does not agree with the observed occupancy')
            binding = worlds[at].plan[4] == q
            witness = case.prefix.name_features(proposal[4], q)
            req = case.requests[1]
            support = [req is not None, bool(req and req.name == proposal[4]),
                       bool(req and req.domain == q[0] and q[1] < req.when)]
            features = np.r_[case.activity, factor.study.MASKS[old], factor.study.MASKS[pick],
                             case.initial[pick], case.initial[old], mask_score[pick], mask_score[old],
                             score[at], score[incumbent], np.log(max(posterior[at], 1e-14)),
                             np.log(max(posterior[incumbent], 1e-14)), witness, binding, ctx[2], ctx[3],
                             support, np.eye(3)[q[0]], local, bool(value),
                             float(proposal[4] == proposal[q[0]]), case.prefix.options[4].get(proposal[4], 0.)]
            realized.append(Proposal(at, features, available))
        output.append((incumbent, tuple(realized)))
    return output


def learn(raw_rows, frozen, parser, heads):
    rng = np.random.default_rng(28301)
    x, y, groups, gains, modes, weights = [], [], [], [], [], []
    for n, raw in enumerate(raw_rows, 1):
        case = factor.setup(raw, frozen, parser)
        reference = raw.turn.reference
        addresses = factor.address_map(case.base)
        arms = {(q, m in ('independent', 'same_read_independent')) for m, q in addresses.items()}
        for q, local in sorted(arms):
            names = case.frame.case.priors[q][0]
            values = (raw.hidden[q], names[rng.integers(len(names))])
            for value, (old, proposals), mass in zip(values, candidates(case, q, parser['trust'], heads, frozen, local, values),
                                                    (1.-guard.NOISE, guard.NOISE), strict=True):
                worlds = case.frame.case.worlds
                baseline = valid(materialize(worlds[old], q, value), reference)
                for mode, proposal in zip(MODES, proposals, strict=True):
                    if proposal is None:
                        continue
                    x.append(proposal.features)
                    y.append('' not in reference[4])
                    groups.append(raw.key[0])
                    gains.append(int(valid(materialize(worlds[proposal.plan], q, value), reference))-int(baseline))
                    modes.append(mode)
                    weights.append(mass/len(arms))
        if n % 400 == 0:
            print('Prepared destination examples', n, flush=True)
    matrix, labels, groups, gains, modes, weights = map(np.asarray, (x, y, groups, gains, modes, weights))
    counts = Counter(groups)
    weights /= np.asarray([counts[g] for g in groups])
    weights *= len(weights)/weights.sum()

    def fit(take):
        if np.unique(labels[take]).size != 2:
            raise ValueError('Destination supervision must contain active and inactive examples')
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500))
        return classifier.fit(matrix[take], labels[take], logisticregression__sample_weight=weights[take])

    oof = np.full(len(labels), np.nan)
    for training, held in GroupKFold(n_splits=4).split(matrix, labels, groups):
        if set(groups[training]) & set(groups[held]):
            raise ValueError('An activation calibration fold shares input dialogues')
        oof[held] = fit(training).predict_proba(matrix[held])[:, 1]
    if not np.isfinite(oof).all():
        raise ValueError('An activation calibration example did not receive a held prediction')
    selection = {}
    for mode in MODES:
        screen = modes == mode
        utility = [float(np.dot(weights[screen], gains[screen]*(oof[screen] > t))) for t in THRESHOLDS]
        best = max(zip(utility, THRESHOLDS, strict=True))[1]
        selection[mode] = {'threshold': best, 'oof_utility': utility, 'examples': int(screen.sum()),
                           'oof_selected': int((screen & (oof > best)).sum()),
                           'possible_jga_improvements': int((screen & (gains == 1)).sum()),
                           'possible_jga_regressions': int((screen & (gains == -1)).sum())}
    return fit(np.arange(len(labels))), selection, {'examples': len(labels), 'dialogues': len(counts), 'active': int(labels.sum())}


def replay(case, q, trust, heads, frozen, classifier, thresholds, local, oracle):
    frame = case.frame
    worlds = frame.case.worlds
    values = (*frame.case.priors[q][0], frame.case.hidden[q])
    branches = candidates(case, q, trust, heads, frozen, local, values)
    pending = [proposal.features for _, plans in branches for proposal in plans if proposal is not None]
    probabilities = iter(classifier.predict_proba(pending)[:, 1] if pending else ())
    scores, decisions, changed = [], [], []
    attainable = {mode: False for mode in MODES}
    target = frame.case.reference
    for i, (value, (baseline, options)) in enumerate(zip(values, branches, strict=True)):
        outcomes = [baseline]
        for mode, proposal in zip(MODES, options, strict=True):
            confidence = next(probabilities) if proposal else -1.
            outcomes.append(proposal.plan if proposal and confidence > thresholds[mode] else baseline)
            if proposal and oracle and i == len(values)-1:
                for world in worlds:
                    h = factor.reserve.opening(world)
                    if h not in (None, q):
                        continue
                    terminal = materialize(world, q, value)
                    attainable[mode] |= factor.occupied(terminal) in proposal.allowed_codes and valid(terminal, target)
        states = [materialize(worlds[index], q, value) for index in outcomes]
        if any(any(isinstance(atom, tuple) and atom != q for atom in worlds[index].plan) for index in outcomes):
            raise ValueError('An activation decision used a second address')
        if local and any(sum(a != b for a, b in zip(case.base.case.worlds[case.base.start].answer, state, strict=True)) > 1
                         for state in states):
            raise ValueError('The independent arm changed more than one slot')
        outcomes = tuple(worlds[index].plan for index in outcomes)
        scores.append([int(valid(state, target)) for state in states])
        changed.append([outcomes[0] != candidate for candidate in outcomes[1:]])
        decisions.append(outcomes)
    y = np.asarray(scores)
    results = np.column_stack(((1.-guard.NOISE)*y[-1]+guard.NOISE*y[:-1].mean(axis=0), y[-1])).tolist()
    return results, decisions[-1], changed[-1], attainable


def evaluate(raw, before, models, classifier, gates, frozen, parser):
    case = factor.setup(raw, frozen, parser)
    keys = factor.address_map(case.base)
    cache, scores, plans, changes = {}, {}, {}, {}
    thresholds = {mode: gates[mode]['threshold'] for mode in MODES}
    for method, q in keys.items():
        local = method in ('independent', 'same_read_independent')
        if tuple(before['reads'][method]) != q or q not in raw.fields or q[1] >= raw.turn.timestamp:
            raise ValueError('A fixed physical read was changed')
        if (q, local) not in cache:
            cache[q, local] = replay(case, q, parser['trust'], models, frozen, classifier, thresholds, local,
                                      before['target'] and method == 'closed')
        stats, paths, edits, upper = cache[q, local]
        np.testing.assert_allclose(stats[0], before['scores'][method]['reserve'], atol=1e-12, rtol=0.)
        if before['active'] == 0 and any(s != stats[0] for s in stats[1:]):
            raise ValueError('A destination-only addition changed an empty-state decision')
        scores[method] = dict(zip(('reserve', *MODES), stats, strict=True))
        plans[method] = dict(zip(('reserve', *MODES), paths, strict=True))
        changes[method] = dict(zip(MODES, edits, strict=True))
        if method == 'closed':
            target_upper = upper
            if np.any(np.asarray(stats[1:]) > np.asarray(before['ceiling'])+1e-12):
                raise ValueError('A retained candidate exceeded the fixed-read envelope')
    return {'key': raw.key, 'active': before['active'], 'reads': before['reads'], 'target': before['target'],
            'scores': scores, 'plans': plans, 'changes': changes, 'target_upper': target_upper}


def summarize(rows):
    out = {}
    for name, include in reserve.SLICES.items():
        group = [r for r in rows if include(r['active'])]
        scores = {m: {arm: np.asarray([r['scores'][m][arm] for r in group]) for arm in ('reserve', *MODES)} for m in METHODS}
        contrasts = {f'{mode}/{k}': scores['closed'][mode]-(scores['closed']['reserve'] if k == 'reserve' else scores[k][mode])
                     for mode in MODES for k in CONTROL}
        delta = np.column_stack(tuple(contrasts.values()))
        delta[np.abs(delta) < 1e-12] = 0.
        n, sums = reader.previous.independent_units([r['key'] for r in group], delta)
        intervals = factor.previous.all_panel_intervals(np.column_stack((n, sums)), FAMILY)
        out[name] = {'frames': len(group), 'dialogues': len(n),
                     'percent': {m: {k: (100*v.mean(axis=0)).tolist() for k, v in arms.items()} for m, arms in scores.items()},
                     'paired_pp': dict(zip(contrasts, intervals, strict=True)),
                     'changed_clean': {m: sum(r['changes']['closed'][m] for r in group) for m in MODES}}
    target = [r for r in rows if r['target']]
    out['target'] = {'frames': len(target), 'correct_clean': {m: sum(r['scores']['closed'][m][1] for r in target) for m in MODES},
                     'added_mask_oracle_clean': {m: sum(r['target_upper'][m] for r in target) for m in MODES}}
    return out


def run(paths):
    lock = paths.factor/'freeze.json'
    previous = reader.read(lock)
    model_path, heads_path = paths.prior/'model.joblib', paths.factor/'heads.joblib'
    split_path, ranking_path = paths.split/'roster.json', paths.ranking/'roster.json'
    expected = {'source': sha(factor.__file__), 'model': sha(model_path), 'heads': sha(heads_path),
                'split': sha(split_path), 'ranking': sha(ranking_path), 'official': sha(paths.official_roster),
                'read_budget': 1, 'noise': .25, 'training_frames': 1834}
    if any(previous[key] != value for key, value in expected.items()):
        raise ValueError('The original MPNet, labels or fixed read setup changed')
    parser, frozen, heads = map(joblib.load, (reader.PARSER, model_path, heads_path))
    if parser['weight_sha'] != previous['mpnet']:
        raise ValueError('The original MPNet changed')
    split, ranking, official = (reader.read(p) for p in (split_path, ranking_path, paths.official_roster))
    factor.previous.alias.transfer.check_partitions({**split['cohorts'], 'ranking': ranking['dialogues']})
    training = list(reader.corpus(paths.split, paths.cache, 'fit', split, parser))
    if len(training) != 1834 or {r.key for r in training} != {(r['dialogue'], t) for r in split['cohorts']['fit'] for t in r['turns']}:
        raise ValueError('The destination head must use exactly the original supervision frames')
    paths.output.mkdir()
    learner, gates, statistics = learn(training, frozen, parser, heads)
    checkpoint = paths.output/'destination.joblib'
    with atomic_binary(checkpoint, replace=False) as stream:
        joblib.dump(learner, stream, compress=3)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {**expected, 'source': sha(__file__), 'mask_source': expected['source'], 'factor': sha(lock),
                         'mpnet': parser['weight_sha'], 'destination_head': sha(checkpoint), 'thresholds': THRESHOLDS,
                         'gates': gates, 'statistics': statistics, 'ci_family': FAMILY, 'development': True})
    print('Locked destination policies', gates, statistics, flush=True)
    data = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': factor.previous.alias.transfer.ranking_frames(paths, parser, ranking['dialogues'],
                                                                     reader.read(paths.ranking/'freeze.json')['text_sha']),
            'official': factor.previous.alias.official_frames(paths, parser, official)}
    result, pooled = {}, []
    for cohort, examples in data.items():
        prior = reader.read(paths.factor/f'{cohort}.json')
        if prior['freeze'] != sha(lock):
            raise ValueError('A comparison row lacks its frozen receipt')
        before = {tuple(r['key']): r for r in prior['records']}
        rows = []
        for raw in examples:
            rows.append(evaluate(raw, before.pop(raw.key), heads, learner, gates, frozen, parser))
            if len(rows) % 200 == 0:
                print(cohort, len(rows), flush=True)
        if before or len(rows) != len(prior['records']):
            raise ValueError('An original development frame disappeared')
        atomic_json(paths.output/f'{cohort}.json', {'freeze': sha(freeze), 'records': rows})
        result[cohort] = summarize(rows)
        if cohort == 'official':
            distinct = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            result['official_distinct'] = summarize([r for r in rows if r['key'][0] in distinct])
        else:
            pooled.extend(rows)
    result['archived_pooled'] = summarize(pooled)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features', 'factor', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
