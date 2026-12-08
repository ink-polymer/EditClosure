"""Decode the occupied slots and their values separately after one frozen read."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_reserve_rank as previous
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize


reserve, reader, decision = previous.reserve, previous.reader, previous.decision
study, guard, switch, actions = reserve.study, reserve.guard, reserve.switch, reserve.actions
METHODS = previous.METHODS
MODES = ('mask_only', 'factorized', 'anchored')
CONTROLS = ('reserve', 'previous', *METHODS[1:])
FAMILY = 5*len(reserve.SLICES)*len(MODES)*len(CONTROLS)*2


@dataclass(frozen=True)
class Case:
    base: object
    frame: object
    prefix: object
    activity: np.ndarray
    requests: tuple
    initial: np.ndarray
    literals: np.ndarray


def occupied(state):
    return sum(int(bit) for bit, value in zip(study.BITS, state, strict=True) if value)


def setup(raw, frozen, parser):
    base, (frame, activity, requests, options, _) = previous.prepare(raw, frozen, parser)
    _, fitted, joint = frozen['fitted']
    lines = reserve.visible_prefix(raw.dialogue, raw.turn.timestamp)
    features = fitted['scaler'].transform(reader.feature_reader(raw, lines)[None])
    heads = np.asarray([h.predict_proba(features)[0, 1] for h in fitted['activity']])
    masks = study.mask_mass(heads, features, joint)
    fixed = np.asarray([occupied(tuple(v if isinstance(v, str) else None for v in w.plan)) for w in frame.case.worlds])
    return Case(base, frame, decision.public_evidence(raw, options), activity, requests, masks, fixed)


def mask_layout(case, view, context, observed, admissible):
    codes = case.literals | ((view.consumers @ study.BITS) if observed else 0)
    indices = codes[admissible]
    size = len(study.MASKS)
    posterior = view.frame.prior*view.read.emission[context[0]]
    greatest = np.zeros(size)
    np.maximum.at(greatest, indices, posterior[admissible])
    support = np.bincount(indices, weights=posterior[admissible], minlength=size)
    count = np.bincount(indices, minlength=size)
    anchor = view.frame.previous[view.read.key].joint[context[0]]
    anchor_mask = codes[anchor]
    mask = study.MASKS
    agreement = mask == mask[anchor_mask]
    probabilities = np.where(mask, case.activity, 1.-case.activity)
    q = view.read.key
    request = [item is not None for item in case.requests]
    typed = [item is not None and item.domain == q[0] and q[1] < item.when for item in case.requests]
    common = np.r_[case.activity, context[2], context[3], context[4], np.eye(3)[q[0]],
                   np.log1p(case.frame.case.turn-q[1]), request, typed, observed]
    rows = np.column_stack((mask, mask.sum(axis=1), agreement, np.arange(size) == anchor_mask,
                            np.log(np.maximum(case.initial, 1e-14)), np.log(np.maximum(probabilities, 1e-14)),
                            np.log1p(count), np.log(np.maximum(support, 1e-14)), np.log(np.maximum(greatest, 1e-14)),
                            np.broadcast_to(common, (size, len(common)))))
    return rows, codes, posterior


def address_map(base):
    choices = previous.alias.other_queries(base)
    return dict(zip(METHODS, (choices[k] for k in ('analytic', 'ec2', 'local_analytic', 'mi', 'analytic')), strict=True))


def train(examples, frozen, parser):
    rng = np.random.default_rng(972520)
    mask_x, mask_y, mask_w, name_x, name_y, name_w = [], [], [], [], [], []
    eligible_training, positive_training = 0, 0
    for i, raw in enumerate(examples, 1):
        case = setup(raw, frozen, parser)
        reference = case.frame.case.reference
        target = occupied(tuple('' not in values for values in reference))
        addresses = tuple(dict.fromkeys(address_map(case.base).values()))
        for q in addresses:
            view = decision.decision_view(case.frame, q, parser['trust'], case.prefix)
            sampled = view.read.names[rng.integers(len(view.read.names))]
            for value, mass in ((raw.hidden[q], 1.-guard.NOISE), (sampled, guard.NOISE)):
                ctx = decision.response_context(view, value)
                design, allowed, _ = decision.response_design(view, ctx)
                masks, code, posterior = mask_layout(case, view, ctx, bool(value), allowed)
                weight = mass/len(addresses)
                mask_x.append(masks.astype(np.float32))
                mask_y.append(np.arange(len(masks)) == target)
                mask_w.append(np.full(len(masks), weight))
                choices = np.flatnonzero(allowed & (code == target))
                if not target or len(choices) < 2:
                    continue
                exact = np.asarray([valid(materialize(case.frame.case.worlds[j], q, value), reference) for j in choices])
                positive = np.flatnonzero(exact)
                negative = np.flatnonzero(~exact)
                high = negative[np.argsort(-posterior[choices[negative]], kind='stable')[:8]]
                rest = np.setdiff1d(negative, high, assume_unique=True)
                draw = rng.choice(rest, min(8, len(rest)), replace=False)
                kept = np.r_[positive, high, draw]
                weights = np.full(len(kept), weight/len(choices))
                if len(draw):
                    weights[-len(draw):] *= len(rest)/len(draw)
                name_x.append(design[choices[kept]].astype(np.float32))
                name_y.append(exact[kept])
                name_w.append(weights)
                eligible_training += 1
                positive_training += int(bool(len(positive)))
        if i % 400 == 0:
            print('Trained from frames', i, flush=True)

    def fit(x, y, weights):
        labels = np.concatenate(y)
        estimator = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=20, min_samples_leaf=45,
                                                   learning_rate=.08, l2_regularization=2., early_stopping=False,
                                                   random_state=972520)
        return estimator.fit(np.concatenate(x), labels, sample_weight=np.concatenate(weights)*32.), len(labels), int(labels.sum())

    mask, mask_count, mask_pos = fit(mask_x, mask_y, mask_w)
    entity, entity_count, entity_pos = fit(name_x, name_y, name_w)
    return {'mask': mask, 'entity': entity}, {'mask_examples': mask_count, 'mask_positives': mask_pos,
                                            'entity_examples': entity_count, 'entity_positives': entity_pos,
                                            'entity_responses': eligible_training, 'entity_responses_with_positive': positive_training}


def frozen_choices(case, view, values, frozen, local):
    worlds = case.frame.case.worlds
    literals = {v for w in worlds for v in w.plan if isinstance(v, str)}
    keys = [switch.observation_key(view, v, case.requests, literals) for v in values]
    options = {key: actions.action_features(view, v, frozen['legacy'], case.activity, case.requests, local)
               for key, v in dict(zip(keys, values, strict=True)).items()}
    features = np.concatenate([x for _, x, _ in options.values()])
    clear = np.concatenate([m for _, _, m in options.values()])
    gains = np.full(len(features), -np.inf)
    for mask, kind in ((clear, 'clear'), (~clear, 'rewrite')):
        if mask.any():
            gains[mask] = actions.utility(frozen['heads'][kind].predict_proba(features[mask]), kind)
    cuts = np.cumsum([len(x) for _, x, _ in options.values()])[:-1]
    picked = {key: switch.select_plan(pair, scores, switch.MARGIN)
              for (key, (pair, _, _)), scores in zip(options.items(), np.split(gains, cuts), strict=True)}
    return [picked[key] for key in keys]


def pick_mask(mask_scores, admissible, codes):
    present = np.bincount(codes[admissible], minlength=len(mask_scores)) > 0
    if not present.any():
        raise ValueError('No feasible plan remains in the single-read branch')
    return int(np.argmax(np.where(present, mask_scores, -np.inf)))


def pick_entity(scores, posterior, feasible):
    best = np.max(scores[feasible])
    return int(np.argmax(np.where(feasible & (scores == best), posterior, -np.inf)))


def replay(case, q, trust, models, frozen, local):
    frame = case.frame
    worlds, reference = frame.case.worlds, frame.case.reference
    view = decision.decision_view(frame, q, trust, case.prefix)
    values = (*view.read.names, frame.case.hidden[q])
    original = frozen_choices(case, view, values, frozen, local)
    keys = [(decision.response_context(view, v), bool(v)) for v in values]
    designs = {}
    for key in dict.fromkeys(keys):
        context, observed = key
        features, allowed, changes = decision.response_design(view, context)
        masks, codes, posterior = mask_layout(case, view, context, observed, allowed)
        designs[key] = features, masks, codes, posterior, allowed & (changes <= 1) if local else allowed
    matrices = np.concatenate([v[0] for v in designs.values()])
    mask_matrix = np.concatenate([v[1] for v in designs.values()])
    mask_scores = models['mask'].predict_proba(mask_matrix)[:, 1].reshape(len(designs), -1)
    ranked = models['entity'].predict_proba(matrices)[:, 1].reshape(len(designs), len(worlds))
    direct = models['direct'].predict_proba(matrices)[:, 1].reshape(len(designs), len(worlds))
    policy = {}
    for key, ms, entities, legacy in zip(designs, mask_scores, ranked, direct, strict=True):
        _, _, codes, posterior, allowed = designs[key]
        best = pick_mask(ms, allowed, codes)
        group = allowed & (codes == best)
        policy[key] = (pick_entity(legacy, posterior, group), pick_entity(entities, posterior, group), entities)
    jga, activity, plans = [], [], []
    target = occupied(tuple('' not in r for r in reference))
    for value, key, baseline in zip(values, keys, original, strict=True):
        _, _, codes, posterior, allowed = designs[key]
        if not allowed[baseline]:
            raise ValueError('Frozen plan exceeded the closed or independent scope')
        first, second, proposal = policy[key]
        anchored = pick_entity(proposal, posterior, allowed & (codes == codes[baseline]))
        ids = (first, second, anchored, baseline)
        states = [materialize(worlds[i], q, value) for i in ids]
        actual_masks = tuple(map(occupied, states))
        if actual_masks != tuple(int(codes[i]) for i in ids):
            raise ValueError('A paid value changed a mask outside its consumers')
        jga.append([int(valid(state, reference)) for state in states])
        activity.append([int(mask == target) for mask in actual_masks])
        plans.append(tuple(worlds[i].plan for i in ids))

    def measured(rows):
        y = np.asarray(rows)
        return np.column_stack(((1.-guard.NOISE)*y[-1]+guard.NOISE*y[:-1].mean(axis=0), y[-1])).tolist()

    return measured(jga), measured(activity), plans[-1]


def evaluate(raw, before, ranked, models, frozen, parser):
    case = setup(raw, frozen, parser)
    addresses = address_map(case.base)
    if before['reads'] != ranked['reads'] or any(tuple(before['reads'][m]) != q or q not in raw.fields or q[1] >= raw.turn.timestamp
                                                 for m, q in addresses.items()):
        raise ValueError('The mask policy changed a physical read')
    cache, scores, masks, plans = {}, {}, {}, {}
    for name, q in addresses.items():
        local = name in ('independent', 'same_read_independent')
        if (q, local) not in cache:
            cache[q, local] = replay(case, q, parser['trust'], models, frozen, local)
        accuracy, activity_label, path = cache[q, local]
        np.testing.assert_allclose(accuracy[-1], before['scores'][name], rtol=0., atol=1e-12)
        scores[name], masks[name], plans[name] = (dict(zip((*MODES, 'reserve'), x, strict=True)) for x in (accuracy, activity_label, path))
    for mode in MODES:
        if scores['closed'][mode][0] > before['ceiling']['reserve'][0]+1e-12:
            raise ValueError('A predicted plan exceeded the fixed-read oracle')
    return {'key': raw.key, 'active': before['active'], 'reads': before['reads'], 'scores': scores, 'masks': masks, 'plans': plans,
            'previous': ranked['scores']['guarded']['closed'], 'original': before['base']['closed'],
            'target': before['target_layer'] is not None, 'ceiling': before['ceiling']['reserve']}


def summarize(rows):
    out = {}
    for group, include in reserve.SLICES.items():
        chosen = [row for row in rows if include(row['active'])]
        jga = {m: {arm: np.asarray([row['scores'][m][arm] for row in chosen]) for arm in (*MODES, 'reserve')} for m in METHODS}
        mask = {arm: np.asarray([row['masks']['closed'][arm] for row in chosen]) for arm in (*MODES, 'reserve')}
        prior = np.asarray([row['previous'] for row in chosen])
        contrast = {f'{arm}/{baseline}': jga['closed'][arm]-(jga['closed']['reserve'] if baseline == 'reserve' else prior
                    if baseline == 'previous' else jga[baseline][arm]) for arm in MODES for baseline in CONTROLS}
        differences = np.column_stack(tuple(contrast.values()))
        differences[np.abs(differences) < 1e-12] = 0.
        sizes, totals = reader.previous.independent_units([row['key'] for row in chosen], differences)
        intervals = previous.all_panel_intervals(np.column_stack((sizes, totals)), FAMILY)
        point = lambda values: {k: (100*v.mean(axis=0)).tolist() for k, v in values.items()}
        out[group] = {'frames': len(chosen), 'dialogues': len(sizes), 'joint_percent': {m: point(arms) for m, arms in jga.items()},
                      'mask_percent': point(mask), 'previous': (100*prior.mean(axis=0)).tolist(),
                      'paired_pp': dict(zip(contrast, intervals, strict=True))}
    target = [row for row in rows if row['target']]
    supported = [row for row in target if row['ceiling'][1]]
    out['target'] = {'frames': len(target), 'supported': len(supported),
                     'joint_clean': {mode: sum(r['scores']['closed'][mode][1] for r in target) for mode in (*MODES, 'reserve')},
                     'mask_clean_supported': {mode: sum(r['masks']['closed'][mode][1] for r in supported) for mode in (*MODES, 'reserve')}}
    return out


def run(paths):
    baseline, earlier = paths.reserve/'freeze.json', paths.rank/'freeze.json'
    frozen_path, direct_path = paths.prior/'model.joblib', paths.rank/'ranker.joblib'
    original, first = reader.read(baseline), reader.read(earlier)
    split_file, rank_file = paths.split/'roster.json', paths.ranking/'roster.json'
    locks = {'split': sha(split_file), 'ranking': sha(rank_file), 'official': sha(paths.official_roster),
             'model': sha(frozen_path), 'read_budget': 1, 'noise': .25}
    if (any(original[k] != value or first[k] != value for k, value in locks.items())
            or original['source'] != sha(reserve.__file__) or first['source'] != sha(previous.__file__)
            or first['ranker'] != sha(direct_path) or first['reserve'] != sha(baseline)
            or first['parser'] != sha(reader.PARSER) or first['training_frames'] != 1834):
        raise ValueError('The frozen reader, matched cohorts or previous one-read comparison changed')
    parser, frozen, direct = map(joblib.load, (reader.PARSER, frozen_path, direct_path))
    if parser['weight_sha'] != first['weights']:
        raise ValueError('The MPNet checkpoint changed')
    split, ranking, official = (reader.read(p) for p in (split_file, rank_file, paths.official_roster))
    partitions = {**split['cohorts'], 'ranking': ranking['dialogues']}
    previous.alias.transfer.check_partitions(partitions)
    training_keys = {(r['dialogue'], t) for r in partitions['fit'] for t in r['turns']}
    train_rows = list(reader.corpus(paths.split, paths.cache, 'fit', split, parser))
    if {r.key for r in train_rows} != training_keys or len(train_rows) != 1834:
        raise ValueError('The fitted heads must use exactly the same supervision frames')
    paths.output.mkdir()
    new_models, stats = train(train_rows, frozen, parser)
    fit_path = paths.output/'heads.joblib'
    with atomic_binary(fit_path, replace=False) as stream:
        joblib.dump(new_models, stream, compress=3)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {**locks, 'source': sha(__file__), 'reserve': sha(baseline), 'previous': sha(earlier), 'heads': sha(fit_path),
                         'mpnet': parser['weight_sha'], 'training_frames': len(train_rows), 'statistics': stats,
                         'ci_family': FAMILY, 'modes': MODES, 'stage': 'existing_development_cohorts'})
    print('Frozen factorized heads', stats, flush=True)
    models = {**new_models, 'direct': direct}
    data = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': previous.alias.transfer.ranking_frames(paths, parser, ranking['dialogues'], reader.read(paths.ranking/'freeze.json')['text_sha']),
            'official': previous.alias.official_frames(paths, parser, official)}
    results, all_rows = {}, []
    for cohort, frames in data.items():
        reference, scores = [reader.read(p/f'{cohort}.json') for p in (paths.reserve, paths.rank)]
        if reference['freeze'] != sha(baseline) or scores['freeze'] != sha(earlier):
            raise ValueError('An input row is not part of the sealed comparison')
        by_key, previous_keys = [{tuple(row['key']): row for row in p['records']} for p in (reference, scores)]
        rows = []
        for raw in frames:
            rows.append(evaluate(raw, by_key.pop(raw.key), previous_keys.pop(raw.key), models, frozen, parser))
            if len(rows) % 200 == 0:
                print('Scored', cohort, len(rows), flush=True)
        if by_key or previous_keys:
            raise ValueError('A fixed evaluation frame was omitted')
        atomic_json(paths.output/f'{cohort}.json', {'freeze': sha(freeze), 'records': rows})
        results[cohort] = summarize(rows)
        if cohort == 'official':
            distinct = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            results['official_distinct'] = summarize([r for r in rows if r['key'][0] in distinct])
        else:
            all_rows.extend(rows)
    results['archived_pooled'] = summarize(all_rows)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features', 'reserve', 'rank', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
