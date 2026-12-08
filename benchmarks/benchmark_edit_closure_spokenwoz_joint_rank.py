"""Compare supported closed plans by exact-state probability after one frozen read."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_destination as previous
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize


factor, reader, decision, guard = previous.factor, previous.reader, previous.decision, previous.guard
METHODS = previous.METHODS
MODES = ('joint', 'exact_rank')
CONTROLS = ('reserve', 'route', *METHODS[1:])
FAMILY = 5*len(previous.reserve.SLICES)*len(CONTROLS)*len(MODES)*2
MARGINS = (0., .02, .05, .1, .2, 1.)
ROUTE = previous.PICKUP | previous.DESTINATION
VOCAB = ('mask', 'entity', 'direct')


def layout(case, q, trust, heads, frozen, local, values):
    view = decision.decision_view(case.frame, q, trust, case.prefix)
    worlds = case.frame.case.worlds
    original = factor.frozen_choices(case, view, values, frozen, local)
    keys = [(decision.response_context(view, value), bool(value)) for value in values]
    designs = {}
    for key in dict.fromkeys(keys):
        context, observed = key
        x, allowed, changes = decision.response_design(view, context)
        if local:
            allowed &= changes <= 1
        masks, codes, posterior = factor.mask_layout(case, view, context, observed, allowed)
        designs[key] = x, masks, allowed, codes, posterior
    matrix = np.concatenate([d[0] for d in designs.values()])
    masks = np.concatenate([d[1] for d in designs.values()])
    occupancy = heads['mask'].predict_proba(masks)[:, 1].reshape(len(designs), -1)
    entity, direct = (heads[m].predict_proba(matrix)[:, 1].reshape(len(designs), len(worlds))
                      for m in ('entity', 'direct'))
    ready = dict(zip(designs, zip(occupancy, entity, direct, strict=True), strict=True))
    for key, value, incumbent in zip(keys, values, original, strict=True):
        _, _, allowed, codes, posterior = designs[key]
        activity, names, exact = ready[key]
        old = int(codes[incumbent])
        if not allowed[incumbent]:
            raise ValueError('The incumbent fell outside its matched one-read scope')
        # Preserve venue occupancy and permit route additions and same-mask reranking.
        masks = sorted({int(m) for m in codes[allowed] if old and m & old == old and (m ^ old) & ~ROUTE == 0})
        candidates = {incumbent: materialize(worlds[incumbent], q, value)}
        for mask in masks:
            feasible = allowed & (codes == mask)
            for score in (names, exact):
                j = factor.pick_entity(score, posterior, feasible)
                if j in candidates:
                    continue
                state = materialize(worlds[j], q, value)
                if factor.occupied(state) != mask:
                    raise ValueError('The predicted occupancy and closed response disagree')
                if all(guard.supports_fill(i, name, worlds[j].plan, case.activity, case.requests, q, value, key[0][2])
                       for i, (before, name) in enumerate(zip(candidates[incumbent], state, strict=True)) if name and not before):
                    candidates[j] = state
        indices = np.asarray(tuple(candidates))
        code = codes[indices]
        probabilities = np.column_stack((activity[code], names[indices], exact[indices]))
        assert probabilities.shape[1] == len(VOCAB)
        x = np.column_stack((logit(np.clip(probabilities, 1e-7, 1.-1e-7)),
                             np.log(np.maximum(posterior[indices], 1e-14)),
                             factor.study.MASKS[code], factor.study.MASKS[code] != factor.study.MASKS[old]))
        yield indices, tuple(candidates.values()), x, probabilities[:, 0]*probabilities[:, 1]


def select(probabilities, margin):
    best = int(np.argmax(probabilities))
    return best if probabilities[best]-probabilities[0] > margin else 0


def learn(training, frozen, parser, heads):
    rng = np.random.default_rng(48151)
    designs, labels, groups, weights, blocks = [], [], [], [], []
    size, frames = 0, 0
    for frames, raw in enumerate(training, 1):
        case = factor.setup(raw, frozen, parser)
        arms = {(q, m in ('independent', 'same_read_independent')) for m, q in factor.address_map(case.base).items()}
        for q, local in sorted(arms):
            names = case.frame.case.priors[q][0]
            values = (raw.hidden[q], names[rng.integers(len(names))])
            for (_, states, x, _), mass in zip(layout(case, q, parser['trust'], heads, frozen, local, values),
                                             (1.-guard.NOISE, guard.NOISE), strict=True):
                if len(x) < 2:
                    continue
                truth = np.asarray([valid(state, raw.turn.reference) for state in states], dtype=int)
                w = mass/len(arms)
                designs.append(x)
                labels.append(truth)
                groups.extend([raw.key[0]]*len(x))
                weights.extend([w/len(x)]*len(x))
                blocks.append((size, size+len(x), w, raw.key[0]))
                size += len(x)
        if frames % 400 == 0:
            print('Prepared', frames, 'original training frames', flush=True)
    matrix, labels = np.concatenate(designs), np.concatenate(labels)
    groups, weights = np.asarray(groups), np.asarray(weights)
    count = Counter(group for _, _, _, group in blocks)
    weights /= np.asarray([count[g] for g in groups])
    weights *= len(weights)/weights.sum()

    def fit(indices):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.3, max_iter=500))
        return model.fit(matrix[indices], labels[indices], logisticregression__sample_weight=weights[indices])

    oof = np.full(len(labels), np.nan)
    folds = []
    for fitting, held in GroupKFold(n_splits=4).split(matrix, labels, groups):
        train_groups, held_groups = set(groups[fitting]), set(groups[held])
        assert not train_groups & held_groups
        oof[held] = fit(fitting).predict_proba(matrix[held])[:, 1]
        folds.append(sorted(held_groups))
    assert np.isfinite(oof).all()
    utility = [sum(mass/count[g]*(int(labels[a+select(oof[a:b], margin)])-int(labels[a]))
                   for a, b, mass, g in blocks) for margin in MARGINS]
    best = max(zip(utility, MARGINS, strict=True))[1]
    stats = {'training_frames': frames, 'training_dialogues_with_choice': len(count),
             'candidate_rows': len(labels), 'exact_positives': int(labels.sum()), 'candidate_menus': len(blocks),
             'candidate_repair': sum(bool(labels[a:b].any() and not labels[a]) for a, b, _, _ in blocks),
             'held_dialogues': folds, 'oof_utility': utility, 'margin': best}
    return fit(np.arange(len(labels))), stats


def replay(case, q, trust, frozen, heads, classifier, margin, local):
    reference = case.frame.case.reference
    worlds = case.frame.case.worlds
    values = (*case.frame.case.priors[q][0], case.frame.case.hidden[q])
    menus = list(layout(case, q, trust, heads, frozen, local, values))
    probs = classifier.predict_proba(np.concatenate([menu[2] for menu in menus]))[:, 1]
    scores, saved, upper = [], [], []
    offset = 0
    for (indices, states, _, joint), value in zip(menus, values, strict=True):
        learned = probs[offset:offset+len(indices)]
        offset += len(indices)
        picked = [0, select(joint, 0.), select(learned, margin)]
        chosen = [worlds[indices[j]].plan for j in picked]
        if not any(states[0]) and any(states[j] != states[0] for j in picked):
            raise ValueError('An empty plan gained a slot')
        if any(any(isinstance(atom, tuple) and atom != q for atom in plan) for plan in chosen):
            raise ValueError('A candidate used a second address')
        if local and any(sum(a != b for a, b in zip(case.base.case.worlds[case.base.start].answer, states[j], strict=True)) > 1
                         for j in picked):
            raise ValueError('The independent decoder changed multiple slots')
        measured = [int(valid(state, reference)) for state in states]
        scores.append([measured[j] for j in picked])
        saved.append(chosen)
        upper.append(int(any(measured)))
    scores = np.asarray(scores)
    return np.column_stack(((1.-guard.NOISE)*scores[-1]+guard.NOISE*scores[:-1].mean(axis=0), scores[-1])).tolist(), saved[-1], upper[-1]


def evaluate(raw, archived, frozen, parser, heads, classifier, margin):
    case = factor.setup(raw, frozen, parser)
    addresses = factor.address_map(case.base)
    cache, scores, plans = {}, {}, {}
    for method, q in addresses.items():
        local = method in ('independent', 'same_read_independent')
        assert tuple(archived['reads'][method]) == q and q in raw.fields and q[1] < raw.turn.timestamp
        if (q, local) not in cache:
            cache[q, local] = replay(case, q, parser['trust'], frozen, heads, classifier, margin, local)
        stats, chosen, upper = cache[q, local]
        np.testing.assert_allclose(stats[0], archived['scores'][method]['reserve'], rtol=0., atol=1e-12)
        scores[method] = {**dict(zip(('reserve', *MODES), stats, strict=True)),
                          'route': archived['scores'][method]['route']}
        plans[method] = dict(zip(('reserve', *MODES), chosen, strict=True))
        if method == 'closed':
            target_upper = upper
    return {'key': raw.key, 'active': archived['active'], 'target': archived['target'], 'reads': archived['reads'],
            'scores': scores, 'plans': plans, 'menu_upper_clean': target_upper}


def summarize(rows):
    out = {}
    for name, accepts in previous.reserve.SLICES.items():
        group = [r for r in rows if accepts(r['active'])]
        values = {k: {m: np.asarray([r['scores'][k][m] for r in group]) for m in ('reserve', 'route', *MODES)}
                  for k in METHODS}
        diffs = {f'{arm}/{control}': values['closed'][arm]-(values['closed'][control] if control in ('reserve', 'route')
                 else values[control][arm]) for arm in MODES for control in CONTROLS}
        matrix = np.column_stack(tuple(diffs.values()))
        matrix[np.abs(matrix) < 1e-12] = 0.
        n, sums = reader.previous.independent_units([r['key'] for r in group], matrix)
        intervals = factor.previous.all_panel_intervals(np.column_stack((n, sums)), FAMILY)
        out[name] = {'frames': len(group), 'dialogues': len(n), 'paired_pp': dict(zip(diffs, intervals, strict=True)),
                     'percent': {k: {m: (100*score.mean(axis=0)).tolist() for m, score in stats.items()}
                                 for k, stats in values.items()}}
    target = [r for r in rows if r['target']]
    out['target'] = {'frames': len(target), 'menu_upper_clean': sum(r['menu_upper_clean'] for r in target),
                     'correct_clean': {m: sum(r['scores']['closed'][m][1] for r in target) for m in ('reserve', 'route', *MODES)}}
    return out


def run(paths):
    lock = paths.destination/'freeze.json'
    parent = reader.read(lock)
    files = {'model': paths.prior/'model.joblib', 'heads': paths.factor/'heads.joblib',
             'split': paths.split/'roster.json', 'ranking': paths.ranking/'roster.json', 'official': paths.official_roster,
             'factor': paths.factor/'freeze.json'}
    assert parent['source'] == sha(previous.__file__) and parent['read_budget'] == 1 and parent['noise'] == guard.NOISE == .25
    receipts = {name: sha(p) for name, p in files.items()}
    assert all(parent[k] == v for k, v in receipts.items())
    parser, frozen, heads = map(joblib.load, (reader.PARSER, files['model'], files['heads']))
    assert parser['weight_sha'] == parent['mpnet']
    direct_lock, direct_model = paths.rank/'freeze.json', paths.rank/'ranker.joblib'
    assert reader.read(files['factor'])['previous'] == sha(direct_lock)
    assert reader.read(direct_lock)['ranker'] == sha(direct_model)
    receipts.update({'direct_lock': sha(direct_lock), 'direct_model': sha(direct_model)})
    heads['direct'] = joblib.load(direct_model)
    split, ranking, official = (reader.read(files[k]) for k in ('split', 'ranking', 'official'))
    transfer = factor.previous.alias.transfer
    transfer.check_partitions({**split['cohorts'], 'ranking': ranking['dialogues']})
    roster = {(r['dialogue'], t) for r in split['cohorts']['fit'] for t in r['turns']}
    assert len(roster) == parent['training_frames'] == 1834
    raw_training = list(reader.corpus(paths.split, paths.cache, 'fit', split, parser))
    assert len(raw_training) == len(roster) and {r.key for r in raw_training} == roster
    paths.output.mkdir()
    classifier, stats = learn(raw_training, frozen, parser, heads)
    model = paths.output/'joint-ranker.joblib'
    with atomic_binary(model, replace=False) as stream:
        joblib.dump(classifier, stream, compress=3)
    seal = paths.output/'freeze.json'
    atomic_json(seal, {'source': sha(__file__), 'destination': sha(lock), 'inputs': receipts, 'ranker': sha(model),
                      'mpnet': parser['weight_sha'], 'read_budget': 1, 'noise': .25, 'stage': 'development',
                      'training': stats, 'ci_family': FAMILY, 'margins': MARGINS})
    print('Frozen joint ranker', {k: v for k, v in stats.items() if k != 'held_dialogues'}, flush=True)
    data = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': transfer.ranking_frames(paths, parser, ranking['dialogues'],
                                               reader.read(paths.ranking/'freeze.json')['text_sha']),
            'official': factor.previous.alias.official_frames(paths, parser, official)}
    result, pooled = {}, []
    for name, stream in data.items():
        before = reader.read(paths.destination/f'{name}.json')
        assert before['freeze'] == sha(lock)
        archived = {tuple(r['key']): r for r in before['records']}
        rows = []
        for raw in stream:
            rows.append(evaluate(raw, archived.pop(raw.key), frozen, parser, heads, classifier, stats['margin']))
            if len(rows) % 200 == 0:
                print(name, len(rows), flush=True)
        assert not archived and len(rows) == len(before['records'])
        atomic_json(paths.output/f'{name}.json', {'freeze': sha(seal), 'records': rows})
        result[name] = summarize(rows)
        if name == 'official':
            distinct = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            result['official_distinct'] = summarize([r for r in rows if r['key'][0] in distinct])
        else:
            pooled.extend(rows)
    result['archived_pooled'] = summarize(pooled)
    atomic_json(paths.output/'results.json', {'freeze': sha(seal), 'cohorts': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features',
                 'factor', 'rank', 'destination', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
