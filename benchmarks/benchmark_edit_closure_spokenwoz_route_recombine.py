"""Recombine public taxi endpoints after the original single historical read."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_joint_rank as previous
from . import edit_closure_spokenwoz_route_binding as binding
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import visible_prefix
from .edit_closure_replan import resolve


factor, reader, decision, guard = previous.factor, previous.reader, previous.decision, previous.guard
METHODS = previous.METHODS
SLICES = previous.previous.reserve.SLICES
CONTROLS = ('reserve', 'joint_rank', *METHODS[1:])
FAMILY = 5*len(SLICES)*len(CONTROLS)*2
MARGINS = (0., .01, .03, .05, .1, .2, 1.)


def plan_features(plan, state, facts, case, q, names_at_read):
    active = tuple(map(bool, state))
    out = [*active, sum(active), bool(state[3] and state[4]), state[3] == state[4],
           bool(facts[0] and facts[1] and facts[0].stamp == facts[1].stamp),
           bool(state[3] and state[3] in state[:3]), bool(state[4] and state[4] in state[:3])]
    for role, f in enumerate(facts, 3):
        value = state[role]
        present = bool(f)
        recent = 1./(1.+case.prefix.turn-f.stamp) if f else 0.
        membership = (f.domain is not None and value == state[f.domain]) if f else False
        out.extend((present, f.user if f else False, f.paired if f else False, recent,
                    f.domain is not None if f else False, membership, plan[role] == q,
                    case.activity[role]*bool(value), case.prefix.options[role].get(value, 0.),
                    *case.prefix.name_features(value, q), bool(value and value in names_at_read)))
    return out


def layouts(raw, case, q, trust, frozen, local, values):
    view = decision.decision_view(case.frame, q, trust, case.prefix)
    worlds = case.frame.case.worlds
    original = factor.frozen_choices(case, view, values, frozen, local)
    prefix = visible_prefix(raw.dialogue, raw.turn.timestamp)
    admitted = binding.candidates(prefix, case.prefix.options, raw.fields, raw.public, q, frozen['fitted'][0].place_names)
    named_at_read = set(raw.public[q].text_mentions)
    anchor = case.base.case.worlds[case.base.start].answer
    for value, old in zip(values, original, strict=True):
        base = worlds[old]
        admissions = admitted if value and (not named_at_read or value in named_at_read) else tuple(
            {v: f for v, f in options.items() if v != q} for options in admitted)
        menu = binding.recombine(base.plan, admissions, q, value, resolve)
        states = tuple(resolve(plan, {q: value}) for plan, _ in menu)
        assert states[0] == materialize(base, q, value)
        if local:
            keep = [sum(a != b for a, b in zip(state, anchor, strict=True)) <= 1 for state in states]
            assert keep[0]
            menu = tuple(x for x, valid in zip(menu, keep, strict=True) if valid)
            states = tuple(x for x, valid in zip(states, keep, strict=True) if valid)
        if len(menu) < 2:
            yield tuple(plan for plan, _ in menu), states, None
            continue
        x = np.asarray([plan_features(plan, state, evidence, case, q, named_at_read)
                        for (plan, evidence), state in zip(menu, states, strict=True)], dtype=float)
        yield tuple(plan for plan, _ in menu), states, x[1:]-x[0]


def select(gain, margin):
    if not len(gain):
        return 0
    best = int(np.argmax(gain))
    return best+1 if gain[best] > margin else 0


def learn(training, frozen, parser):
    rng = np.random.default_rng(291613)
    features, gains, weights, groups, blocks = [], [], [], [], []
    index = 0
    for i, raw in enumerate(training, 1):
        case = factor.setup(raw, frozen, parser)
        addresses = {(q, m in ('independent', 'same_read_independent')) for m, q in factor.address_map(case.base).items()}
        for q, local in sorted(addresses):
            names = case.frame.case.priors[q][0]
            values = raw.hidden[q], names[rng.integers(len(names))]
            for (_, states, x), mass in zip(layouts(raw, case, q, parser['trust'], frozen, local, values),
                                            (1.-guard.NOISE, guard.NOISE), strict=True):
                if x is None:
                    continue
                y = np.asarray([int(valid(v, raw.turn.reference)) for v in states])
                w = mass/len(addresses)
                features.append(x)
                gains.extend(y[1:]-y[0])
                groups.extend([raw.key[0]]*len(x))
                weights.extend([w/len(x)]*len(x))
                blocks.append((index, index+len(x), w, raw.key[0]))
                index += len(x)
        if i % 400 == 0:
            print('Prepared', i, 'original training frames', flush=True)
    matrix, gains, weights, groups = np.concatenate(features), np.asarray(gains), np.asarray(weights), np.asarray(groups)
    sizes = Counter(g for _, _, _, g in blocks)
    weights /= np.asarray([sizes[g] for g in groups])
    weights *= len(weights)/weights.sum()

    def fit(rows):
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.))
        return model.fit(matrix[rows], gains[rows], ridge__sample_weight=weights[rows])

    predicted = np.full(len(gains), np.nan)
    held_dialogues = []
    for fit_rows, held in GroupKFold(n_splits=4).split(matrix, gains, groups):
        held_dialogues.append(sorted(set(groups[held])))
        assert not set(groups[fit_rows]) & set(groups[held])
        predicted[held] = fit(fit_rows).predict(matrix[held])
    assert np.isfinite(predicted).all()
    utility = []
    for margin in MARGINS:
        total = 0.
        for a, b, mass, group in blocks:
            pick = select(predicted[a:b], margin)
            if pick:
                total += mass/sizes[group]*gains[a+pick-1]
        utility.append(float(total))
    margin = max(zip(utility, MARGINS, strict=True))[1]
    stats = {'training_frames': i, 'dialogues_with_proposals': len(sizes), 'response_menus': len(blocks),
             'proposals': len(gains), 'potential_repairs': sum(int((gains[a:b] > 0).any()) for a, b, _, _ in blocks),
             'potential_losses': sum(int((gains[a:b] < 0).any()) for a, b, _, _ in blocks),
             'held_dialogues': held_dialogues, 'margin': margin, 'oof_utility': utility}
    return fit(np.arange(len(gains))), stats


def replay(raw, case, q, trust, frozen, model, margin, local):
    values = (*case.frame.case.priors[q][0], raw.hidden[q])
    menus = list(layouts(raw, case, q, trust, frozen, local, values))
    features = [x for _, _, x in menus if x is not None]
    gains = model.predict(np.concatenate(features)) if features else np.empty(0)
    scores, saved, candidate_count = [], [], []
    offset = 0
    for plans, states, x in menus:
        size = len(x) if x is not None else 0
        pick = select(gains[offset:offset+size], margin)
        offset += size
        chosen = [plans[j] for j in (0, pick)]
        if any(any(isinstance(atom, tuple) and atom != q for atom in plan) for plan in chosen):
            raise ValueError('A route extension consumed a second address')
        hits = [int(valid(state, raw.turn.reference)) for state in states]
        scores.append([hits[0], hits[pick], max(hits)])
        saved.append(chosen)
        candidate_count.append(size+1)
    scores = np.asarray(scores)
    stats = np.column_stack(((1.-guard.NOISE)*scores[-1]+guard.NOISE*scores[:-1].mean(axis=0), scores[-1])).tolist()
    return stats, saved[-1], candidate_count[-1]


def evaluate(raw, parent, frozen, parser, model, margin):
    case = factor.setup(raw, frozen, parser)
    recorded, plans, menu_sizes, cache = {}, {}, {}, {}
    for method, q in factor.address_map(case.base).items():
        local = method in ('independent', 'same_read_independent')
        assert q in raw.fields and q[1] < raw.turn.timestamp and list(q) == parent['reads'][method]
        if (q, local) not in cache:
            cache[q, local] = replay(raw, case, q, parser['trust'], frozen, model, margin, local)
        (before, method_score, upper), selected, menu_sizes[method] = cache[q, local]
        assert np.allclose(before, parent['scores'][method]['reserve'], rtol=0., atol=1e-12)
        recorded[method] = {'reserve': before, 'joint_rank': parent['scores'][method]['exact_rank'],
                            'recombined': method_score, 'candidate_upper': upper}
        plans[method] = dict(zip(('reserve', 'recombined'), selected, strict=True))
    return {'key': raw.key, 'active': parent['active'], 'target': parent['target'], 'reads': parent['reads'],
            'scores': recorded, 'plans': plans, 'menu_sizes': menu_sizes}


def summarize(rows):
    out = {}
    for group, accept in SLICES.items():
        scored = [r for r in rows if accept(r['active'])]
        pairs = {m: {arm: np.asarray([r['scores'][m][arm] for r in scored])
                     for arm in ('reserve', 'joint_rank', 'recombined', 'candidate_upper')} for m in METHODS}
        new = pairs['closed']['recombined']
        rivals = {'reserve': pairs['closed']['reserve'], 'joint_rank': pairs['closed']['joint_rank'],
                  **{m: pairs[m]['recombined'] for m in METHODS[1:]}}
        difference = np.column_stack([new-rivals[m] for m in CONTROLS])
        difference[np.abs(difference) < 1e-12] = 0.
        n, sums = reader.previous.independent_units([r['key'] for r in scored], difference)
        bands = factor.previous.all_panel_intervals(np.column_stack((n, sums)), FAMILY)
        out[group] = {'frames': len(scored), 'dialogues': len(n),
                      'percent': {m: {k: (100*v.mean(axis=0)).tolist() for k, v in arms.items()}
                                  for m, arms in pairs.items()}, 'paired_pp': dict(zip(CONTROLS, bands, strict=True))}
    target = [r for r in rows if r['target']]
    out['target'] = {'frames': len(target), 'clean_correct': {m: sum(r['scores']['closed'][m][1] for r in target)
                     for m in ('reserve', 'joint_rank', 'recombined', 'candidate_upper')}}
    return out


def run(paths):
    reference = paths.joint/'freeze.json'
    lock = reader.read(reference)
    files = {'model': paths.prior/'model.joblib', 'split': paths.split/'roster.json',
             'ranking': paths.ranking/'roster.json', 'official': paths.official_roster}
    receipts = {name: sha(p) for name, p in files.items()}
    assert lock['source'] == sha(previous.__file__) and all(lock['inputs'][name] == h for name, h in receipts.items())
    assert lock['read_budget'] == 1 and lock['noise'] == .25 == guard.NOISE and lock['stage'] == 'development'
    parser, frozen = map(joblib.load, (reader.PARSER, files['model']))
    assert parser['weight_sha'] == lock['mpnet']
    split, ranking, official = (reader.read(files[k]) for k in ('split', 'ranking', 'official'))
    transfer = factor.previous.alias.transfer
    transfer.check_partitions({**split['cohorts'], 'ranking': ranking['dialogues']})
    keys = {(r['dialogue'], t) for r in split['cohorts']['fit'] for t in r['turns']}
    training = list(reader.corpus(paths.split, paths.cache, 'fit', split, parser))
    assert len(training) == len(keys) == 1834 and {r.key for r in training} == keys
    paths.output.mkdir()
    model, training_stats = learn(training, frozen, parser)
    checkpoint, freeze = (paths.output/name for name in ('model.joblib', 'freeze.json'))
    with atomic_binary(checkpoint, replace=False) as out:
        joblib.dump(model, out, compress=3)
    atomic_json(freeze, {'source': sha(__file__), 'binding': sha(binding.__file__), 'joint': sha(reference),
                         'inputs': receipts, 'ranker': sha(checkpoint), 'stage': 'existing_development',
                         'mpnet': lock['mpnet'], 'read_budget': 1, 'noise': guard.NOISE,
                         'training': training_stats, 'ci_family': FAMILY, 'margins': MARGINS})
    print('Frozen route recombination', {k: v for k, v in training_stats.items() if k != 'held_dialogues'}, flush=True)
    streams = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
               'ranking': transfer.ranking_frames(paths, parser, ranking['dialogues'],
                                                  reader.read(paths.ranking/'freeze.json')['text_sha']),
               'official': factor.previous.alias.official_frames(paths, parser, official)}
    panels, pooled = {}, []
    for name, stream in streams.items():
        original = reader.read(paths.joint/f'{name}.json')
        assert original['freeze'] == sha(reference)
        archived = {tuple(r['key']): r for r in original['records']}
        rows = []
        for raw in stream:
            rows.append(evaluate(raw, archived.pop(raw.key), frozen, parser, model, training_stats['margin']))
            if len(rows) % 200 == 0:
                print(name, len(rows), flush=True)
        assert not archived and len(rows) == len(original['records'])
        atomic_json(paths.output/f'{name}.json', {'freeze': sha(freeze), 'records': rows})
        panels[name] = summarize(rows)
        if name == 'official':
            ids = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            panels['official_distinct'] = summarize([r for r in rows if r['key'][0] in ids])
        else:
            pooled.extend(rows)
    panels['archived_pooled'] = summarize(pooled)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': panels})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features',
                 'joint', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
