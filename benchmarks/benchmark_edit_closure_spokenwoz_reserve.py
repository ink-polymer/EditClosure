"""Reserve visible joint plans at a frozen single-read address."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_route_alias as alias
from .edit_closure_entities import canonical
from .edit_closure_entity_belief import World, valid
from .edit_closure_open_replan import materialize, opening
from .edit_closure_open_spans import visible_prefix
from .edit_closure_replan import resolve


reader, transfer, guard = alias.reader, alias.transfer, alias.guard
study, decision, actions, switch = alias.retention.study, alias.decision, alias.actions, alias.switch
METHODS = alias.METHODS
SLICES = actions.lex.SLICES
NAME_LIMIT = 12
PLAN_LIMIT = 6
OPEN_LIMIT = 30
FAMILY = 5*len(SLICES)*(len(METHODS)+2)*2


def k_best(groups, limit):
    """The best prefixes suffice for a Cartesian product with nonnegative weights."""
    best = [((), 1.)]
    for group in groups:
        combined = [(prefix+(value,), mass*weight) for prefix, mass in best for value, weight in group]
        best = sorted(combined, key=lambda pair: -pair[1])[:limit]
    return best


def widened_choices(names, scores, narrow):
    result = []
    for weights, current in zip(scores, narrow, strict=True):
        ordered = [int(i) for i in np.argsort(-weights, kind='stable') if names[i]][:NAME_LIMIT]
        best = float(weights[ordered[0]]) if ordered else 1.
        scale = max(current.values(), default=1.) / max(best, 1e-12)
        broadened = {name: float(weight) for name, weight in current.items()}
        for i in ordered:
            broadened.setdefault(names[i], float(weights[i])*scale)
        total = sum(broadened.values())
        result.append({v: w/total for v, w in broadened.items()})
    return tuple(result)


def reserve_candidates(worlds, fields, choices, masks, requests, prefix):
    pool = {w.plan: w for w in worlds}
    tag = ((None, 1.),)
    # Consider every feasible activity mask. Keep a few plans per mask and a
    # representative for each offered endpoint, even with a lower joint mass.
    fixed = {}
    for enabled, mass in zip(study.MASKS, masks, strict=True):
        groups = [tuple(slot.items()) if active else tag for slot, active in zip(choices, enabled, strict=True)]
        if not all(groups):
            continue
        for plan, weight in k_best(groups, PLAN_LIMIT):
            fixed[plan] = float(mass*weight)
        best = tuple(max(g, key=lambda item: item[1])[0] for g in groups)
        for slot in (3, 4):
            if not enabled[slot]:
                continue
            same = float(mass*np.prod([choices[i][v] for i, v in enumerate(best) if v and i != slot]))
            for value, weight in groups[slot]:
                plan = best[:slot]+(value,)+best[slot+1:]
                fixed[plan] = same*weight
    for plan, mass in fixed.items():
        pool.setdefault(plan, World(resolve(plan, {}), (), plan, max(mass, 1e-15)))
    text = {when: ' '+canonical(line)+' ' for when, _, line in prefix}
    for field in fields:
        source, when = field
        consumers = {source: .22}
        for i, request in enumerate(requests, 3):
            strength = max((w for v, w in choices[i].items() if ' '+v+' ' in text[when]), default=0.)
            if request and request.domain == source and when < request.when:
                strength = max(strength, .65)
            if strength:
                consumers[i] = .62*strength
        offered = {}
        keys = tuple(consumers)
        for flag in range(1, 1 << len(keys)):
            bound = {i for j, i in enumerate(keys) if flag & (1 << j)}
            strength = float(np.prod([consumers[i] for i in bound]))
            for plan in fixed:
                revised = tuple(field if i in bound else v for i, v in enumerate(plan))
                active = sum(int(bit) for bit, v in zip(study.BITS, revised, strict=True) if v is not None)
                weight = float(masks[active]*strength*np.prod([choices[i][v] for i, v in enumerate(plan)
                                                               if v and i not in bound]))
                offered[revised] = weight
        assignment = ((field, (reader.OPEN, field)),)
        for plan, weight in sorted(offered.items(), key=lambda item: -item[1])[:OPEN_LIMIT]:
            pool.setdefault(plan, World(resolve(plan, dict(assignment)), assignment, plan, max(weight, 1e-15)))
    return tuple(pool.values())


def expand(raw, frame, activity, requests, narrow, fitted):
    extractor, heads, joint = fitted
    prefix = visible_prefix(raw.dialogue, raw.turn.timestamp)
    names, features = extractor.features(prefix)
    matrix = heads['scaler'].transform(reader.feature_reader(raw, prefix)[None])
    marginal = np.asarray([h.predict_proba(matrix)[0, 1] for h in heads['activity']])
    masks = study.mask_mass(marginal, matrix, joint)
    choices = widened_choices(names, [h.predict_proba(features)[:, 1] for h in heads['ranks']], narrow)
    worlds = reserve_candidates(frame.case.worlds, raw.fields, choices, masks, requests, prefix)
    options = [{None: 1.-p, **{v: p*w for v, w in slot.items()}} for p, slot in zip(activity, choices, strict=True)]
    old_count = len(frame.case.worlds)
    details = np.vstack((frame.case.features,
                         np.asarray([guard.paid.plan_features(w, activity, options) for w in worlds[old_count:]])
                         .reshape(-1, frame.case.features.shape[1])))
    case = replace(frame.case, worlds=worlds, features=details)
    # Old decisions and the read-free anchor are frozen. The new suffix has
    # no named assignment that could alter the observation partition.
    priors = reader.ProposalPrior().world_probabilities(case)
    return replace(frame, case=case, prior=priors), options, choices


def replay(frame, q, trust, prefix, model, activity, requests, local):
    view = decision.decision_view(frame, q, trust, prefix)
    worlds = frame.case.worlds
    labels = frame.case.reference
    values = (*view.read.names, frame.case.hidden[q])
    literals = {v for w in worlds for v in w.plan if isinstance(v, str)}
    keys = [switch.observation_key(view, v, requests, literals) for v in values]
    actions_by_key = {key: actions.action_features(view, v, model['legacy'], activity, requests, local)
                      for key, v in dict(zip(keys, values, strict=True)).items()}
    features = np.concatenate([x for _, x, _ in actions_by_key.values()])
    clear = np.concatenate([mask for _, _, mask in actions_by_key.values()])
    gains = np.full(len(features), -np.inf)
    for mask, kind in ((clear, 'clear'), (~clear, 'rewrite')):
        if mask.any():
            gains[mask] = actions.utility(model['heads'][kind].predict_proba(features[mask]), kind)
    cuts = np.cumsum([len(x) for _, x, _ in actions_by_key.values()])[:-1]
    selected = {key: switch.select_plan(pair, point, switch.MARGIN)
                for (key, (pair, _, _)), point in zip(actions_by_key.items(), np.split(gains, cuts), strict=True)}
    anchor = worlds[frame.start].answer
    exact, plans = [], []
    for value, key in zip(values, keys, strict=True):
        world = worlds[selected[key]]
        state = materialize(world, q, value)
        if opening(world) not in (None, q) or (local and sum(a != b for a, b in zip(state, anchor, strict=True)) > 1):
            raise ValueError('A candidate exceeded the original field or local edit scope')
        exact.append(int(valid(state, labels)))
        plans.append(world.plan)
    return ((1.-guard.NOISE)*exact[-1]+guard.NOISE*np.mean(exact[:-1]), exact[-1]), plans[-1]


def upper(frame, q):
    case = frame.case
    wins = set()
    for world in case.worlds:
        pending = opening(world)
        if pending is None and valid(world.answer, case.reference):
            return 1., 1
        if pending != q:
            continue
        literal_ok = all(atom == q or (atom or '') in values for atom, values in zip(world.plan, case.reference, strict=True))
        if literal_ok:
            wins.update(set.intersection(*(set(values) for atom, values in zip(world.plan, case.reference, strict=True) if atom == q)))
    clean = int(case.hidden[q] in wins)
    vocabulary = case.priors[q][0]
    return (1.-guard.NOISE)*clean+guard.NOISE*sum(v in wins for v in vocabulary)/len(vocabulary), clean


def evaluate(raw, old, model, parser):
    base, activity, requests, choices, names = study.prepare(raw, *model['fitted'], parser)
    new, options, wide = expand(raw, base, activity, requests, choices, model['fitted'])
    reference = base.case.reference
    if old['fields'] != [list(q) for q in raw.fields] or old['reference'] != [sorted(v) for v in reference]:
        raise ValueError('The archived read frame changed')
    query = {name: tuple(old['reads'][name]) for name in METHODS}
    current = alias.other_queries(base)
    if tuple(query.values()) != tuple(current[k] for k in ('analytic', 'ec2', 'local_analytic', 'mi', 'analytic')):
        raise ValueError('A replayed selector no longer matches the original')
    prefix = decision.public_evidence(raw, options)
    scores, plans, cached = {}, {}, {}
    for method in METHODS:
        q = query[method]
        local = method in ('independent', 'same_read_independent')
        if q not in raw.fields or q[1] >= raw.turn.timestamp:
            raise ValueError('Fixed address is not causal')
        if (q, local) not in cached:
            cached[q, local] = replay(new, q, parser['trust'], prefix, model, activity, requests, local)
        scores[method], plans[method] = cached[q, local]
    q = query['closed']
    ceilings = {label: upper(frame, q) for label, frame in (('base', base), ('reserve', new))}
    if scores['closed'][0] > ceilings['reserve'][0]+1e-12 or old['scores']['closed']['base'][0] > ceilings['base'][0]+1e-12:
        raise ValueError('The single-read policy exceeded its candidate envelope')
    text = [' '+canonical(t)+' ' for _, _, t in visible_prefix(raw.dialogue, raw.turn.timestamp)]
    slot = reference[4]
    needed = '' not in slot and not old['literal_support'][1] and any(' '+name+' ' in line for name in slot for line in text)
    layer = None
    if needed:
        layer = {'extracted': bool(slot.intersection(names)), 'shortlisted': bool(slot.intersection(choices[4])),
                 'wide': bool(slot.intersection(wide[4])),
                 'plan_reserve': any(isinstance(w.plan[4], str) and w.plan[4] in slot for w in new.case.worlds)}
    return {'key': raw.key, 'active': old['active'], 'reads': query, 'scores': scores, 'plans': plans,
            'base': {name: old['scores'][name]['base'] for name in METHODS}, 'ceiling': ceilings, 'target_layer': layer,
            'n_plan': (len(base.case.worlds), len(new.case.worlds))}


def intervals(counts, totals):
    rng = np.random.default_rng(19532)
    draws = np.empty((500_000, totals.shape[1]))
    for start in range(0, len(draws), 2000):
        selected = rng.integers(len(counts), size=(2000, len(counts)))
        w = np.zeros((len(selected), len(counts)))
        np.add.at(w, (np.arange(len(selected))[:, None], selected), 1)
        draws[start:start+len(w)] = (w @ totals)/(w @ counts)[:, None]
    low, high = np.quantile(draws, (.025/FAMILY, 1.-.025/FAMILY), axis=0)
    return (100*np.stack((totals.sum(axis=0)/counts.sum(), low, high), axis=1)).reshape(-1, 2, 3).tolist()


def summarize(rows):
    output = {}
    for label, accept in SLICES.items():
        cohort = [r for r in rows if accept(r['active'])]
        scores = {m: np.asarray([r['scores'][m] for r in cohort]) for m in METHODS}
        baselines = {m: np.asarray([r['base'][m] for r in cohort]) for m in METHODS}
        ceiling = {k: np.asarray([r['ceiling'][k] for r in cohort]) for k in ('base', 'reserve')}
        contrasts = {'closed/base': scores['closed']-baselines['closed'],
                     **{f'closed/{m}': scores['closed']-scores[m] for m in METHODS[1:]},
                     'ceiling/base': ceiling['reserve']-ceiling['base'], 'ceiling/actual': ceiling['reserve']-scores['closed']}
        delta = np.column_stack(tuple(contrasts.values()))
        delta[np.abs(delta) < 1e-12] = 0.
        counts, totals = reader.previous.independent_units([r['key'] for r in cohort], delta)
        bands = intervals(counts, totals)
        percent = lambda values: {k: (100*v.mean(axis=0)).tolist() for k, v in values.items()}
        output[label] = {'frames': len(cohort), 'dialogues': len(counts), 'scores': percent(scores),
                         'base': percent(baselines), 'ceiling': percent(ceiling),
                         'paired_pp': dict(zip(contrasts, bands, strict=True))}
    layers = [r['target_layer'] for r in rows if r['target_layer'] is not None]
    output['target'] = {'frames': len(layers), 'dialogues': len({r['key'][0] for r in rows if r['target_layer'] is not None}),
                        **{k: sum(r[k] for r in layers) for k in ('extracted', 'shortlisted', 'wide', 'plan_reserve')},
                        'mean_plan_count': np.mean([r['n_plan'] for r in rows], axis=0).tolist()}
    return output


def run(paths):
    model_file = paths.prior/'model.joblib'
    before = reader.read(paths.alias/'freeze.json')
    locked = {'source': sha(alias.__file__), 'model': sha(model_file), 'prior': sha(paths.prior/'freeze.json'),
              'split': sha(paths.split/'roster.json'), 'ranking': sha(paths.ranking/'roster.json'),
              'official': sha(paths.official_roster), 'read_budget': 1, 'noise': .25}
    if any(before[k] != v for k, v in locked.items()):
        raise ValueError('Model, roster or response protocol differed from the original replay')
    parser, model = joblib.load(reader.PARSER), joblib.load(model_file)
    if before['mpnet'] != parser['weight_sha'] or reader.read(paths.prior/'freeze.json')['parser'] != sha(reader.PARSER):
        raise ValueError('The frozen MPNet or read priors changed')
    split, rank, official = (reader.read(p) for p in (paths.split/'roster.json', paths.ranking/'roster.json', paths.official_roster))
    roster = {**split['cohorts'], 'ranking': rank['dialogues']}
    transfer.check_partitions(roster)
    paths.output.mkdir()
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {**locked, 'source': sha(__file__), 'baseline_code': locked['source'], 'baseline': sha(paths.alias/'freeze.json'),
                         'mpnet': parser['weight_sha'], 'stage': 'grouped_development', 'ci_family': FAMILY,
                         'name_limit': NAME_LIMIT, 'plan_limit': PLAN_LIMIT, 'open_limit': OPEN_LIMIT})
    data = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': transfer.ranking_frames(paths, parser, rank['dialogues'], reader.read(paths.ranking/'freeze.json')['text_sha']),
            'official': alias.official_frames(paths, parser, official)}
    results, pooled = {}, []
    for name, frames in data.items():
        past = reader.read(paths.alias/f'{name}.json')
        if past['freeze'] != sha(paths.alias/'freeze.json'):
            raise ValueError('A baseline report does not match the archived decoder')
        archived = {tuple(r['key']): r for r in past['records']}
        rows = []
        for raw in frames:
            rows.append(evaluate(raw, archived.pop(raw.key), model, parser))
            if len(rows) % 200 == 0:
                print(name, len(rows), flush=True)
        if archived or len(rows) != len(past['records']):
            raise ValueError('A cohort did not reproduce the original frames')
        atomic_json(paths.output/f'{name}.json', {'freeze': sha(freeze), 'records': rows})
        results[name] = summarize(rows)
        if name == 'official':
            distinct = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            results['official_distinct'] = summarize([r for r in rows if r['key'][0] in distinct])
        else:
            pooled.extend(rows)
        print(name, results[name]['target'], flush=True)
    results['archived_pooled'] = summarize(pooled)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features', 'alias', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
