"""Train separate, same-read replacement decisions for clearing and rewriting."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_switch as switch
from .benchmark_edit_closure_copy_rank import other_queries
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize


lex, study, reader, guard, decision = switch.lex, switch.study, switch.reader, switch.guard, switch.decision
CONTROLS = switch.CONTROLS
ACTIONS = ('clear', 'rewrite')
CLEAR_COST = 3.
REWRITE_RISK = .025
ARMS = (*CONTROLS, 'rewrite_only', 'previous_closed', 'previous_ec2', 'previous_mi', 'previous_independent', 'prior_risk_closed')


def action_features(view, value, legacy, activity, requests, local):
    pair = switch.replacement(view, value, legacy, activity, requests, local)
    incumbent = pair.states[0]
    q, prefix = view.read.key, view.prefix
    anchors = [float(bool(name)) for name in incumbent]
    for slot, name in enumerate(incumbent):
        anchors.extend((*prefix.name_features(name, q), float(name == value), float(bool(name) and slot == q[0]),
                        prefix.options[slot].get(name, 0.)))
    witness = np.broadcast_to(anchors, (len(pair.candidates), len(anchors)))
    features = np.column_stack((pair.features, witness))
    is_clear = np.fromiter((not any(answer) for answer in pair.states[1:]), bool, count=len(pair.candidates))
    return pair, features, is_clear


def fit_comparisons(rows, fitted, legacy, parser):
    buffers = {kind: ([], [], []) for kind in ACTIONS}
    rng = np.random.default_rng(150240)
    for raw in rows:
        frame, activity, requests, options, _ = study.prepare(raw, *fitted, parser)
        prefix = decision.public_evidence(raw, options)
        for q in frame.case.fields:
            view = decision.decision_view(frame, q, parser['trust'], prefix)
            sampled = view.read.names[rng.integers(len(view.read.names))]
            for local in (False, True):
                for value, weight in ((frame.case.hidden[q], 1.-guard.NOISE), (sampled, guard.NOISE)):
                    pair, x, clear = action_features(view, value, legacy, activity, requests, local)
                    if not len(pair.candidates):
                        continue
                    correct = np.asarray([int(valid(v, frame.case.reference)) for v in pair.states])
                    gain = correct[1:]-correct[0]
                    for mask, kind in ((clear, 'clear'), (~clear, 'rewrite')):
                        size = int(mask.sum())
                        matrix, labels, weights = buffers[kind]
                        for label in (-1, 0, 1):
                            candidates = np.flatnonzero(mask & (gain == label))
                            if len(candidates) == 0:
                                continue
                            selected = rng.choice(candidates, min(len(candidates), switch.LIMIT_PER_OUTCOME), replace=False)
                            matrix.append(x[selected].astype(np.float32))
                            labels.append(gain[selected].astype(np.int8))
                            scale = weight * len(candidates)/(len(selected)*size*len(frame.case.fields)*2)
                            weights.append(np.full(len(selected), scale))
    return {kind: tuple(np.concatenate(block) for block in parts) for kind, parts in buffers.items()}


def fit_actions(group, parser):
    groups = [r.key[0] for r in group]
    stage = list(GroupKFold(switch.INNER_FOLDS).split(group, groups=groups))
    prepared, receipts = [], []
    for trained, held in stage:
        fitted, legacy, _, _ = switch.fit_reader([group[i] for i in trained], parser)
        output = fit_comparisons([group[i] for i in held], fitted, legacy, parser)
        prepared.append(output)
        counts = {action: {str(v): int((records[1] == v).sum()) for v in (-1, 0, 1)} for action, records in output.items()}
        receipts.append({'fit': sorted({groups[i] for i in trained}), 'held': sorted({groups[i] for i in held}), 'counts': counts})
        print('inner action pairs', counts, flush=True)
    models = {}
    for kind in ACTIONS:
        x, y, w = (np.concatenate(parts) for parts in zip(*(p[kind] for p in prepared), strict=True))
        model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=12, min_samples_leaf=35 if kind == 'clear' else 85,
                                               learning_rate=.06, l2_regularization=4., early_stopping=False,
                                               random_state=85314).fit(x, y, sample_weight=w*32.)
        if tuple(model.classes_) != (-1, 0, 1):
            raise ValueError(f'No wins or failures in {kind} action training')
        models[kind] = model
    return models, receipts


def utility(prob, kind):
    harm, _, repair = prob.T
    if kind == 'clear':
        return repair-CLEAR_COST*harm
    return np.where(harm <= REWRITE_RISK, repair-harm, -np.inf)


def replay(frame, q, trust, prefix, legacy, models, activity, requests, local):
    view = decision.decision_view(frame, q, trust, prefix)
    actual = frame.case.hidden[q]
    outcomes = (*view.read.names, actual)
    literals = {v for world in frame.case.worlds for v in world.plan if isinstance(v, str)}
    keys = [switch.observation_key(view, value, requests, literals) for value in outcomes]
    options = {k: action_features(view, v, legacy, activity, requests, local)
               for k, v in dict(zip(keys, outcomes, strict=True)).items()}
    all_features = np.concatenate([value[1] for value in options.values()])
    clear = np.concatenate([value[2] for value in options.values()])
    scores = np.full(len(all_features), -np.inf)
    for allowed, kind in ((clear, 'clear'), (~clear, 'rewrite')):
        if allowed.any():
            scores[allowed] = utility(models[kind].predict_proba(all_features[allowed]), kind)
    cuts = np.cumsum([len(value[1]) for value in options.values()])[:-1]
    picked = {}
    for (key, (pair, _, clear_only)), gain in zip(options.items(), np.split(scores, cuts), strict=True):
        picked[key] = (pair.incumbent, switch.select_plan(pair, gain, switch.MARGIN),
                       switch.select_plan(pair, np.where(clear_only, -np.inf, gain), switch.MARGIN))
    worlds = frame.case.worlds
    exact = np.asarray([[int(valid(materialize(worlds[i], q, v), frame.case.reference)) for i in picked[k]]
                        for v, k in zip(outcomes, keys, strict=True)])
    accuracy = np.column_stack(((1.-guard.NOISE)*exact[-1]+guard.NOISE*exact[:-1].mean(axis=0), exact[-1]))
    clean = tuple(worlds[i].plan for i in picked[keys[-1]])
    return accuracy.tolist(), clean


def evaluate(raw, base, prior, fitted, legacy, models, parser):
    frame, activity, requests, options, _ = study.prepare(raw, *fitted, parser)
    queries = other_queries(frame)
    fields = dict(zip(CONTROLS, (queries[k] for k in ('analytic', 'ec2', 'local_analytic', 'mi', 'analytic')), strict=True))
    if (base['reads'] != prior['reads'] or base['addresses'] != [list(q) for q in frame.case.fields]
            or any(tuple(base['reads'][m]) != q or q[1] >= raw.turn.timestamp for m, q in fields.items())):
        raise ValueError('A matched legal address changed')
    prefix = decision.public_evidence(raw, options)
    cached, scores, plans = {}, {}, {}
    for method, q in fields.items():
        local = method in ('independent', 'same_read_independent')
        key = q, local
        if key not in cached:
            cached[key] = replay(frame, q, parser['trust'], prefix, legacy, models, activity, requests, local)
        measured, clean = cached[key]
        np.testing.assert_allclose(measured[0], base['scores'][method], rtol=0., atol=1e-12)
        scores[method], plans[method] = measured[1], clean[1]
        if method == 'closed':
            scores['rewrite_only'], plans['rewrite_only'] = measured[2], clean[2]
            plans['previous_closed'] = clean[0]
    scores.update({f'previous_{m}': base['scores'][m] for m in ('closed', 'ec2', 'independent', 'mi')})
    scores['prior_risk_closed'] = prior['scores']['risk_closed']
    return {'key': raw.key, 'addresses': base['addresses'], 'reads': fields, 'reference': base['reference'],
            'active': base['active'], 'scores': scores, 'plans': plans}


def summarize(records):
    panels = {}
    for name, accept in lex.SLICES.items():
        subset = [r for r in records if accept(r['active'])]
        values = {method: np.asarray([r['scores'][method] for r in subset]) for method in ARMS}
        pairs = tuple((m, b) for m in ('closed', 'rewrite_only') for b in ARMS if m != b)
        deltas = np.column_stack([values[m]-values[b] for m, b in pairs])
        deltas[np.abs(deltas) < 1e-12] = 0.
        units, totals = reader.previous.independent_units([r['key'] for r in subset], deltas)
        bands = reader.previous.intervals(units, totals)
        changes, outcomes = {}, {}
        for method in ('closed', 'rewrite_only'):
            changed = Counter()
            for row in subset:
                before, plan = row['plans']['previous_closed'], row['plans'][method]
                if before != plan:
                    action = 'clear' if not any(plan) else 'rewrite'
                    d = int(row['scores'][method][1]-row['scores']['previous_closed'][1])
                    changed[action, d] += 1
            changes[method] = {kind: {str(d): changed[kind, d] for d in (-1, 0, 1)} for kind in ACTIONS}
            outcomes[method] = {b: band.tolist() for (m, b), band in zip(pairs, bands, strict=True) if method == m}
        panels[name] = {'frames': len(subset), 'dialogues': len(units), 'clean_actions': changes,
                        'percent': {m: (100*x.mean(axis=0)).tolist() for m, x in values.items()},
                        'paired_pp': outcomes}
    return panels


def run(paths):
    old_path, switch_path = paths.baseline/'freeze.json', paths.prior/'freeze.json'
    parent, prior = reader.read(old_path), reader.read(switch_path)
    roster = paths.split/'roster.json'
    if (prior['source'] != sha(switch.__file__) or prior['prior'] != sha(old_path)
            or parent['split'] != sha(roster) or parent['source'] != sha(lex.__file__)
            or prior['parser'] != sha(reader.PARSER)
            or prior['read_budget'] != 1 or prior['noise'] != .25):
        raise ValueError('The source reader, acquisition or switch comparison changed')
    parser = joblib.load(reader.PARSER)
    raw = list(reader.corpus(paths.split, paths.cache, 'fit', reader.read(roster), parser))
    groups = [r.key[0] for r in raw]
    folds = list(GroupKFold(guard.FOLDS).split(raw, groups=groups))
    manifest = [{'fit': sorted({groups[i] for i in t}), 'held_out': sorted({groups[i] for i in v})} for t, v in folds]
    if len(raw) != 1834 or manifest != parent['folds'] or manifest != prior['folds']:
        raise ValueError('The original dialogue partition changed')
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    files = [(paths.baseline/f'fold-{i}.json', paths.prior/f'fold-{i}.json') for i in range(1, len(folds)+1)]
    atomic_json(lock, {'source': sha(__file__), 'switch_source': sha(switch.__file__), 'baseline': sha(old_path),
                       'prior': sha(switch_path), 'source_folds': [[sha(v) for v in pair] for pair in files],
                       'parser': sha(reader.PARSER), 'split': sha(roster), 'folds': manifest,
                       'read_budget': 1, 'noise': .25, 'clear_cost': CLEAR_COST, 'rewrite_risk': REWRITE_RISK,
                       'min_gain': switch.MARGIN, 'ci_family': reader.previous.FAMILY, 'stage': 'nested_grouped_development'})
    predictions = []
    for j, ((fit, held), inputs) in enumerate(zip(folds, files, strict=True), 1):
        old, before = (reader.read(p) for p in inputs)
        if old['freeze'] != sha(old_path) or before['freeze'] != sha(switch_path):
            raise ValueError('A baseline fold is not attached to its declared run')
        baseline = {tuple(r['key']): r for r in old['records']}
        compared = {tuple(r['key']): r for r in before['records']}
        keys = {raw[i].key for i in held}
        if baseline.keys() != compared.keys() or keys != baseline.keys():
            raise ValueError('The paired assessment roster changed')
        training = [raw[i] for i in fit]
        print('fit action fold', j, len(training), flush=True)
        models, inner = fit_actions(training, parser)
        fitted, legacy, count, names = switch.fit_reader(training, parser)
        if count != old['training_pairs'] or names != old['learned_names']:
            raise ValueError('The frozen legacy incumbent could not be reconstructed')
        subset = [evaluate(raw[i], baseline[raw[i].key], compared[raw[i].key], fitted, legacy, models, parser) for i in held]
        atomic_json(paths.output/f'fold-{j}.json', {'freeze': sha(lock), 'inner': inner, 'records': subset})
        predictions.extend(subset)
        print('sealed action fold', j, len(subset), flush=True)
    panels = summarize(predictions)
    atomic_json(paths.output/'results.json', {'freeze': sha(lock), 'records': len(predictions), 'panels': panels})
    print({k: v['paired_pp']['closed']['previous_closed'] for k, v in panels.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'baseline', 'prior', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
