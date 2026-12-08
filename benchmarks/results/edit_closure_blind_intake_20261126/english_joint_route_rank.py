"""Rank closed endpoint rewrites with the three venue values held fixed."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from benchmarks.edit_closure_entities import NULLS
from benchmarks.edit_closure_open_replan import materialize
from benchmarks.results.edit_closure_blind_intake_20261126 import english_pool_source_rank as source
from experiments.io import atomic_json, sha


RUN, JOIN, COMBO = source.RUN, source.JOIN, source.COMBO
DEV = source.replay.DEV
EPS = 1e-12
THRESHOLDS = (.02, .05, .10, .20)
MODES = ('retained', 'direct_text', 'joint_score', 'calibrated', 'oracle')
FEATURE_COLUMNS = (13, 14, 16, 18, 19, 20)


def slot_options(final, event, row, legal):
    atoms = final.world.plan
    values = materialize(final.world, event.field, event.response)
    display = final.render(values)
    slots = []
    for i, pool in enumerate(row.pools):
        options = {}
        incumbent = (atoms[i], values[i], display[i])
        for (atom, name), feat in zip(pool, row.features[i], strict=True):
            if isinstance(atom, tuple) and atom not in legal and atom != atoms[i]:
                continue
            value = event.response if atom == event.field and name == row.response else name
            if i < 3 and value != display[i]:
                continue
            options.setdefault((atom, value, value), tuple(float(feat[k]) for k in FEATURE_COLUMNS))
        first = options.pop(incumbent, (0.,)*len(FEATURE_COLUMNS))
        slots.append(((incumbent, first), *options.items()))
    return tuple(slots), display


def plans(slots):
    """Find a full closed plan for each legal endpoint pair with fixed venue displays."""
    for endpoints in product(*slots[3:]):
        suffix = JOIN.EMPTY
        for ((atom, raw, _), _) in endpoints:
            suffix = suffix.append(atom, raw, 0.)
            if suffix is None:
                break
        if suffix is None:
            continue
        for prefix in product(*slots[:3]):
            candidate = suffix
            for ((atom, raw, _), _) in prefix:
                candidate = candidate.append(atom, raw, 0.)
                if candidate is None:
                    break
            if candidate is not None:
                yield (*prefix, *endpoints)
                break


def route_request(prefix, messages, turn):
    text = RUN.TRANSPORT.choice.names.route.normalized_route(prefix, turn)
    stamps = RUN.ROUTE.past_tags(messages, turn)
    intent = RUN.TRANSPORT.intent.analyze(prefix, station_queries=True, require_reply=True)
    if not stamps and intent.transit is not None and not intent.explicit_taxi:
        return None
    return RUN.ROUTE.selected_route(prefix, text, RUN.ROUTE.tagged_route(prefix, turn, stamps))


def features(plan, current, original, event, request, lines, witnessed, turn):
    values = tuple(x[0][2] for x in plan)
    out, proofs = [], []
    for i in (3, 4):
        (atom, _, shown), signals = plan[i]
        stamp = atom[1] if isinstance(atom, tuple) else -1
        evidence = source.option_features(i, atom, current.world.plan[i], values, event.field,
                                          event.response, lines.get(stamp, ''), request, turn)
        old_match = (request is not None and COMBO.binding.witness.same_name(original[i], request[1][i-3]))
        changed = shown != original[i]
        out.extend((*evidence, *signals, float(changed), float(old_match), float(witnessed(shown)),
                    float(shown in NULLS), float(original[i] in NULLS)))
        consistent = ((evidence[7] or evidence[8] or evidence[9]) and evidence[11] and not evidence[12])
        edited = atom != current.world.plan[i] or changed
        proofs.append(float(consistent and not old_match and changed) if edited else 0.)
        if edited and not proofs[-1]:
            proofs[-1] = -1.
    a, b = (x[0][0] for x in plan[3:])
    out.extend((float(values[3] == values[4]), float(a == b), float(a == current.world.plan[3] and b == current.world.plan[4])))
    return tuple(out), sum(proofs) if min(proofs) >= 0. else 0.


def point(plan, truth):
    state = all(item[0][2] in gold for item, gold in zip(plan, truth.reference, strict=True))
    kinds = (JOIN.signature(p[0][0]) for p in plan[3:])
    return int(state), source.credit(kinds, truth.sources)


def evaluate_address(frame, prefix, section, messages, q, context, models, sample=None):
    public = COMBO.replay.public_plan.public_frame(frame)
    truth = frame.case
    key = truth.dialogue, truth.turn
    decoder, spans, hints, typed, matrix, _ = context
    parser, old, _, _, _, _, correction, opened, guard, _ = models.fitted
    fields = set(public.case.fields)
    paid = public.case.fields[q]
    actual = truth.hidden[paid]
    labelled = COMBO.replay.add_label(public, paid, actual)
    update = JOIN.OpenUpdate(JOIN.StateCorrection(labelled, paid, parser, old, decoder, JOIN.SUPPORT,
                                                  section == 'metadata'), correction, spans, hints)
    joined = JOIN.record(labelled, update, opened, guard, paid, matrix[q], typed, spans, section)
    options = {value: row for row in joined.scenarios for value in RUN.response_values(row)}
    view = RUN.RAW.bundle(joined, (-1, -1), prefix, {'fields': public.case.fields, 'controls': {'frozen': q}}, models.route)
    lines = {t: RUN.TRANSPORT.old.canonical(s) for t, _, s in prefix}

    @lru_cache(maxsize=None)
    def witnessed(name):
        return name not in NULLS and any(COMBO.binding.witness.route.names.mentions(line, name) for line in lines.values())

    pair = COMBO.binding.evidence(prefix, public.case.fields, lines, models.route[0])
    _, offers = COMBO.binding.route.proven_venues(prefix, public.case.fields, lines, models.route[0]) if pair is not None else ({}, {})
    direction = route_request(prefix, messages, key[1])
    vocab = set(public.case.priors[paid][0])
    weights = {y: .25*(y in vocab)/len(vocab)+.75*(y == actual) for y in vocab | {actual}}
    if sample is not None:
        weights = {actual: .75, sample: .25} if sample != actual else {actual: 1.}
    base_points, groups, seen = np.zeros(2), {}, set()
    for event, predictions in RUN.route_worlds(view, key, paid, messages, models):
        for value in RUN.response_values(event):
            if value not in weights:
                continue
            if value in seen:
                raise ValueError('Duplicate output for a simulated one-read response')
            seen.add(value)
            observed = replace(event, response=value)
            anchor = predictions['candidate']
            if pair is not None:
                proposal = COMBO.binding.apply(observed, anchor, pair, lines, same_values=True, offers=offers)
                anchor = COMBO.preserve_sources(observed, anchor, proposal, fields)
            pools, display = slot_options(anchor, observed, options[value], fields)
            start = tuple(p[0] for p in pools)
            first, _ = features(start, anchor, display, observed, direction, lines, witnessed, key[1])
            baseline = np.asarray(point(start, truth))
            base_points += weights[value]*baseline
            proposals = []
            for plan in plans(pools):
                if plan == start:
                    continue
                f, supported = features(plan, anchor, display, observed, direction, lines, witnessed, key[1])
                delta = tuple(int(x) for x in (np.asarray(point(plan, truth))-baseline))
                proposals.append((tuple(a-b for a, b in zip(f, first, strict=True)), delta, supported))
            if proposals:
                circuit = tuple(dict.fromkeys(proposals))
                groups[circuit] = groups.get(circuit, 0.)+weights[value]
    if seen != set(weights):
        raise ValueError(f'Incomplete read law at {key}/{paid}')
    return {'key': key, 'read': paid, 'endpoints': sum(s >= 0 for s in truth.sources), 'baseline': base_points.tolist(),
            'groups': [{'options': k, 'weight': w} for k, w in groups.items()]}


def fit(rows):
    x, y, w = [], [], []
    for row in rows:
        for g in row['groups']:
            for features, delta, _ in g['options']:
                x.append(features)
                y.append(delta)
                w.append(g['weight']/len(g['options']))
    if not x:
        return None
    matrix = np.asarray(x)
    scale = np.maximum(np.sqrt(np.average(matrix**2, axis=0, weights=w)), .05)
    model = Ridge(alpha=4., fit_intercept=False).fit(matrix/scale, np.asarray(y), sample_weight=w)
    return {'weights': (model.coef_/scale).tolist(), 'opportunities': len(x)}


def select(g, model, mode, margin=0.):
    matrix, delta, proof = zip(*g['options'], strict=True)
    if mode == 'direct_text':
        best = int(np.argmax(proof))
        return best if proof[best] > 0 else None
    if mode == 'oracle':
        allowed = [i for i, p in enumerate(delta) if p[0] >= 0 and p[1] >= 0 and any(p)]
        return max(allowed, key=lambda i: delta[i]) if allowed else None
    if model is None:
        return None
    expected = np.asarray(matrix)@np.asarray(model['weights']).T
    score = np.where((expected >= -EPS).all(axis=1), expected.sum(axis=1), -np.inf)
    i = int(score.argmax())
    return i if score[i] > margin+EPS else None


def differences(rows, model, mode, margin=0.):
    delta, harms = np.zeros((len(rows), 2)), np.zeros((len(rows), 2))
    for i, r in enumerate(rows):
        for g in r['groups']:
            idx = select(g, model, mode, margin)
            if idx is not None:
                result = np.asarray(g['options'][idx][1])
                delta[i] += g['weight']*result
                harms[i] += g['weight']*(result < 0.)
    return delta, harms


def calibrate(rows):
    blocks = {v: np.zeros((len(rows), 4)) for v in THRESHOLDS}
    for train, held in GroupKFold(n_splits=5).split(rows, groups=[r['key'][0] for r in rows]):
        model = fit([rows[i] for i in train])
        kept = [rows[i] for i in held]
        for margin in THRESHOLDS:
            blocks[margin][held] = np.column_stack(differences(kept, model, 'joint_score', margin))
    totals = {v: x.sum(axis=0).tolist() for v, x in blocks.items()}
    passing = [v for v, row in totals.items() if all(p >= -EPS for p in row[:2]) and sum(row[:2]) > EPS
               and max(row[2:]) < EPS]
    best = max(passing, key=lambda v: (sum(totals[v][:2]), v)) if passing else None
    print('grouped training gains and regressions', totals, 'selected', best, flush=True)
    return {'model': fit(rows), 'training_deltas': {str(k): v for k, v in totals.items()}, 'margin': best}


def summarize(rows, freeze):
    model, margin = freeze['model'], freeze['margin']
    zero = np.zeros((len(rows), 2))
    outcomes = [differences(rows, model, m) for m in ('direct_text', 'joint_score')]
    outcomes.append(differences(rows, model, 'joint_score', margin) if margin is not None else (zero, zero))
    outcomes.append(differences(rows, model, 'oracle'))
    deltas = np.stack([x[0] for x in outcomes], axis=1)
    deltas[abs(deltas) < EPS] = 0.
    bounds = source.intervals(rows, deltas, 2*(len(MODES)-1)*2).transpose(1, 2, 0)
    base = np.asarray([row['baseline'] for row in rows]).sum(axis=0)
    denom = [len(rows), sum(r['endpoints'] for r in rows)]
    points = np.vstack((base, base+deltas.sum(axis=0)))*100./denom
    return {'points': dict(zip(MODES, points.tolist(), strict=True)),
            'change_pp': dict(zip(MODES[1:], bounds.tolist(), strict=True)),
            'harm_mass': dict(zip(MODES[1:], [x[1].sum(axis=0).tolist() for x in outcomes], strict=True)), 'records': rows}


def run(paths):
    for name, rel in {'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
                      'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
                      'training': 'edit_closure_venue_crossfit_20261124/development.json',
                      'joint': 'edit_closure_joint_venues_20261125/development.json'}.items():
        setattr(paths, name, RUN.BASE/rel)
    models = COMBO.replay.load(paths)
    parser, _, _, frozen, reader = models.fitted[:5]
    prepared = joblib.load(paths.reference)
    reads = {r['key']: r['fields'][r['controls']['frozen']] for r in prepared['rows']['train']}
    paths.output.mkdir()
    rng = np.random.default_rng(source.SEED)
    training = []
    for _, section, raw, frames in JOIN.old.partitions(paths, 'train', parser, frozen, reader['vectorizer']):
        dialogues = {d['dialogue_id']: d for d in raw}
        for i, frame in enumerate(frames, 1):
            case = frame.case
            key = case.dialogue, case.turn
            prefix = JOIN.visible_prefix(dialogues[key[0]], key[1])
            context = COMBO.context(COMBO.replay.public_plan.public_frame(frame), prefix, section, models)
            q = context[-1]['frozen']
            if case.fields[q] != reads.pop(key):
                raise ValueError('The frozen training address changed')
            words = case.priors[case.fields[q]][0]
            observed = words[int(rng.integers(len(words)))]
            training.append(evaluate_address(frame, prefix, section, (), q, context, models, observed))
            if i % 200 == 0 or i == len(frames):
                print('training frames', i, '/', len(frames), flush=True)
    if len(training) != 1834 or reads:
        raise ValueError('The original training roster changed')
    training_path = paths.output/'training.json'
    atomic_json(training_path, {'source': sha(__file__), 'seed': source.SEED, 'records': training})
    chosen = calibrate(training)
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'training': sha(training_path), 'development_input': sha(DEV),
                       'previous_policy': sha(COMBO.__file__), 'read_budget': 1, 'model': chosen})
    prior = RUN.intake.read(DEV)
    raw_release = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, frozen, reader['vectorizer']):
        dialogues = {d['dialogue_id']: d for d in raw}
        expected = {tuple(r['key']): r for r in prior['groups'][section]['records']}
        rows = []
        for i, frame in enumerate(frames, 1):
            key = frame.case.dialogue, frame.case.turn
            old = expected.pop(key)
            prefix = JOIN.visible_prefix(dialogues[key[0]], key[1])
            messages = raw_release[key[0].split(':', 1)[1]]['messages'][:key[1]] if section == 'metadata' else ()
            context = COMBO.context(COMBO.replay.public_plan.public_frame(frame), prefix, section, models)
            assert [list(q) for q in frame.case.fields] == old['legal']
            row = evaluate_address(frame, prefix, section, messages, old['choices']['guarded_copy'], context, models)
            np.testing.assert_allclose(row['baseline'], old['expected']['guarded_copy_bound'], atol=EPS, rtol=0.)
            rows.append(row)
            if i % 50 == 0 or i == len(frames):
                print(section, i, '/', len(frames), flush=True)
        if expected:
            raise ValueError('The original development roster changed')
        groups[section] = summarize(rows, chosen)
        print(section, groups[section]['points'], flush=True)
    atomic_json(paths.output/'development.json', {'stage': 'development_same_address', 'freeze': sha(lock), 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
