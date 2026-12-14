"""Fit a post-read provenance ranker on the original English binding pools."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from benchmarks.edit_closure_entities import NULLS
from benchmarks.edit_closure_postread_source import rebind
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_pair_historical as replay
from benchmarks.replays.edit_closure_directed_endpoints_20261124.verify import intervals
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha


RUN, JOIN, COMBO = replay.RUN, replay.JOIN, replay.combo
HERE = artifact_path(__file__).parent
EPS = 1e-12
MODES = ('retain', 'text_rank', 'source_rank', 'source_rank_calibrated', 'oracle_sources')
MARGINS = (.05, .15, .30, .50)
SEED = 61845


def option_features(role, address, original, state, field, response, line, request, stamp):
    kind, older = address if isinstance(address, tuple) else (-1, -1)
    target = state[role]
    other = state[7-role]
    named = COMBO.binding.witness.route.names.mentions
    direction = request is not None and COMBO.binding.witness.same_name(target, request[1][role-3])
    other_direction = request is not None and COMBO.binding.witness.same_name(target, request[1][4-role])
    return [float(x) for x in (
        role == 3, kind == -1, kind == 0, kind == 1, kind == 2, address == original,
        address == field, address == field and response == target, kind >= 0 and state[kind] == target,
        target not in NULLS and named(line, target), other not in NULLS and named(line, other), direction, other_direction,
        direction and older <= request[0], 1./(1.+stamp-older) if kind >= 0 else 0.,
    )]


def pool_options(event, plan, scenario, fields, lines, direction, turn):
    """Keep the frozen displayed state and join only provenance-compatible changes."""
    state = COMBO.binding.observe(plan, event)
    start = plan.world.plan
    options = []
    for role in (3, 4):
        original = start[role]
        by_address = {original: option_features(role, original, original, state, event.field, event.response,
                                               lines.get(original[1], '') if isinstance(original, tuple) else '',
                                               direction, turn)}
        if state[role] not in NULLS:
            for address, name in sorted(scenario.pools[role], key=lambda x: str(x[0])):
                effective = event.response if address == event.field and name == scenario.response else name
                if address not in fields or address in by_address or not COMBO.binding.witness.same_name(effective, state[role]):
                    continue
                line = lines[address[1]]
                features = option_features(role, address, original, state, event.field, event.response, line, direction, turn)
                if not any(features[i] for i in (7, 8, 9)):
                    continue
                by_address[address] = features
        options.append(by_address)
    feats, feasible = [list(x.values()) for x in options], []
    keys = [list(x) for x in options]
    for a, b in product(*(range(len(k)) for k in keys)):
        desired = keys[0][a], keys[1][b]
        for order in ((0, 1), (1, 0)):
            trial = plan
            for i in order:
                if desired[i] != start[3+i]:
                    trial = rebind(event, trial, 3+i, desired[i])
                    if trial is None:
                        break
            if trial is not None and trial.world.plan[3:] == desired and COMBO.binding.observe(trial, event) == state:
                feasible.append(((a, b), [JOIN.signature(x) for x in desired]))
                break
    if not feasible or feasible[0][0] != (0, 0):
        raise ValueError('The frozen closed result must be feasible')
    return feats, feasible


def evaluate_address(public, gold, key, q, prefix, section, messages, models, context, draws=None):
    decoder, spans, hints, typed, matrix, _ = context
    parser, old, _, _, _, _, correction, opened, guard, _ = models.fitted
    fields = public.case.fields
    paid = fields[q]
    labelled = COMBO.replay.add_label(public, paid, gold.case.hidden[paid])
    update = JOIN.OpenUpdate(JOIN.StateCorrection(labelled, paid, parser, old, decoder, JOIN.SUPPORT,
                                                  section == 'metadata'), correction, spans, hints)
    candidates = JOIN.record(labelled, update, opened, guard, paid, matrix[q], typed, spans, section)
    pool_by_response = {v: s for s in candidates.scenarios for v in RUN.response_values(s)}
    view = RUN.RAW.bundle(candidates, (-1, -1), prefix, {'fields': fields, 'controls': {'frozen': q}}, models.route)
    lines = {t: RUN.TRANSPORT.old.canonical(s) for t, _, s in prefix}
    pair = COMBO.binding.evidence(prefix, fields, lines, models.route[0])
    _, offers = COMBO.binding.route.proven_venues(prefix, fields, lines, models.route[0]) if pair is not None else ({}, {})
    text = RUN.TRANSPORT.choice.names.route.normalized_route(prefix, key[1])
    stamps = RUN.ROUTE.past_tags(messages, key[1])
    direction = RUN.ROUTE.selected_route(prefix, text, RUN.ROUTE.tagged_route(prefix, key[1], stamps))
    alphabet = tuple(public.case.priors[paid][0])
    alpha = set(alphabet)
    actual = gold.case.hidden[paid]
    weights = ({v: .25*int(v in alpha)/len(alphabet)+.75*int(v == actual) for v in alpha | {actual}}
               if draws is None else draws)
    baseline_points = np.zeros(2)
    seen, groups = set(), {}
    for event, plans in RUN.route_worlds(view, key, paid, messages, models):
        for value in RUN.response_values(event):
            if value not in weights:
                continue
            if value in seen:
                raise ValueError('A response was enumerated twice')
            seen.add(value)
            observed = replace(event, response=value)
            start = plans['candidate']
            if pair is not None:
                proposal = COMBO.binding.apply(observed, start, pair, lines, same_values=True, offers=offers)
                start = COMBO.preserve_sources(observed, start, proposal, fields)
            feats, feasible = pool_options(observed, start, pool_by_response[value], fields, lines, direction, key[1])
            displayed = COMBO.binding.observe(start, observed)
            source = RUN.ROUTE.public.source_signature(start.world)
            expected = gold.case.sources
            correct = int(all(v in tag for v, tag in zip(displayed, gold.case.reference, strict=True)))
            baseline_points += weights[value]*np.array([correct, sum(a >= 0 and a == b for a, b in zip(expected, source, strict=True))])
            if len(feasible) == 1:
                continue
            group = (tuple(tuple(tuple(z) for z in rows) for rows in feats),
                     tuple((tuple(i), tuple(k)) for i, k in feasible))
            groups[group] = groups.get(group, 0.)+weights[value]
    if seen != set(weights):
        raise ValueError(f'Incomplete response law at {key}/{paid}')
    records = [{'features': f, 'feasible': p, 'mass': w} for (f, p), w in groups.items()]
    return {'key': key, 'read': paid, 'endpoints': sum(s >= 0 for s in gold.case.sources), 'sources': gold.case.sources,
            'expected': baseline_points.tolist(), 'opportunities': records}


def collect(paths, development):
    for key, rel in {'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
                     'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
                     'training': 'edit_closure_venue_crossfit_20261124/development.json',
                     'joint': 'edit_closure_joint_venues_20261125/development.json'}.items():
        setattr(paths, key, RUN.BASE/rel)
    models = COMBO.replay.load(paths)
    parser, _, _, frozen, reader = models.fitted[:5]
    paths.output.mkdir()
    rng = np.random.default_rng(SEED)
    training_rows = []
    for _, section, raw, frames in JOIN.old.partitions(paths, 'train', parser, frozen, reader['vectorizer']):
        names = {d['dialogue_id']: d for d in raw}
        for i, frame in enumerate(frames, 1):
            d, t = frame.case.dialogue, frame.case.turn
            prefix = JOIN.visible_prefix(names[d], t)
            public = COMBO.replay.public_plan.public_frame(frame)
            context = COMBO.context(public, prefix, section, models)
            chosen = context[-1]['frozen']
            paid = frame.case.fields[chosen]
            names_at_field = frame.case.priors[paid][0]
            replacement = names_at_field[int(rng.integers(len(names_at_field)))]
            actual = frame.case.hidden[paid]
            draws = {actual: .75, replacement: .25} if replacement != actual else {actual: 1.}
            training_rows.append(evaluate_address(public, frame, (d, t), chosen, prefix, section, (), models, context, draws))
            if i % 200 == 0 or i == len(frames):
                print('training frames', i, '/', len(frames), flush=True)
    if len(training_rows) != 1834 or len({r['key'] for r in training_rows}) != 1834:
        raise ValueError('The original supervised frame count changed')
    atomic_json(paths.output/'training.json', {'source': sha(__file__), 'seed': SEED, 'records': training_rows})
    calibration = fit_models(training_rows)
    atomic_json(paths.output/'freeze.json', {'source': sha(__file__), 'training': sha(paths.output/'training.json'),
                    'parent': sha(development), 'models': calibration, 'baseline': sha(COMBO.__file__), 'read_budget': 1})
    validate(paths, models, development, calibration)


def credit(signatures, labels):
    return sum(x >= 0 and x == y for x, y in zip(labels, signatures, strict=True))


def fit_head(rows):
    x, outcome, weight = [], [], []
    for row in rows:
        labels = row['sources']
        for record in row['opportunities']:
            for role in range(2):
                ids = sorted({k[0][role]: k[1][role] for k in record['feasible']}.items())
                if len(ids) <= 1:
                    continue
                for i, signature in ids:
                    x.append(record['features'][role][i])
                    outcome.append(signature == labels[role])
                    weight.append(record['mass']/len(ids))
    if len(set(outcome)) < 2:
        return None
    clf = LogisticRegression(C=2., max_iter=1000).fit(x, outcome, sample_weight=weight)
    return {'coef': clf.coef_[0].tolist(), 'bias': float(clf.intercept_[0]), 'alternatives': len(outcome)}


def choice(record, head, margin, mode):
    plan = record['feasible'][0]
    best = 0.
    for index, kinds in record['feasible'][1:]:
        diffs = [0., 0.]
        for j, i in enumerate(index):
            if i == 0:
                continue
            a, b = (np.asarray(record['features'][j][k]) for k in (i, 0))
            if mode == 'text_rank':
                diffs[j] = float(b[1] and a[9] and (a[7] or a[8] or a[11]))
            elif head is not None:
                score = np.clip(np.asarray([a, b])@np.asarray(head['coef'])+head['bias'], -40., 40.)
                new, old = 1./(1.+np.exp(-score))
                diffs[j] = new-old-margin
            if diffs[j] <= EPS:
                break
        else:
            gain = sum(diffs)
            if gain > best+EPS:
                best, plan = gain, (index, kinds)
    return plan[1]


def changes(rows, mode, head=None, margin=0.):
    effect = []
    for row in rows:
        delta = np.zeros(2)
        for record in row['opportunities']:
            base = record['feasible'][0][1]
            best = (max((kinds for _, kinds in record['feasible']), key=lambda kinds: credit(kinds, row['sources']))
                    if mode == 'oracle_sources' else choice(record, head, margin, mode))
            d = credit(best, row['sources'])-credit(base, row['sources'])
            delta += record['mass']*np.asarray([d, d < 0])
        effect.append(delta.tolist())
    return np.asarray(effect)


def fit_models(training):
    groups = [r['key'][0] for r in training]
    scores = {str(k): np.zeros((len(training), 2)) for k in MARGINS}
    for a, b in GroupKFold(n_splits=5).split(training, groups=groups):
        head = fit_head([training[i] for i in a])
        held = [training[i] for i in b]
        for k in MARGINS:
            scores[str(k)][b] = changes(held, 'source_rank', head, k)
    fold_scores = {k: v.sum(axis=0).tolist() for k, v in scores.items()}
    safe = [k for k in fold_scores if fold_scores[k][0] > EPS and fold_scores[k][1] < EPS]
    margin = float(max(safe, key=lambda k: fold_scores[k][0])) if safe else None
    print('out of fold source effects (net correct, harm)', fold_scores, 'calibrated margin', margin, flush=True)
    return {'logistic': fit_head(training), 'fold_scores': fold_scores, 'margin': margin}


def summarize(rows, calibration):
    head, margin = calibration['logistic'], calibration['margin']
    delta = np.column_stack((changes(rows, 'text_rank')[:, 0], changes(rows, 'source_rank', head)[:, 0],
        changes(rows, 'source_rank', head, margin)[:, 0] if margin is not None else np.zeros(len(rows)),
        changes(rows, 'oracle_sources')[:, 0]))
    differences = np.stack((np.zeros(delta.shape), delta), axis=2)
    bounds = intervals(rows, differences, 2*(len(MODES)-1)).transpose(1, 2, 0)
    total = sum(r['endpoints'] for r in rows)
    copied = sum(r['expected'][1] for r in rows)
    return {'frames': len(rows), 'endpoints': total, 'five_slot_pct': 100.*sum(r['expected'][0] for r in rows)/len(rows),
            'source_pct': dict(zip(MODES, 100.*(copied+np.r_[0., delta.sum(axis=0)])/total, strict=True)),
            'source_delta_pp': dict(zip(MODES[1:], bounds[:,1].tolist(), strict=True)),
            'changed': [len({r['key'][0] for r, d in zip(rows, delta[:, i], strict=True) if abs(d)>EPS})
                        for i in range(delta.shape[1])], 'records': rows}


def validate(paths, models, preparation, calibration):
    scores = RUN.intake.read(preparation)
    sources = RUN.intake.read_english(paths.data/'val.json.zip', 'val.json')
    parser, _, _, frozen, reader = models.fitted[:5]
    result = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, frozen, reader['vectorizer']):
        names = {d['dialogue_id']: d for d in raw}
        known = {tuple(row['key']): row for row in scores['groups'][section]['records']}
        rows = []
        for i, frame in enumerate(frames, 1):
            d, t = frame.case.dialogue, frame.case.turn
            stored = known.pop((d, t))
            prefix = JOIN.visible_prefix(names[d], t)
            messages = sources[d.split(':', 1)[1]]['messages'][:t] if section == 'metadata' else ()
            public = COMBO.replay.public_plan.public_frame(frame)
            context = COMBO.context(public, prefix, section, models)
            assert [list(q) for q in frame.case.fields] == stored['legal']
            q = stored['choices']['guarded_copy']
            row = evaluate_address(public, frame, (d, t), q, prefix, section, messages, models, context)
            np.testing.assert_allclose(row['expected'], stored['expected']['guarded_copy_bound'], atol=EPS, rtol=0.)
            rows.append(row)
            if i % 60 == 0 or i == len(frames):
                print(section, i, '/', len(frames), flush=True)
        assert not known
        result[section] = summarize(rows, calibration)
        print(section, result[section]['source_pct'], flush=True)
    atomic_json(paths.output/'development.json', {'stage': 'development_pool_diagnostic', 'freeze': sha(paths.output/'freeze.json'),
                                                  'groups': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'features', 'weights', 'cache', 'output'):
        cli.add_argument('--'+key, type=Path, required=True)
    collect(cli.parse_args(), replay.DEV)
