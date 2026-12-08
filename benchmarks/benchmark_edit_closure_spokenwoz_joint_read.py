"""Choose one historical address by the predicted quality of its closed plans."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_route_recombine as previous
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize


factor, reader, decision, guard = previous.factor, previous.reader, previous.decision, previous.guard
binding, resolve = previous.binding, previous.resolve
SLICES = previous.SLICES
ARMS = ('adaptive', *previous.METHODS)
CONTROLS = ('reserve', 'joint_rank', *ARMS[1:])
FAMILY = 5*len(SLICES)*len(CONTROLS)*2
MARGINS = (0., .015, .05, .1, .2, 1.)
READ_MARGIN = .015
VENUE_LIMIT = 8
PREVIEW_LIMIT = 5


def public_frame(raw):
    unknown = {q: '' for q in raw.fields}
    return replace(raw, hidden=unknown, turn=replace(raw.turn, reference=(frozenset({''}),)*5))


def nominee_masks(order, views):
    """Keep the highest-mass venue tuple for each occupied venue subset."""
    best, seen = [], set()
    for j in order:
        mask = tuple(bool(atom) for atom in views[j])
        if mask in seen:
            continue
        best.append(int(j))
        seen.add(mask)
    return best


class ReadMenu:
    def __init__(self, raw, case, q, trust, frozen):
        self.case, self.q, self.frozen = case, q, frozen
        self.view = decision.decision_view(case.frame, q, trust, case.prefix)
        self.worlds = case.frame.case.worlds
        self.venues = tuple(w.plan[:3] for w in self.worlds)
        self.names_at_read = set(raw.public[q].text_mentions)
        self.anchor = case.base.case.worlds[case.base.start].answer
        prefix = previous.visible_prefix(raw.dialogue, raw.turn.timestamp)
        self.admitted = binding.candidates(prefix, case.prefix.options, raw.fields, raw.public, q,
                                           frozen['fitted'][0].place_names)
        self.literals = {a for w in self.worlds for a in w.plan if isinstance(a, str)}
        self.literals.update(a for candidates in self.admitted for a in candidates if isinstance(a, str))
        self.layout_cache = {}

    def key(self, value, local):
        context = decision.response_context(self.view, value)
        original = factor.switch.observation_key(self.view, value, self.case.requests, self.literals)
        return context, original, bool(value), value in self.names_at_read, value if value in self.literals else None, local

    def layouts(self, values, local):
        keys = [self.key(v, local) for v in values]
        missing = {key: value for key, value in zip(keys, values, strict=True) if key not in self.layout_cache}
        if missing:
            original = factor.frozen_choices(self.case, self.view, tuple(missing.values()), self.frozen, local)
            for (key, value), start in zip(missing.items(), original, strict=True):
                self.layout_cache[key] = self.candidates_for(value, key[0], start, local)
        for key, value in zip(keys, values, strict=True):
            plans, features = self.layout_cache[key]
            yield plans, tuple(resolve(plan, {self.q: value}) for plan in plans), features

    def candidates_for(self, value, context, start, local):
        _, eligible, changes = decision.response_design(self.view, context)
        allowed = eligible & (changes <= 1) if local else eligible
        assert allowed[start]
        posterior = self.view.frame.prior*self.view.read.emission[context[0]]
        open_base = self.worlds[start]
        incumbent = materialize(open_base, self.q, value)
        assert resolve(open_base.plan, {self.q: value}) == incumbent
        if not any(incumbent) or not any(self.admitted):
            return (open_base.plan,), np.zeros((1, 1))
        admitted = self.admitted if value and (not self.names_at_read or value in self.names_at_read) else tuple(
            {atom: fact for atom, fact in options.items() if atom != self.q} for options in self.admitted)
        # Prioritize venue tuples with different active venue sets, then fill by mass.
        indices = np.flatnonzero(allowed)
        high = indices[np.argsort(-posterior[indices], kind='stable')]
        seeds = [int(start), *nominee_masks(high, self.venues), *high]
        states, output = set(), []
        unique_venues = set()
        for j in seeds:
            world = self.worlds[j]
            venue = self.venues[j]
            if venue in unique_venues:
                continue
            if len(unique_venues) >= VENUE_LIMIT:
                break
            unique_venues.add(venue)
            for plan, facts in binding.recombine(world.plan, admitted, self.q, value, resolve):
                state = resolve(plan, {self.q: value})
                if state in states or (local and sum(a != b for a, b in zip(state, self.anchor, strict=True)) > 1):
                    continue
                if j != start and plan == world.plan and not any(facts):
                    continue
                states.add(state)
                features = previous.plan_features(plan, state, facts, self.case, self.q, self.names_at_read)
                for i, atom in enumerate(state[:3]):
                    features.extend((self.case.activity[i]*bool(atom), self.case.prefix.options[i].get(atom or None, 0.),
                                     *self.case.prefix.name_features(atom, self.q), plan[i] == self.q))
                features.extend((np.log(max(posterior[j], 1e-15)), j == start, plan == world.plan,
                                 sum(a != b for a, b in zip(state, incumbent, strict=True))))
                output.append((plan, features))
        plans, features = zip(*output, strict=True)
        assert plans[0] == open_base.plan
        return plans, np.asarray(features)

    def preview(self):
        public, probabilities = self.case.frame.case.priors[self.q]
        size = len(public)
        order = np.argsort(-probabilities, kind='stable')[:PREVIEW_LIMIT]
        weights = (1.-guard.NOISE)*probabilities+guard.NOISE/size
        sampled = tuple(public[i] for i in order)
        # The residual category uses an out-of-vocabulary symbol which cannot become a public literal.
        residual_weight = max(0., float(1.-weights[order].sum()))
        return (*sampled, '<other>'), np.r_[weights[order], residual_weight]


def pick(scores, margin):
    best = int(np.argmax(scores))
    return best if scores[best]-scores[0] > margin else 0


def fitted_scores(menus, model):
    multi = [x for plans, _, x in menus if len(plans) > 1]
    scores = model.predict_proba(np.concatenate(multi))[:, 1] if multi else np.empty(0)
    offset = 0
    for plans, _, x in menus:
        if len(plans) == 1:
            # A fixed menu has zero correction value.
            yield np.zeros(1)
        else:
            yield scores[offset:offset+len(x)]
            offset += len(x)


def learn(training, frozen, parser):
    rng = np.random.default_rng(22813)
    x, y, groups, weights, blocks = [], [], [], [], []
    offset = 0
    for seen, raw in enumerate(training, 1):
        visible = public_frame(raw)
        case = factor.setup(visible, frozen, parser)
        for q in visible.fields:
            menu = ReadMenu(visible, case, q, parser['trust'], frozen)
            uniform = case.frame.case.priors[q][0]
            values = (raw.hidden[q], uniform[rng.integers(len(uniform))])
            for (plans, states, values_x), p in zip(menu.layouts(values, False), (1.-guard.NOISE, guard.NOISE), strict=True):
                if len(plans) < 2:
                    continue
                labels = [int(valid(s, raw.turn.reference)) for s in states]
                mass = p/len(visible.fields)
                x.append(values_x)
                y.extend(labels)
                groups.extend([raw.key[0]]*len(labels))
                weights.extend([mass/len(labels)]*len(labels))
                blocks.append((offset, offset+len(labels), mass, raw.key[0]))
                offset += len(labels)
        if seen % 400 == 0:
            print('Prepared', seen, 'original training frames', flush=True)
    x, y, groups, weights = np.concatenate(x), np.asarray(y), np.asarray(groups), np.asarray(weights)
    sizes = Counter(g for _, _, _, g in blocks)
    weights /= np.asarray([sizes[g] for g in groups])
    weights *= len(weights)/weights.sum()

    def fit(rows):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.25, max_iter=500))
        return model.fit(x[rows], y[rows], logisticregression__sample_weight=weights[rows])

    oof = np.full(len(y), np.nan)
    held_dialogues = []
    for fitting, held in GroupKFold(n_splits=4).split(x, y, groups):
        assert not set(groups[fitting]) & set(groups[held])
        held_dialogues.append(sorted(set(groups[held])))
        oof[held] = fit(fitting).predict_proba(x[held])[:, 1]
    assert np.isfinite(oof).all()
    utility = [sum(w/sizes[g]*int(y[a+pick(oof[a:b], margin)]-y[a]) for a, b, w, g in blocks)
               for margin in MARGINS]
    margin = max(zip(utility, MARGINS, strict=True))[1]
    stats = {'training_frames': seen, 'choices': len(blocks), 'plans': len(y), 'correct_plans': int(y.sum()),
             'menus_with_repair': sum(bool(y[a:b].any() and not y[a]) for a, b, _, _ in blocks),
             'menus_with_risk': sum(bool(y[a] and not y[a:b].all()) for a, b, _, _ in blocks),
             'held_dialogues': held_dialogues, 'margin': margin, 'folded_gain': utility}
    return fit(np.arange(len(y))), stats


def forecasts(menus, model, margin):
    results = {}
    for q, menu in menus.items():
        values, weights = menu.preview()
        cases = tuple(menu.layouts(values, False))
        scores = tuple(fitted_scores(cases, model))
        improvement = [p[pick(p, margin)]-p[0] for p in scores]
        results[q] = float(weights@np.asarray(improvement))
    return results


def replay(menu, factual, reference, model, margin, local):
    names = menu.case.frame.case.priors[menu.q][0]
    values = (*names, factual)
    cases = tuple(menu.layouts(values, local))
    predictions, clean_plans, source = [], None, None
    for (plans, states, _), probabilities in zip(cases, fitted_scores(cases, model), strict=True):
        chosen = pick(probabilities, margin)
        hits = [int(valid(state, reference)) for state in states]
        predictions.append((hits[0], hits[chosen], max(hits)))
        clean_plans = [plans[0], plans[chosen]]
        if any(isinstance(a, tuple) and a != menu.q for a in clean_plans[1]):
            raise ValueError('A plan tried to use an unpaid field')
        source = len(plans)
    flags = np.asarray(predictions)
    scores = np.column_stack(((1.-guard.NOISE)*flags[-1]+guard.NOISE*flags[:-1].mean(axis=0), flags[-1]))
    return scores.tolist(), clean_plans, source


def evaluate(raw, old, frozen, parser, model, margin):
    visible = public_frame(raw)
    case = factor.setup(visible, frozen, parser)
    original = factor.address_map(case.base)
    assert {m: list(q) for m, q in original.items()} == old['reads']
    menus = {q: ReadMenu(visible, case, q, parser['trust'], frozen) for q in visible.fields}
    assert all(q[1] < raw.turn.timestamp for q in menus)
    utility = forecasts(menus, model, margin)
    base = original['closed']
    best = max(utility, key=lambda q: (utility[q], q == base, -q[0], -q[1]))
    selected = best if utility[best]-utility[base] > READ_MARGIN else base
    addresses = {'adaptive': selected, **original}
    cache, plans, result, sizes = {}, {}, {}, {}
    for m, q in addresses.items():
        local = m in ('independent', 'same_read_independent')
        if (q, local) not in cache:
            cache[q, local] = replay(menus[q], raw.hidden[q], raw.turn.reference, model, margin, local)
        measured, methods, sizes[m] = cache[q, local]
        if m in original:
            np.testing.assert_allclose(measured[0], old['scores'][m]['reserve'], rtol=0., atol=1e-12)
        result[m] = dict(zip(('reserve', 'new', 'upper'), measured, strict=True))
        plans[m] = dict(zip(('reserve', 'new'), methods, strict=True))
    return {'key': raw.key, 'active': old['active'], 'target': old['target'], 'addresses': addresses,
            'forecast': [[*q, score] for q, score in utility.items()], 'scores': result, 'plans': plans,
            'menu_sizes': sizes, 'joint_rank': old['scores']['closed']['exact_rank']}


def summarize(rows):
    out = {}
    for group, accepts in SLICES.items():
        selected = [r for r in rows if accepts(r['active'])]
        score = {m: np.asarray([r['scores'][m]['new'] for r in selected]) for m in ARMS}
        score['reserve'] = np.asarray([r['scores']['closed']['reserve'] for r in selected])
        score['joint_rank'] = np.asarray([r['joint_rank'] for r in selected])
        delta = np.column_stack([score['adaptive']-score[c] for c in CONTROLS])
        delta[np.abs(delta) < 1e-12] = 0.
        n, sums = reader.previous.independent_units([r['key'] for r in selected], delta)
        limit = factor.previous.all_panel_intervals(np.column_stack((n, sums)), FAMILY)
        out[group] = {'frames': len(selected), 'dialogues': len(n), 'paired_pp': dict(zip(CONTROLS, limit, strict=True)),
                      'percent': {m: (100*v.mean(axis=0)).tolist() for m, v in score.items()},
                      'changed_reads': sum(r['addresses']['adaptive'] != r['addresses']['closed'] for r in selected),
                      'changed_plans': sum(r['plans']['adaptive']['new'] != r['plans']['closed']['reserve'] for r in selected)}
    target = [r for r in rows if r['target']]
    out['target'] = {'frames': len(target), 'hits': {m: sum(r['scores'][m]['new'][1] for r in target) for m in ARMS},
                     'upper': {m: sum(r['scores'][m]['upper'][1] for r in target) for m in ARMS}}
    return out


def run(paths):
    initial = paths.joint/'freeze.json'
    parent = reader.read(initial)
    paths_by_name = {'model': paths.prior/'model.joblib', 'split': paths.split/'roster.json',
                     'ranking': paths.ranking/'roster.json', 'official': paths.official_roster}
    frozen_inputs = {k: sha(p) for k, p in paths_by_name.items()}
    assert parent['source'] == sha(previous.previous.__file__)
    assert all(parent['inputs'][k] == v for k, v in frozen_inputs.items())
    assert parent['read_budget'] == 1 and parent['noise'] == guard.NOISE == .25
    parser, frozen = map(joblib.load, (reader.PARSER, paths_by_name['model']))
    assert parser['weight_sha'] == parent['mpnet']
    split, ranking, official = (reader.read(paths_by_name[k]) for k in ('split', 'ranking', 'official'))
    transfer = factor.previous.alias.transfer
    transfer.check_partitions({**split['cohorts'], 'ranking': ranking['dialogues']})
    training = list(reader.corpus(paths.split, paths.cache, 'fit', split, parser))
    keys = {(r['dialogue'], t) for r in split['cohorts']['fit'] for t in r['turns']}
    assert len(training) == len(keys) == 1834 and {r.key for r in training} == keys
    paths.output.mkdir()
    model, stats = learn(training, frozen, parser)
    checkpoint, freeze = paths.output/'model.joblib', paths.output/'freeze.json'
    with atomic_binary(checkpoint, replace=False) as stream:
        joblib.dump(model, stream, compress=3)
    atomic_json(freeze, {'source': sha(__file__), 'binding': sha(binding.__file__), 'parent': sha(initial),
                         'inputs': frozen_inputs, 'mpnet': parent['mpnet'], 'ranker': sha(checkpoint),
                         'read_budget': 1, 'noise': .25, 'stage': 'existing_development',
                         'ci_family': FAMILY, 'training': stats, 'margins': MARGINS, 'read_margin': READ_MARGIN,
                         'venue_limit': VENUE_LIMIT, 'preview_limit': PREVIEW_LIMIT})
    print('Frozen joint one-read policy', {k: v for k, v in stats.items() if k != 'held_dialogues'}, flush=True)
    data = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': transfer.ranking_frames(paths, parser, ranking['dialogues'],
                                               reader.read(paths.ranking/'freeze.json')['text_sha']),
            'official': factor.previous.alias.official_frames(paths, parser, official)}
    cohorts, pooled = {}, []
    for name, stream in data.items():
        before = reader.read(paths.joint/f'{name}.json')
        assert before['freeze'] == sha(initial)
        archived = {tuple(r['key']): r for r in before['records']}
        rows = []
        for raw in stream:
            rows.append(evaluate(raw, archived.pop(raw.key), frozen, parser, model, stats['margin']))
            if len(rows) % 200 == 0:
                print(name, len(rows), flush=True)
        assert not archived and len(rows) == len(before['records'])
        atomic_json(paths.output/f'{name}.json', {'freeze': sha(freeze), 'records': rows})
        cohorts[name] = summarize(rows)
        if name == 'official':
            distinct = {r['dialogue'] for r in official['dialogues'] if not r['multiwoz_id_match']}
            cohorts['official_distinct'] = summarize([r for r in rows if r['key'][0] in distinct])
        else:
            pooled.extend(rows)
    cohorts['archived_pooled'] = summarize(pooled)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': cohorts})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features', 'joint', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
