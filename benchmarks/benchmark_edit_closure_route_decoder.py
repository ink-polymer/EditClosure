"""Develop closed endpoint amendments around the frozen one-read decoder."""

import argparse
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_open_update as expanded
from . import benchmark_edit_closure_read_value as old
from . import benchmark_edit_closure_selective_repair as guard
from .benchmark_edit_closure_copy_rank import RATE, other_queries
from .benchmark_edit_closure_lineage import SUPPORT
from .benchmark_edit_closure_replan import source_signature
from .benchmark_edit_closure_state_correction import class_success
from .edit_closure_entity_belief import World
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import field_text_hints, predict_spans, visible_prefix
from .edit_closure_open_update import OpenUpdate, query_features
from .edit_closure_recombination import EMPTY
from .edit_closure_route_evidence import RouteEvidence, predict
from .edit_closure_state_correction import StateCorrection


RULES = tuple(product(('ridge','trees'), (0., .10, .30), (.015, .04, .075)))


@dataclass(frozen=True)
class ClosedOutcome:
    weight: float
    inputs: np.ndarray
    exact: np.ndarray
    sources: np.ndarray
    possible: bool
    original: bool
    clean: bool


@dataclass(frozen=True)
class Example:
    dialogue: str
    turn: int
    section: str
    outcomes: tuple
    endpoints: int


def distribution(update, endpoints):
    read, case = update.correction.read, update.frame.case
    route_names = {p.name for candidates in endpoints for p in candidates if p.name}

    def grouping(value):
        return update.response_class(value), value if value in route_names else None

    groups = {}
    for value in read.names:
        groups.setdefault(grouping(value), []).append(value)
    actual = case.hidden[read.key]
    actual_group = grouping(actual)
    groups.setdefault(actual_group, [])
    for key, values in groups.items():
        clean = actual if key == actual_group else None
        response = values[0] if values else actual
        weight = RATE*len(values)/len(read.names)+(1.-RATE)*int(clean is not None)
        yield response, values, clean, weight


def endpoint_bindings(candidate, base, case, field, response):
    name = candidate.name
    yield name, name, 0.
    if not name:
        return
    supported = {}
    for key in case.fields:
        if key == field and response != name:
            continue
        names, probabilities = case.priors[key]
        support = float(probabilities[names.index(name)]) if name in names else 0.
        shared = key == base.plan[key[0]] and name == base.answer[key[0]]
        paid = key == field and response == name
        if paid or shared or support >= .16:
            certainty = max(support, float(shared), float(paid))
            score = paid, shared, certainty, key[1], key
            if key[0] not in supported or score > supported[key[0]]:
                supported[key[0]] = score
    for score in supported.values():
        yield score[-1], name, score[2]


def candidate_states(base, case, field, response, endpoints):
    options = []
    score_of = [{p.name:p.probability for p in group} for group in endpoints]
    for slot, names in enumerate(endpoints, 3):
        bindings = {(base.plan[slot], base.answer[slot]):1.}
        for candidate in names:
            for atom, name, support in endpoint_bindings(candidate, base, case, field, response):
                bindings.setdefault((atom, name), support)
        options.append(tuple((atom, name, certainty) for (atom, name), certainty in bindings.items()))
    worlds, features = [], []
    for (a, x, s), (b, y, t) in product(*options):
        plan = (*base.plan[:3], a, b)
        answer = (*base.answer[:3], x, y)
        if plan == base.plan and answer == base.answer:
            continue
        prefix = EMPTY
        for atom, name in zip(plan, answer, strict=True):
            prefix = prefix.append(atom, name, 0.)
            if prefix is None:
                break
        if prefix is None:
            continue
        world = World(answer, prefix.assignments, plan, 1.)
        origin = source_signature(world)
        original = source_signature(base)
        rows = [field[0], np.log1p(case.turn-field[1]), x != base.answer[3], y != base.answer[4],
                sum(i != j for i, j in zip(origin, original, strict=True)), x == y]
        for i, (atom, name, confidence) in enumerate(((a, x, s), (b, y, t))):
            current = score_of[i].get(base.answer[i+3], 0.)
            predicted = score_of[i].get(name, 0.)
            rows.extend((current, predicted, predicted-current, confidence, origin[i], original[i],
                         name == endpoints[i][0].name, atom == field, bool(name),
                         any(atom == k for k in base.plan[:3]) if isinstance(atom, tuple) else False))
        worlds.append(world)
        features.append(rows)
    return worlds, np.asarray(features).reshape((-1, 26))


def exact(worlds, case, field, values, clean, alphabet):
    return np.asarray([class_success(world, field, case.reference, values, clean, alphabet) for world in worlds])


def frozen_forecast(trial, opened, verifier):
    issued = guard.envelope([trial], opened, opened['decoder'])
    guesses = guard.gate_predictions(issued, verifier['model']) if any(issued[0][0]) else issued
    if verifier['winner']['setting'][0] == 'retain':
        guesses = [[[None]*len(trial.outcomes[0])]]
    return issued[0], guesses[0]


def prepare(frame, inputs, field, update, endpoints, opened, verifier, section):
    case = frame.case
    if field not in case.fields or any(key[1] >= case.turn for key in case.fields):
        raise ValueError('Closed route plans must use existing historical fields only')
    outcomes = []
    observations = list(distribution(update, endpoints))
    if not np.isclose(sum(weight for _, _, _, weight in observations), 1.):
        raise ValueError('Route response classes do not partition the read distribution')
    alphabet = len(update.correction.read.names)
    for response, values, clean, weight in observations:
        proposal = update.alternatives(response)
        worlds = tuple(expanded.with_response(w, field, response) for w in (proposal.base, *proposal.alternatives))
        outcomes.append(expanded.Outcome(weight, np.empty(0), np.empty(0), proposal.features, field, clean, worlds))
    baseline = expanded.Trial((case.dialogue, case.turn), section, (field,), {}, inputs[None, :],
                              [outcomes], case.reference, case.sources, section)
    issued, estimates = frozen_forecast(baseline, opened, verifier)
    _, cost, threshold = verifier['winner']['setting']
    results = []
    for row, option, guess, (response, values, clean, weight) in zip(
            outcomes, issued[0], estimates[0], observations, strict=True):
        selected = option[0] if guess is not None and guess[0]-cost*guess[1] > threshold else 0
        state = row.worlds[selected]
        answer = materialize(state, field, response)
        assignment = tuple(sorted({k:v for k, v in zip(state.plan, answer, strict=True) if isinstance(k, tuple)}.items()))
        base = World(answer, assignment, state.plan, state.proposal_mass)
        worlds, features = candidate_states(base, case, field, response, endpoints)
        actions = (state, *(expanded.with_response(w, field, response) for w in worlds))
        results.append(ClosedOutcome(weight, features, exact(actions, case, field, values, clean, alphabet),
                                     np.asarray([sum(a == b and b >= 0 for a, b in
                                                     zip(source_signature(w), case.sources, strict=True))*weight
                                                 for w in actions]),
                                     clean is not None and any(all(v in gold for v, gold in
                                         zip(materialize(w, field, clean), case.reference, strict=True)) for w in actions),
                                     clean is not None and any(all(v in gold for v, gold in
                                         zip(materialize(w, field, clean), case.reference, strict=True)) for w in row.worlds),
                                     clean is not None))
    original = replace(baseline, outcomes=[list(expanded.outcomes(update))])
    original_options, original_estimates = frozen_forecast(original, opened, verifier)
    reference = guard.measure(original, 0, original_options, original_estimates, cost, threshold)
    replay = [sum(r.exact[0] for r in results), sum(r.sources[0] for r in results)]
    if not np.allclose(replay, [reference['exact'], reference['source']], rtol=0., atol=1e-12):
        raise ValueError(f'Extended response classes changed frozen scores at {case.dialogue}:{case.turn}')
    return Example(case.dialogue, case.turn, section, tuple(results), sum(s >= 0 for s in case.sources))


def compile_examples(paths):
    parser, previous, _, original = expanded.models(paths.artifact)
    vectorizer = joblib.load(paths.reader)['vectorizer']
    route = joblib.load(paths.evidence)
    if (route['receipt']['checkpoint'] != parser['weight_sha']
            or route['receipt']['span_model'] != sha(paths.spans)):
        raise ValueError('Route rankers must use the original pinned pipeline')
    new_reader = RouteEvidence(parser['routes']['places'], parser['routes']['vocab'])
    old_reader = joblib.load(paths.spans)
    correction = joblib.load(paths.prior)
    old_update = joblib.load(paths.open_model)
    verifier = joblib.load(paths.guard)
    for _, section, raw, frames in old.partitions(paths, 'val', parser, original, vectorizer):
        dialogues = {d['dialogue_id']:d for d in raw}
        config = original['configuration'][section]
        for frame in frames:
            case = frame.case
            prefix = visible_prefix(dialogues[case.dialogue], case.turn)
            endpoints = predict(new_reader, route['rankers'], prefix, depth=3)
            spans = predict_spans(old_reader, prefix)
            hints = field_text_hints(prefix, case.fields, spans)
            metadata = section == 'metadata'
            candidates = {m:case.fields.index(f) for m, f in other_queries(frame.rank).items()}
            old_scores = [old.complete.features(frame, q, parser, previous, config['decoder'], metadata) for q in case.fields]
            index = original['select'].choose(old_scores, candidates)
            features = np.column_stack((query_features(frame, case.fields, spans, hints, metadata), old_scores,
                                        original['select'].scores(old_scores)))
            field = case.fields[index]
            legacy = OpenUpdate(StateCorrection(frame, field, parser, previous, config['decoder'], SUPPORT, metadata),
                                correction, spans, hints)
            yield prepare(frame, features[index], field, legacy, endpoints, old_update, verifier, section)
        print(section, 'compiled', len(frames), flush=True)


def fit(examples):
    x, y, w = [], [], []
    for frame in examples:
        for row in frame.outcomes:
            if len(row.inputs):
                x.extend(row.inputs)
                y.extend(np.column_stack((row.exact[1:]-row.exact[0], row.sources[1:]-row.sources[0]))/row.weight)
                w.extend([row.weight/len(row.inputs)]*len(row.inputs))
    targets = np.asarray(y)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.)).fit(x, targets, ridge__sample_weight=w)
    trees = tuple(HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=9, min_samples_leaf=35,
                                               learning_rate=.08, l2_regularization=2., early_stopping=False,
                                               random_state=536).fit(x, value, sample_weight=w) for value in targets.T)
    return ridge, trees


def evaluate(row, forecasts, setting):
    if not len(row.inputs):
        return row.exact[0], row.sources[0]
    _, benefit, margin = setting
    utilities = forecasts[:, 0]+benefit*forecasts[:, 1]
    best = int(np.argmax(utilities))
    index = best+1 if utilities[best] > margin and forecasts[best, 1] >= -.05 else 0
    return row.exact[index], row.sources[index]


def develop(examples):
    groups = [r.dialogue.split(':',1)[1] for r in examples]
    sections = np.asarray([r.section for r in examples])
    base = np.asarray([[sum(r.exact[0] for r in t.outcomes), sum(r.sources[0] for r in t.outcomes)] for t in examples])
    effects = np.zeros((len(RULES), len(examples), 2))
    for step, (fit_rows, valid) in enumerate(GroupKFold(n_splits=5).split(examples, groups=groups), 1):
        ridge, trees = fit([examples[i] for i in fit_rows])
        states = [r.inputs for i in valid for r in examples[i].outcomes if len(r.inputs)]
        matrix = np.concatenate(states)
        forecasts = {'ridge':ridge.predict(matrix), 'trees':np.column_stack([m.predict(matrix) for m in trees])}
        offset = 0
        for i in valid:
            for row in examples[i].outcomes:
                size = len(row.inputs)
                for k, rule in enumerate(RULES):
                    predictions = forecasts[rule[0]][offset:offset+size]
                    effects[k,i] += evaluate(row, predictions, rule)
                offset += size
        assert offset == len(matrix)
        print('route amendment development fold', step, flush=True)
    effects -= base
    options = []
    for rule, delta in zip(RULES, effects, strict=True):
        strata = {s:delta[sections == s].mean(axis=0).tolist() for s in dict.fromkeys(sections)}
        options.append({'setting':rule, 'exact_gain':float(delta[:,0].mean()), 'strata':strata,
                        'admissible':all(min(pair) >= -1e-12 for pair in strata.values())})
    best = max(options, key=lambda r:(r['admissible'],r['exact_gain']))
    return best, options


def run(paths):
    dataset = list(compile_examples(paths))
    best, options = develop(dataset)
    coverage = {}
    for section in sorted({t.section for t in dataset}):
        cells = [x for t in dataset if t.section == section for x in t.outcomes if x.clean]
        coverage[section] = {'frames':len(cells), 'old':sum(r.original for r in cells),
                             'augmented':sum(r.original or r.possible for r in cells)}
    print('route candidate coverage', coverage, 'best development', best, flush=True)
    candidate = best['admissible'] and best['exact_gain'] > 1e-12
    if candidate:
        joblib.dump({'setting':best['setting'], 'decoder':fit(dataset), 'evidence':sha(paths.evidence)}, paths.model)
    atomic_json(paths.output, {'best':best, 'alternatives':options, 'coverage':coverage, 'has_model':candidate,
                               'source':sha(Path(__file__)), 'evidence':sha(paths.evidence),
                               'prior':old.freeze_identity(paths)})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data','weights','features','cache','reader','artifact','spans','prior','open_model',
                 'guard','evidence','model','output'):
        cli.add_argument('--'+name.replace('_','-'), dest=name, type=Path, required=True)
    paths = cli.parse_args()
    if paths.model.exists() or paths.output.exists():
        cli.error('Use fresh result paths')
    run(paths)
