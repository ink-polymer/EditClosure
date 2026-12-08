"""Diagnose the frozen one-read pipeline under shared, labeled reader interventions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
import json
from math import ceil
from pathlib import Path
from statistics import NormalDist

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz as previous
from . import edit_closure_spokenwoz_dev as dev
from .edit_closure_entities import UNKNOWN
from .edit_closure_entity_belief import valid
from .edit_closure_replan import mode_name


STAGES = ('raw', 'activity', 'activity_and_candidates')
METHODS = ('prefill', 'editclosure', 'robust_ec2', 'independent', 'editclosure_at_ec2',
           'closed_at_ec2', 'independent_at_ec2', 'best_address', 'best_address_core')
CONTRASTS = {
    'full_vs_ec2': ('editclosure', 'robust_ec2'),
    'full_vs_independent': ('editclosure', 'independent'),
    'selector_at_fixed_closed': ('editclosure', 'editclosure_at_ec2'),
    'joint_at_ec2': ('closed_at_ec2', 'independent_at_ec2'),
    'later_updates_at_ec2': ('editclosure_at_ec2', 'closed_at_ec2'),
    'selection_ceiling': ('best_address', 'editclosure'),
    'core_selection_ceiling': ('best_address_core', 'closed_at_ec2'),
}
SLICES = ('all_eligible', 'all_active', 'distinct_ids', 'distinct_ids_active', 'distinct_ids_multi_active')
FAMILY = len(SLICES) * (len(STAGES) * len(CONTRASTS) + 2 * len(METHODS)) * 2
OFFER_MASS = .50
OFFER_SIZE = 3
RATE = previous.join.RATE
PAST_RESULT = previous.BASE / 'edit_closure_spokenwoz_20261125/evaluation/freeze.json'
join, raw_replay, complete = previous.join, previous.raw_replay, previous.read_value.complete


@dataclass
class SharedOracle:
    spans: dict
    fillers: tuple
    add_candidates: bool
    offers: dict

    def augment(self, example, scenarios, available, priors, activity, source):
        key = (example.dialogue.key, example.turn.timestamp)
        reference = example.turn.reference
        mask = tuple('' not in values for values in reference)
        ranked = sorted(scenarios, key=scenarios.get, reverse=True)
        fallback = [next((plan[i] for plan in ranked if plan[i]), UNKNOWN) for i in range(5)]
        constrained = {}
        for plan, mass in scenarios.items():
            revised = tuple((x or default) if alive else None
                            for x, default, alive in zip(plan, fallback, mask, strict=True))
            constrained[revised] = max(mass, constrained.get(revised, 0.))
        if self.add_candidates:
            options = []
            for i, (alive, values) in enumerate(zip(mask, reference, strict=True)):
                if not alive:
                    options.append((None,))
                    continue
                if len(values) != 1:
                    raise ValueError('Expected one canonical value in each active SpokenWOZ slot')
                visible = [w.name for w in self.spans[key][i]]
                ordinary = [mode_name(plan[i], priors) for plan in ranked if plan[i]]
                distinct = dict.fromkeys(value for value in (*visible, *ordinary, *self.fillers[i])
                                          if value not in values and value not in ('', UNKNOWN))
                wrong = tuple(distinct)[:OFFER_SIZE - 1]
                choices = tuple(sorted((*values, *wrong)))
                if len(choices) != OFFER_SIZE:
                    raise ValueError('Each active slot needs the same two distractors')
                options.append(choices)
            self.offers[key] = tuple(options)
            weight = OFFER_MASS * max(constrained.values())
            for plan in product(*options):
                constrained[plan] = max(weight, constrained.get(plan, 0.))
        return constrained, np.asarray(mask, dtype=float), source


def latest(view, key, paid, reference, model):
    """Score the existing typed-peer route over the transport response partition."""
    _, prefix, fields, _ = view
    post, route, trial = previous.post, previous.post.route, previous.post.trial
    extractor, rankers = model['route'][:2]
    patterns, catalog = model['patterns'], model['catalog']
    turn = key[1]
    request = trial.choice.names.route.normalized_route(prefix, turn)
    intent = trial.intent.analyze(prefix, station_queries=True, require_reply=True)
    if intent.transit is not None and not intent.explicit_taxi:
        request = None
    lines = {t: trial.old.canonical(line) for t, _, line in prefix}
    anchors = route.exact_witnesses(request, fields, lines)
    decoder = post.previous.decoder
    (_, choices), _ = decoder.addressed(prefix, fields, lines, extractor, rankers, catalog)
    evidence = post.candidate.witnesses(prefix, fields, lines, extractor)
    events = trial.events(view, key, extractor, patterns)
    policy = post.previous.prior.diagnostic.frozen.prior.prior
    transport = trial.METHODS.index('offered_venue')
    total, clean, mass = 0., None, 0.
    for event, base in policy.guarded_plans(events, False, transport):
        if event.field != paid or paid[1] >= turn:
            raise ValueError('Typed-peer route changed the paid address')
        joint = route.replan(event, base, request, anchors, lines, shared_write=True)
        protected = post.guard.conserve(event, base, joint)
        aliased = post.previous.prior.completion.apply(event, protected, choices, lines, extractor.venue_counts,
                                                        allow_unwitnessed=True)
        initial = decoder.normalize(event, aliased, lines, catalog)
        final = post.candidate.restore(event, initial, request, fields, lines, evidence, catalog,
                                       extractor.venue_counts, typed_peer=True)
        if any(q not in fields for q in final.world.plan if isinstance(q, tuple) and q not in initial.world.plan):
            raise ValueError('Typed-peer route introduced a nonpublic address')
        observed = post.previous.prior.diagnostic.View.observed(final, event).output
        exact = int(valid(observed, reference))
        total += event.weight * exact
        mass += event.weight
        if event.clean is not None:
            if clean is not None:
                raise ValueError('Multiple factual responses at the same address')
            clean = (exact, observed)
    if clean is None or abs(mass - 1.) > 1e-12:
        raise ValueError('The one-read response distribution has changed')
    return (total, clean[0]), clean[1]


def measured(row):
    return row.exact, int(row.clean['correct'])


def evaluate(frame, prefix, fitted, models, stage, check_parity=False):
    parser, earlier, prior, base, correction, opened, guard = fitted
    case, key = frame.case, (frame.case.dialogue, frame.case.turn)
    fields, reference = case.fields, case.reference
    mask = tuple('' not in values for values in reference)
    decoder = base['configuration']['ordinary']['decoder']
    spans = models['spans'][key]
    hints = join.field_text_hints(prefix, fields, spans)
    old_features = [complete.features(frame, q, parser, earlier, decoder, False) for q in fields]
    anchors = {m: fields.index(q) for m, q in join.other_queries(frame.rank).items()}
    anchors['frozen'] = selected = base['select'].choose(old_features, anchors)
    acquisition = np.column_stack((join.query_features(frame, fields, spans, hints, False), old_features,
                                  base['select'].scores(old_features)))
    robust, _ = previous.field_receipts(frame, spans, hints, acquisition, anchors, decoder, fitted)
    local_anchors = {'ec2': anchors['ec2'], 'mi': anchors['mi'], 'analytic': anchors['local_analytic']}
    independent = base['independent'].choose(old_features, local_anchors)
    ec2 = anchors['ec2']
    typed = join.score(*models['route'][:2], prefix)
    scores, outputs, core = [], [], []
    for i, field in enumerate(fields):
        update = join.OpenUpdate(join.StateCorrection(frame, field, parser, earlier, decoder, join.SUPPORT, False),
                                 correction, spans, hints)
        worlds = join.record(frame, update, opened, guard, field, acquisition[i], typed, spans, 'ordinary')
        receipt = {'fields': fields, 'controls': {'frozen': i}}
        view = raw_replay.bundle(worlds, case.sources, prefix, receipt, models['route'])
        value, result = latest(view, key, field, reference, models)
        scores.append(value)
        outputs.append(result)
        core.append(complete.read_score(frame, field, parser, earlier, decoder))
        if check_parity and i == selected:
            start = np.sum([join.values(s, (0,)*5, case.sources) for s in worlds.scenarios], axis=0)
            frozen = {'key': key, 'read': list(field), 'endpoints': 0, 'section': 'ordinary', 'initial': start,
                      'upstream_controls': {k: [0, 0] for k in previous.CONTROLS if k.startswith(('robust_', 'complete_'))}}
            old = previous.route_scores(view, frozen, models['route'][0], models['patterns'], models['route'][1], models['catalog'])[previous.PRIMARY]
            np.testing.assert_allclose(value, (old[0][0], old[1]), rtol=0., atol=1e-12)
    local = complete.read_score(frame, fields[independent], parser, earlier, decoder, local=True)
    equal_local = local if independent == ec2 else complete.read_score(frame, fields[ec2], parser, earlier, decoder, local=True)
    base_answer = case.worlds[frame.rank.start].answer
    gold_prefill = int(valid(base_answer, reference))
    controls = robust.reads[ec2]
    if (tuple(controls['clean']['field']) != fields[ec2] or tuple(local.clean['field']) != fields[independent]
            or tuple(equal_local.clean['field']) != fields[ec2]):
        raise ValueError('A verified comparator used a different address')
    pairs = tuple(map(measured, core))
    best = tuple(max(range(len(fields)), key=lambda i: scores[i][j]) for j in (0, 1))
    best_core = tuple(max(range(len(fields)), key=lambda i: pairs[i][j]) for j in (0, 1))
    return {'key': key, 'active': sum('' not in values for values in reference), 'fields': fields,
            'support': any(valid(w.answer, reference) for w in case.worlds),
            'slot_support': [any(w.answer[i] in values for w in case.worlds) for i, values in enumerate(reference)],
            'scores': {'prefill': (gold_prefill, gold_prefill), 'editclosure': scores[selected],
                       'robust_ec2': (controls['exact'], int(controls['clean']['correct'])),
                       'independent': measured(local), 'editclosure_at_ec2': scores[ec2],
                       'closed_at_ec2': pairs[ec2], 'independent_at_ec2': measured(equal_local),
                       'best_address': tuple(scores[i][j] for j, i in enumerate(best)),
                       'best_address_core': tuple(pairs[i][j] for j, i in enumerate(best_core))},
            'reads': {'editclosure': fields[selected], 'robust_ec2': fields[ec2], 'independent': fields[independent],
                      'editclosure_at_ec2': fields[ec2], 'closed_at_ec2': fields[ec2], 'independent_at_ec2': fields[ec2],
                      'best_address': tuple(fields[i] for i in best), 'best_address_core': tuple(fields[i] for i in best_core)},
            'field_scores': scores, 'field_core_scores': pairs, 'clean_prediction': outputs[selected],
            'reference': [sorted(x) for x in reference],
            'clean_activity_violations': {m: sum(bool(v) != present for v, present in zip(answer, mask, strict=True))
                for m, answer in (('prefill', base_answer), ('editclosure', outputs[selected]),
                                  ('robust_ec2', controls['clean']['answer']), ('independent', local.clean['answer']))}}


def independent_units(keys, matrix):
    dialogues = defaultdict(list)
    for key, row in zip(keys, matrix, strict=True):
        dialogues[key[0]].append(row)
    return np.array([len(rows) for rows in dialogues.values()]), np.stack([np.sum(x, axis=0) for x in dialogues.values()])


def intervals(counts, totals):
    rng = np.random.default_rng(19532)
    shape = (500_000, totals.shape[1])
    draws = np.empty(shape)
    for start in range(0, shape[0], 2000):
        sampled = rng.integers(len(counts), size=(2000, len(counts)))
        weights = np.zeros((len(sampled), len(counts)))
        np.add.at(weights, (np.arange(len(sampled))[:, None], sampled), 1)
        draws[start:start+len(sampled)] = (weights @ totals) / (weights @ counts)[:, None]
    point = totals.sum(axis=0) / counts.sum()
    low, high = np.quantile(draws, (.025/FAMILY, 1.-.025/FAMILY), axis=0)
    return 100. * np.column_stack((point, low, high)).reshape(-1, 2, 3)


def plan_size(counts, score_totals):
    mean = score_totals.sum()/counts.sum()
    residuals = (score_totals - counts*mean)/counts.mean()
    standard_deviation = float(residuals.std(ddof=1))
    z = NormalDist().inv_cdf(1.-.025/150) + NormalDist().inv_cdf(.80)
    target = {str(pp): ceil((z*standard_deviation/(pp/100))**2) if standard_deviation else None
              for pp in (1, 2, 5)}
    return {'pilot_sd_pp': 100*standard_deviation, 'dialogs_with_nonzero_net': int(np.count_nonzero(abs(score_totals) > 1e-12)),
            'target_pp_to_independent_dialogues': target, 'pilot_eligible_dialogues': len(counts),
            'error_family': 150, 'power': .8}


def summarize(stages, distinct):
    raw = stages['raw']
    groups = {'all_eligible': list(raw), 'all_active': [k for k in raw if raw[k]['active']],
              'distinct_ids': [k for k in raw if k[0] in distinct],
              'distinct_ids_active': [k for k in raw if k[0] in distinct and raw[k]['active']],
              'distinct_ids_multi_active': [k for k in raw if k[0] in distinct and raw[k]['active'] >= 2]}
    if tuple(groups) != SLICES or any(len({k[0] for k in keys}) < 2 for keys in groups.values()):
        raise ValueError('The planned cohort does not support paired inference')
    effect_names = [f'{stage}/{name}' for stage in STAGES for name in CONTRASTS]
    transitions = [('activity', 'raw'), ('activity_and_candidates', 'activity')]
    effect_names += [f'{a}_minus_{b}/{m}' for a, b in transitions for m in METHODS]
    reports = {}
    for cohort, keys in groups.items():
        effect, methods = [], {}
        for stage, data in stages.items():
            rows = [data[k] for k in keys]
            values = {m: np.asarray([r['scores'][m] for r in rows]) for m in METHODS}
            methods[stage] = {'percent': {m: (100*x.mean(axis=0)).tolist() for m, x in values.items()},
                              'joint_support': sum(r['support'] for r in rows),
                              'slot_support': np.sum([r['slot_support'] for r in rows], axis=0).tolist(),
                              'clean_activity_violations': dict(sum((Counter(r['clean_activity_violations']) for r in rows), Counter())),
                              'field_disagreements': sum(r['reads']['editclosure'] != r['reads']['robust_ec2'] for r in rows)}
            effect.extend(values[a] - values[b] for a, b in CONTRASTS.values())
        for a, b in transitions:
            effect.extend(np.array([stages[a][k]['scores'][m] for k in keys]) -
                          np.array([stages[b][k]['scores'][m] for k in keys]) for m in METHODS)
        flat = np.column_stack(effect)
        flat[np.abs(flat) < 1e-12] = 0.
        counts, totals = independent_units(keys, flat)
        bounds = intervals(counts, totals)
        estimates = dict(zip(effect_names, bounds.tolist(), strict=True))
        relevant = ('full_vs_ec2', 'full_vs_independent', 'joint_at_ec2', 'selector_at_fixed_closed')
        power = {name: plan_size(counts, totals[:, 2*i]) for i, name in enumerate(effect_names)
                 if name.split('/')[-1] in relevant and name.split('/')[0] in STAGES}
        reports[cohort] = {'frames': len(keys), 'dialogues': len(counts), 'stages': methods,
                           'paired_differences_pp': estimates, 'power_scenarios': power}
        print(cohort, len(keys), len(counts), {stage: values['percent']['editclosure'] for stage, values in methods.items()}, flush=True)
    return reports


def check_rows(stages, expected):
    for stage, rows in stages.items():
        if set(rows) != expected:
            raise ValueError(f'Unmatched evaluation rows for {stage}')
        for key, row in rows.items():
            parent = stages['raw'][key]
            fields = row['fields']
            if row['reference'] != parent['reference'] or fields != parent['fields']:
                raise ValueError(f'Oracle changed labels or legal history at {key}')
            reads = row['reads']
            for method, value in reads.items():
                selected = value if method.startswith('best_address') else (value,)
                if any(q not in fields or q[1] >= key[1] for q in selected):
                    raise ValueError(f'Method {method} used unavailable information at {key}')
            if set(row['scores']) != set(METHODS) or any((x < -1e-12 or x > 1.+1e-12) for v in row['scores'].values() for x in v):
                raise ValueError('Invalid or missing scores')
            if stage == 'activity_and_candidates' and not row['support']:
                raise ValueError(f'A gold candidate was pruned at {key}')


def run(paths):
    paths.artifact = previous.BASE/'edit_closure_complete_20261124'
    for name, value in previous.ARTIFACTS.items():
        setattr(paths, name, previous.BASE/value)
    locked = previous.upstream.read_json(PAST_RESULT)
    digests = {name: sha(getattr(paths, name)) for name in previous.ARTIFACTS}
    parser_path = paths.artifact/'parser.joblib'
    if digests != locked['artifacts'] or sha(parser_path) != previous.upstream.read_json(previous.PARENT)['parser']:
        raise ValueError('The diagnosis must use the exact original frozen reader and action models')
    fitted = (*join.expanded.models(paths.artifact), *map(joblib.load, (paths.prior, paths.open_model, paths.guard)))
    parser = fitted[0]
    signed = previous.upstream.read_json(paths.roster)
    paths.output.mkdir()
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'adapter': sha(dev.__file__), 'roster': sha(paths.roster),
                         'upstream': sha(PAST_RESULT), 'parser': sha(parser_path), 'stages': STAGES,
                         'methods': METHODS, 'comparisons': CONTRASTS, 'cohorts': SLICES, 'rate': RATE,
                         'ci_family': FAMILY, 'read_budget': 1, 'offer_size': OFFER_SIZE, 'offer_mass': OFFER_MASS})
    route_models, receipts = previous.upstream.fit(paths, parser, joblib.load(paths.venues))
    verified = raw_replay.verify_development(paths, route_models, receipts)
    if verified != 356:
        raise ValueError('Existing development ledger must reproduce before testing the oracle')
    print('Original supervision replayed 356/356 frames', flush=True)
    raw, acts, roster = dev.release(paths)
    if any(signed[key] != value for key, value in roster.items()) or signed['source_sha'] != sha(dev.__file__):
        raise ValueError('The official dev cohort has changed')
    lexical = joblib.load(paths.reader)['vectorizer']
    dialogues, features, digest = complete.projection(raw, acts, lexical, paths.weights, paths.cache/'spokenwoz-dev', parser)
    if digest != signed['input_text_sha'] or sha(paths.cache/'spokenwoz-dev'/'dstc9-250.npz') != signed['embedding_sha']:
        raise ValueError('The dev prefixes and frozen reader embeddings differ from the roster')
    dialogues_by_key = {d['dialogue_id']: d for d in raw}
    distinct = {r['dialogue'] for r in roster['dialogues'] if not r['multiwoz_id_match']}
    expected = {(r['dialogue'], t) for r in roster['dialogues'] for t in r['turns']}
    prefixes = {key: join.visible_prefix(dialogues_by_key[key[0]], key[1]) for key in sorted(expected)}
    span_model = joblib.load(paths.spans)
    spans = {key: join.predict_spans(span_model, prefix) for key, prefix in prefixes.items()}
    route_vocab = parser['routes']['vocab']
    def common(vocab):
        return tuple(sorted(vocab, key=lambda value: (-vocab[value], value))[:6])

    venues = tuple(common(vocab) for vocab in route_vocab)
    all_names = tuple(n for group in venues for n in group)
    fillers = (*venues, all_names, all_names)
    models = {'route': route_models, 'spans': spans, 'patterns': previous.consensus.consensus.patterns(route_models[0].venue_counts),
              'catalog': previous.upstream.read_json(paths.catalog)['catalog']}
    stage_rows = {}
    offers = {}
    activity = SharedOracle(spans, fillers, False, {})
    both = SharedOracle(spans, fillers, True, offers)
    for stage, overlay in zip(STAGES, (None, activity, both), strict=True):
        frames = previous.read_value.make_frames(dialogues, features, parser, overlay)
        rows = {}
        for n, frame in enumerate(frames, 1):
            key = (frame.case.dialogue, frame.case.turn)
            if key in rows or frame.case.sources != (-1, -1):
                raise ValueError(f'Unexpected frame or unsupported gold source at {key}')
            if stage != 'raw':
                mask = tuple('' not in v for v in frame.case.reference)
                if any(tuple(bool(value) for value in w.answer) != mask for w in frame.case.worlds):
                    raise ValueError(f'The shared activity intervention failed at {key}')
            rows[key] = evaluate(frame, prefixes[key], fitted, models, stage, stage == 'raw' and n % 29 == 1)
            if n % 25 == 0 or n == len(frames):
                print(stage, n, '/', len(frames), flush=True)
        stage_rows[stage] = rows
        atomic_json(paths.output/f'{stage}.json', {'freeze': sha(freeze), 'records': list(rows.values())})
    check_rows(stage_rows, expected)
    result = summarize(stage_rows, distinct)
    entries = [{'key': k, 'offered_values': values} for k, values in sorted(offers.items())]
    atomic_json(paths.output/'summary.json', {'freeze': sha(freeze), 'roster': sha(paths.roster),
                'development_replayed': verified, 'summary': result, 'offers': entries})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    dev.parse_inputs(cli)
    cli.add_argument('--features', type=Path, required=True)
    cli.add_argument('--roster', type=Path, required=True)
    run(cli.parse_args())
