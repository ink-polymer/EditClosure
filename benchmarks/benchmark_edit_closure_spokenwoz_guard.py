"""Cross-fit causal route candidates and activity-protected one-read decoding."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_paid_rank as paid
from .benchmark_edit_closure_copy_rank import other_queries
from .edit_closure_copy_rank import fit_reranker, frame_view, rank_after_read, read_view, witness
from .edit_closure_entities import DIRECTION, TAXI, canonical, explicit_reference
from .edit_closure_entity_belief import World, valid
from .edit_closure_open_replan import OPEN, materialize, opening
from .edit_closure_open_spans import visible_prefix
from .edit_closure_replan import ReplanCase, resolve
from .edit_closure_route_recovery import CORRECTION, STOP, UNBOUND, route_pair
from .results.edit_closure_spokenwoz_reader_20261125.verify import ceiling


reader = paid.shared
FOLDS = 3
THRESHOLD = .65
NOISE = reader.RATE
TYPED = ('hotel', 'restaurant', 'attraction')
EXCLUDED = re.compile(r'^(?:the )?(?:book|commute|check|know|ask|get|give|need|take|call|be|help|say|try|go|have|find|make|use)\b')
END = re.compile(r'\b(?:by|before|after|at around|at about|around|on monday|on tuesday|on wednesday|on thursday|on friday|on saturday|on sunday)\b')
ARMS = ('closed', 'ec2', 'independent', 'mi', 'same_read_independent', 'original_closed')
STAGES = ('old', 'guard_only', 'new_candidates', 'new_candidates_and_guard')


@dataclass(frozen=True)
class Request:
    name: str | None
    domain: int | None
    when: int


def place(text):
    value = canonical(END.split(STOP.split(text, maxsplit=1)[0], maxsplit=1)[0]).strip()
    if not value or value in UNBOUND or value in TYPED or len(value.split()) > 7 or EXCLUDED.search(value):
        return None
    return value


def parse_routes(prefix):
    latest = [None, None]
    for when, user, text in prefix:
        if not user or not (TAXI.search(text) or (any(latest) and CORRECTION.search(text))):
            continue
        pair = route_pair(text)
        for side in (0, 1):
            matches = list(DIRECTION[side].finditer(text))
            role = explicit_reference(text, side)
            proposed = []
            for marker in matches:
                rest = text[marker.end():]
                other = DIRECTION[1-side].search(rest)
                proposed.append(place(rest[:other.start()] if other else rest))
            name = place(pair[side]) if pair else next((value for value in reversed(proposed) if value), None)
            if name or role is not None:
                # A generic type is evidence for an address binding.
                typed_name = name is None or name in ('guest house', 'guesthouse', 'restaurant', 'attraction', 'hotel', 'museum', 'college', 'park')
                latest[side] = Request(None if role is not None and typed_name else name, role, when)
            elif matches and CORRECTION.search(text):
                latest[side] = None
    return tuple(latest)


def improved_options(original, requests):
    options = [dict(p) for p in original]
    for i, hint in enumerate(requests, 3):
        if hint is None or hint.name is None or hint.name in options[i]:
            continue
        p = options[i]
        active = 1.-p[None]
        if active <= 0.:
            continue
        offer = .5*max((score for key, score in p.items() if key is not None), default=active)
        if any(k is not None for k in p):
            factor = (active-offer)/active
            p.update((k, weight*factor) for k, weight in p.copy().items() if k is not None)
            p[hint.name] = offer
        else:
            p[hint.name] = active
    return options


def typed_worlds(worlds, fields, options, requests):
    plans = {world.plan: world for world in worlds}
    closed = [w for w in worlds if opening(w) is None][:3]
    for field in fields:
        linked = tuple(i for i, request in enumerate(requests, 3)
                       if request is not None and request.domain == field[0] and field[1] < request.when)
        if not linked:
            continue
        for world, group in product(closed, (*((i,) for i in linked), linked)):
            for shares_venue in (False, True):
                bound = (*group, field[0]) if shares_venue else group
                plan = tuple(field if i in bound else v for i, v in enumerate(world.plan))
                mass = float(np.prod([max(1e-6, (1.-options[i][None])*(.40 if i >= 3 else .22)) if i in bound else options[i][v]
                                      for i, v in enumerate(world.plan)]))
                if plan not in plans or plans[plan].proposal_mass < mass:
                    assignment = {field: (OPEN, field)}
                    plans[plan] = World(resolve(plan, assignment), tuple(assignment.items()), plan, mass)
    return tuple(plans.values())


def make_frame(raw, extractor, model, parser, expanded):
    prefix = visible_prefix(raw.dialogue, raw.turn.timestamp)
    fields, worlds, priors, activity, options = reader.predict(raw, extractor, model, parser['routes']['vocab'])
    requests = parse_routes(prefix)
    if expanded:
        options = improved_options(options, requests)
        worlds = typed_worlds(reader.support_plans(fields, options, prefix), fields, options, requests)
    if any(q[1] >= raw.turn.timestamp for q in fields):
        raise ValueError('Probe introduced a noncausal address')
    details = np.asarray([paid.plan_features(w, activity, options) for w in worlds])
    case = ReplanCase(raw.key[0], raw.key[1], priors, fields, worlds, details, raw.turn.reference,
                      {q: raw.hidden[q] for q in fields}, (-1, -1))
    configuration = {'prior': reader.ProposalPrior(), 'trust': parser['trust'], 'guard': ('any', 0.)}
    return frame_view(case, raw.turn, configuration, NOISE), activity, requests


def supports_fill(i, after, plan, activity, requests, q, observed, evidence):
    if activity[i] >= THRESHOLD:
        return True
    if i < 3:
        return q[0] == i and plan[i] == q and after == observed and evidence[0]
    explicit = requests[i-3]
    return bool(explicit and (explicit.name == after or (plan[i] == q and after == observed
                      and explicit.domain == q[0] and q[1] < explicit.when)))


def probe(frame, q, ranker, trust, activity, requests, local=False):
    read = read_view(frame, q, NOISE, trust)
    case = frame.case
    worlds = case.worlds
    query = frame.previous[q]
    indices = query.independent if local else query.joint
    value = case.hidden[q]
    cache = {}
    scores, actions = [], []
    for answer in (*read.names, value):
        bucket = read.buckets.get(answer, read.buckets[None])
        evidence = witness(frame.turn, answer)
        before = worlds[indices[bucket]]
        old = materialize(before, q, answer)
        local_state = case.worlds[frame.start].answer
        matches = tuple(answer == name for name in local_state) if local else ()
        signature = (bucket, answer in frame.allowed_names[q], evidence, matches)
        if signature not in cache:
            cache[signature] = rank_after_read(frame, read, answer, ranker, paid.BLEND, local=local, evidence=evidence)
        proposed = worlds[cache[signature]]
        new = materialize(proposed, q, answer)
        guarded = any(not a and b and not supports_fill(i, b, proposed.plan, activity, requests, q, answer, evidence)
                      for i, (a, b) in enumerate(zip(old, new, strict=True)))
        if local and (sum(a != b for a, b in zip(local_state, new, strict=True)) > 1
                      or sum(a != b for a, b in zip(local_state, old, strict=True)) > 1):
            raise ValueError('The independent arm modified multiple slots')
        scores.append(tuple(int(valid(x, case.reference)) for x in (old, new, old if guarded else new)))
        actions.append((guarded, old, new, old if guarded else new))
    array = np.asarray(scores, dtype=float)
    totals = np.column_stack(((1.-NOISE)*array[-1] + NOISE*array[:-1].mean(axis=0), array[-1])).tolist()
    return totals, actions[-1]


def evaluate(frame, info, ranker, trust):
    activity, requests = info
    controls = other_queries(frame)
    keys = (controls['analytic'], controls['ec2'], controls['local_analytic'], controls['mi'], controls['analytic'])
    memo = {}
    arms = {}
    for label, field in zip(ARMS[:-1], keys, strict=True):
        local = label in ('independent', 'same_read_independent')
        key = field, local
        if key not in memo:
            memo[key] = probe(frame, field, ranker, trust, activity, requests, local)
        arms[label] = memo[key]
    rows = []
    for protected in (False, True):
        scores = {name: results[0][2 if protected else 1] for name, results in arms.items()}
        scores['original_closed'] = arms['closed'][0][0]
        clean = arms['closed'][1]
        rows.append({'scores': scores, 'fields': dict(zip(ARMS[:-1], keys, strict=True)),
                     'clean_guarded': clean[0], 'clean_before': clean[1], 'clean_proposed': clean[2],
                     'clean_selected': clean[3 if protected else 2]})
    return rows


def fold_results(train, held_out, extractor, parser):
    fitted = reader.fit(train, extractor)
    aligned, raw_records = [], []
    for extend in (False, True):
        inputs = [make_frame(raw, extractor, fitted, parser, extend)[0] for raw in train]
        ranker, pairs = fit_reranker(inputs, parser['trust'], NOISE)
        print('refit ranker', extend, len(inputs), 'frames and', pairs, 'pairs', flush=True)
        raw_records.append([])
        for raw in held_out:
            frame, activity, requests = make_frame(raw, extractor, fitted, parser, extend)
            scores = evaluate(frame, (activity, requests), ranker, parser['trust'])
            upper = ceiling(raw, frame.case.worlds, frame.case.fields, frame.case.priors)
            if any(r['scores']['closed'][0] > upper[0]+1e-12 for r in scores):
                raise ValueError('A decoder exceeded its read-world support ceiling')
            offered = [any(opening(w) is None and w.answer[i] in vals for w in frame.case.worlds)
                       for i, vals in enumerate(raw.turn.reference)]
            raw_records[-1].append({'key': raw.key, 'fields': raw.fields, 'candidates': len(frame.case.worlds),
                                    'destination_literal_support': offered[4], 'upper': upper, 'variants': scores})
        print('scored disjoint outer fold', extend, len(held_out), 'frames', flush=True)
    for raw, original, expanded in zip(held_out, *raw_records, strict=True):
        if original['key'] != expanded['key'] or original['fields'] != expanded['fields'] or raw.key != original['key']:
            raise ValueError('The same-read cohorts must agree on the physical address window')
        variants = dict(zip(STAGES, (*original['variants'], *expanded['variants']), strict=True))
        aligned.append({'key': raw.key, 'active': sum('' not in ref for ref in raw.turn.reference),
                        'reference': [sorted(ref) for ref in raw.turn.reference], 'legal': raw.fields,
                        'variants': variants, 'support': [{k: v for k, v in item.items() if k not in ('variants', 'key', 'fields')}
                                                         for item in (original, expanded)]})
    return aligned


def summarize(rows):
    payload = {}
    for group, include in (('full', lambda r: True), ('active', lambda r: r['active'] > 0),
                           ('multi_active', lambda r: r['active'] >= 2), ('empty', lambda r: not r['active'])):
        selected = [r for r in rows if include(r)]
        matrix = {stage: np.asarray([[r['variants'][stage]['scores'][name] for name in ARMS] for r in selected])
                  for stage in STAGES}
        name_order = [f'{stage}/closed_minus_{control}' for stage in STAGES for control in ARMS[1:]]
        differences = [(matrix[stage][:, :1]-matrix[stage][:, 1:]).reshape(len(selected), -1)
                       for stage in STAGES]
        extra = ('guard_only', 'new_candidates', 'new_candidates_and_guard')
        name_order += [f'{stage}/closed_minus_old_closed' for stage in extra]
        differences.extend(matrix[stage][:, 0]-matrix['old'][:, 0] for stage in extra)
        flat = np.column_stack(differences)
        counts, totals = reader.previous.independent_units([r['key'] for r in selected], flat)
        intervals = reader.previous.intervals(counts, totals)
        paired = dict(zip(name_order, intervals.tolist(), strict=True))
        panel = {'frames': len(selected), 'dialogues': len(counts),
                 'accuracy_percent': {stage: dict(zip(ARMS, (100*values.mean(axis=0)).tolist(), strict=True))
                                      for stage, values in matrix.items()},
                 'paired_differences_pp': paired,
                 'oracle_ceiling_percent': (100*np.asarray([[s['upper'] for s in r['support']] for r in selected]).mean(axis=0)).tolist(),
                 'destination_support_when_labeled': [sum(r['reference'][4] != [''] and r['support'][k]['destination_literal_support']
                                                         for r in selected) for k in (0, 1)],
                 'destination_labeled': sum(r['reference'][4] != [''] for r in selected),
                 'guarded_clean': {s: sum(r['variants'][s]['clean_guarded'] for r in selected) for s in ('guard_only', 'new_candidates_and_guard')}}
        payload[group] = panel
        print(group, len(selected), len(counts), {s: panel['accuracy_percent'][s]['closed'] for s in STAGES}, flush=True)
    return payload


def run(paths):
    source = paths.split/'roster.json'
    parent = reader.read(paths.reader_run/'freeze.json')
    if (parent['source'] != sha(reader.__file__) or parent['split'] != sha(source)
            or sha(reader.PARSER) != parent['parser']):
        raise ValueError('The original reader training roster or parser changed')
    parser = joblib.load(reader.PARSER)
    rows = list(reader.corpus(paths.split, paths.cache, 'fit', reader.read(source), parser))
    if len(rows) != parent['fit_frames_per_reader']:
        raise ValueError('The procedure may use only the original fit annotations')
    groups = [r.key[0] for r in rows]
    folds = list(GroupKFold(FOLDS).split(rows, groups=groups))
    paths.output.mkdir()
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'parent': sha(paths.reader_run/'freeze.json'), 'split': sha(source),
                         'arms': ARMS, 'stages': STAGES, 'read_budget': 1, 'rate': NOISE, 'activation_threshold': THRESHOLD,
                         'blend': paid.BLEND, 'ci_family': reader.previous.FAMILY,
                         'folds': [{'fit': sorted({groups[i] for i in a}), 'held_out': sorted({groups[i] for i in b})}
                                   for a, b in folds]})
    records = []
    for index, (learn, held) in enumerate(folds, 1):
        if {groups[i] for i in learn} & {groups[i] for i in held}:
            raise ValueError('Dialogue supervision reached its own outer evaluation fold')
        extract = reader.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
        print('fold', index, 'train', len(learn), 'held', len(held), flush=True)
        one_fold = fold_results([rows[i] for i in learn], [rows[i] for i in held], extract, parser)
        atomic_json(paths.output/f'fold-{index}.json', {'freeze': sha(freeze), 'records': one_fold})
        records.extend(one_fold)
    if len(records) != len(rows) or {r['key'] for r in records} != {r.key for r in rows}:
        raise ValueError('The outer folds did not score the training roster exactly once')
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'n_outer_evaluations': len(records),
                                             'panels': summarize(records)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'reader_run', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
