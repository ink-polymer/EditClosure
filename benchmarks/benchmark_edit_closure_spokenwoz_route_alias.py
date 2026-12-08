"""Test public route-name repairs on top of a frozen single-read decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_retention_transfer as transfer
from .benchmark_edit_closure_copy_rank import other_queries
from .edit_closure_crosswoz import public_frames
from .edit_closure_entities import canonical
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import visible_prefix
from .edit_closure_replan import resolve
from .edit_closure_spokenwoz_dev import DEV_RELEASE, check_input


reader, retention, switch = transfer.reader, transfer.retention, transfer.switch
actions, decision, guard = transfer.actions, retention.decision, retention.guard
MODES = ('base', 'exact', 'alias', 'typed')
METHODS = actions.CONTROLS
STAGE = 'development_route_repair'


@dataclass(frozen=True)
class NameHint:
    value: str
    kind: str


def within_one_edit(left, right):
    if len(left) == len(right):
        diffs = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
        return (len(diffs) <= 1 or len(diffs) == 2 and diffs[1] == diffs[0]+1
                and left[diffs[0]] == right[diffs[1]] and left[diffs[1]] == right[diffs[0]])
    if len(left) > len(right):
        left, right = right, left
    if len(right)-len(left) != 1:
        return False
    i = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), len(left))
    return left[i:] == right[i+1:]


@lru_cache(maxsize=512)
def unique_name(surface, catalog):
    if surface in catalog:
        return NameHint(surface, 'exact')
    compact = surface.replace(' ', '')
    if len(compact) < 6:
        return None
    matches = [name for name in catalog if within_one_edit(compact, name.replace(' ', ''))]
    return NameHint(matches[0], 'alias') if len(matches) == 1 else None


def named_hints(requests, prefix, catalog):
    text = {when: (user, ' '+canonical(line)+' ') for when, user, line in prefix}
    out = []
    for request in requests:
        if request is None or not request.name:
            out.append(None)
            continue
        user, line = text[request.when]
        out.append(unique_name(request.name, catalog) if user and ' '+request.name+' ' in line else None)
    return tuple(out)


def repair(plan, before, anchor, q, value, activity, requests, hints, prefix, catalog, mode, local):
    """Construct a new closed plan with only the paid address, if one is needed."""
    updates = []
    for slot, (request, hint) in enumerate(zip(requests, hints, strict=True), 3):
        currently_supported = bool(before[slot]) or activity[slot] >= guard.THRESHOLD
        paired_request = (all(h is not None and (mode != 'exact' or h.kind == 'exact') for h in hints)
                          and all(r is not None and r.when == prefix.turn for r in requests))
        if not (currently_supported or paired_request) or request is None:
            continue
        if hint and (hint.kind == 'exact' or mode != 'exact') and before[slot] != hint.value:
            if plan[slot] != q:  # Preserve a binding already paid for by this arm.
                updates.append((slot, hint.value, hint.kind))
        elif (mode == 'typed' and not request.name and request.domain == q[0] and q[1] < request.when
              and value in catalog and before[q[0]] == value and before[slot] != value
              and prefix.name_features(value, q)[2]):
            updates.append((slot, q, 'typed'))

    def apply(changes):
        revised = list(plan)
        for slot, binding, _ in changes:
            revised[slot] = binding
        return tuple(revised)

    revised = apply(updates)
    if local and sum(a != b for a, b in zip(anchor, resolve(revised, {q: value}), strict=True)) > 1:
        for entry in updates:
            revised = apply((entry,))
            if sum(a != b for a, b in zip(anchor, resolve(revised, {q: value}), strict=True)) <= 1:
                return revised, (entry[2],)
        return plan, ()
    return revised, tuple(kind for _, _, kind in updates)


def replay(frame, q, trust, prefix, model, activity, requests, hints, local):
    view = decision.decision_view(frame, q, trust, prefix)
    worlds = frame.case.worlds
    values = (*view.read.names, frame.case.hidden[q])
    literals = {v for w in worlds for v in w.plan if isinstance(v, str)}
    keys = [switch.observation_key(view, v, requests, literals) for v in values]
    options = {key: actions.action_features(view, v, model['legacy'], activity, requests, local)
               for key, v in dict(zip(keys, values, strict=True)).items()}
    features = np.concatenate([x for _, x, _ in options.values()])
    clear = np.concatenate([mask for _, _, mask in options.values()])
    scores = np.full(len(features), -np.inf)
    for mask, kind in ((clear, 'clear'), (~clear, 'rewrite')):
        if mask.any():
            scores[mask] = actions.utility(model['heads'][kind].predict_proba(features[mask]), kind)
    cuts = np.cumsum([len(x) for _, x, _ in options.values()])[:-1]
    chosen = {key: switch.select_plan(pair, gains, switch.MARGIN)
              for (key, (pair, _, _)), gains in zip(options.items(), np.split(scores, cuts), strict=True)}
    anchor, catalog = worlds[frame.start].answer, model['fitted'][0].place_names
    ledger = []
    for value, key in zip(values, keys, strict=True):
        incumbent = worlds[chosen[key]]
        base = materialize(incumbent, q, value)
        plans, kinds = [incumbent.plan], [()]
        for mode in MODES[1:]:
            plan, reason = repair(incumbent.plan, base, anchor, q, value, activity, requests, hints, prefix, catalog,
                                  mode, local)
            if any(isinstance(v, tuple) and v != q for v in plan):
                raise ValueError('Route candidate consumed a second address')
            if local and sum(a != b for a, b in zip(anchor, resolve(plan, {q: value}), strict=True)) > 1:
                raise ValueError('Independent route candidate modified multiple slots')
            plans.append(plan)
            kinds.append(reason)
        exact = [int(valid(resolve(plan, {q: value}), frame.case.reference)) for plan in plans]
        ledger.append((plans, kinds, exact))
    plans, kinds, clean = ledger[-1]
    noisy = np.asarray([r[2] for r in ledger[:-1]]).mean(axis=0)
    expectation = (1.-guard.NOISE)*np.asarray(clean)+guard.NOISE*noisy
    return dict(zip(MODES, np.column_stack((expectation, clean)).tolist(), strict=True)), plans, kinds


def evaluate(raw, model, parser, previous=None):
    frame, activity, requests, options, _ = retention.study.prepare(raw, *model['fitted'], parser)
    choices = other_queries(frame)
    fields = dict(zip(METHODS, (choices[k] for k in ('analytic', 'ec2', 'local_analytic', 'mi', 'analytic')), strict=True))
    hints = named_hints(requests, visible_prefix(raw.dialogue, raw.turn.timestamp), model['fitted'][0].place_names)
    prefix = decision.public_evidence(raw, options)
    scores, plans, kinds, cached = {}, {}, {}, {}
    for method, q in fields.items():
        local = method in ('independent', 'same_read_independent')
        if q not in raw.fields or q[1] >= raw.turn.timestamp:
            raise ValueError('The evaluated address is outside the causal history window')
        if (q, local) not in cached:
            cached[q, local] = replay(frame, q, parser['trust'], prefix, model, activity, requests, hints, local)
        scores[method], plans[method], kinds[method] = cached[q, local]
    if previous is not None:
        if {m: list(q) for m, q in fields.items()} != previous['reads'] or [list(q) for q in raw.fields] != previous['fields']:
            raise ValueError('The archived inputs and reads changed')
        np.testing.assert_allclose(scores['closed']['base'], previous['scores']['action_split'], rtol=0., atol=1e-12)
    ref = raw.turn.reference
    literal_support = [any(isinstance(w.plan[i], str) and w.plan[i] in ref[i] for w in frame.case.worlds) for i in (3, 4)]
    return {'key': raw.key, 'active': sum('' not in v for v in ref), 'fields': raw.fields, 'reads': fields,
            'reference': [sorted(v) for v in ref], 'hints': [None if h is None else [h.value, h.kind] for h in hints],
            'literal_support': literal_support, 'scores': scores, 'plans': plans, 'changes': kinds}


def summarize(rows):
    out = {}
    modes = MODES[1:]
    comparisons = [(mode, method) for mode in modes for method in ('base', *METHODS[1:])]
    for group, screen in actions.lex.SLICES.items():
        selected = [r for r in rows if screen(r['active'])]
        scores = {method: {mode: np.asarray([r['scores'][method][mode] for r in selected]) for mode in MODES}
                  for method in METHODS}
        differences = np.column_stack([scores['closed'][mode]-(scores['closed']['base'] if method == 'base' else scores[method][mode])
                                       for mode, method in comparisons])
        differences[np.abs(differences) < 1e-12] = 0.
        units, sums = reader.previous.independent_units([r['key'] for r in selected], differences)
        intervals = reader.previous.intervals(units, sums)
        counts = {}
        for mode in modes:
            counts[mode] = dict(Counter(int(r['scores']['closed'][mode][1]-r['scores']['closed']['base'][1])
                                        for r in selected if r['plans']['closed'][0] != r['plans']['closed'][MODES.index(mode)]))
        support = []
        for role, slot in enumerate((3, 4)):
            eligible = [r for r in selected if '' not in r['reference'][slot]]
            hits = [r for r in eligible if r['hints'][role] and r['hints'][role][0] in r['reference'][slot]]
            support.append({'eligible': len(eligible), 'old_literal': sum(r['literal_support'][role] for r in eligible),
                            'exact_hints': sum(r['hints'][role][1] == 'exact' for r in hits),
                            'alias_hints': sum(r['hints'][role][1] == 'alias' for r in hits),
                            'added_literal': sum(not r['literal_support'][role] for r in hits)})
        out[group] = {'frames': len(selected), 'dialogues': len(units), 'clean_changed_plans': counts,
                      'support': support, 'percent': {m: {k: (100*v.mean(axis=0)).tolist() for k, v in arms.items()}
                                                      for m, arms in scores.items()},
                      'paired_pp': dict(zip((f'{mode}/{m}' for mode, m in comparisons), intervals.tolist(), strict=True))}
    return out


def official_frames(paths, parser, roster):
    check_input(paths.spoken, DEV_RELEASE)
    archive = reader.read(paths.spoken)
    raw, acts = [], {}
    for row in roster['dialogues']:
        key = row['dialogue']
        log = archive[key.removeprefix('spokenwoz:')]['log']
        if transfer.fingerprint(t['text'] for t in log) != row['transcript_sha']:
            raise ValueError('The official dev transcript changed')
        dialogue, actions = transfer.dialogue(key.removeprefix('spokenwoz:'), log)
        if list(public_frames(dialogue, actions)) != row['turns']:
            raise ValueError('The official dev physical address eligibility changed')
        raw.append(dialogue)
        acts[key] = actions
    del archive
    _, digest = transfer.text_bundle(raw)
    if digest != roster['input_text_sha'] or sha(paths.official_features) != roster['embedding_sha']:
        raise ValueError('Official dev cache differs from the sealed MPNet input')
    vectors = reader.embedding(paths.official_features, digest, parser['weight_sha'])
    routes = parser['routes']
    return reader.frames(raw, acts, routes['vocab'], routes['places'], vectors, reader.frame_index(roster['dialogues']))


def run(paths):
    lock, checkpoint = paths.prior/'freeze.json', paths.prior/'model.joblib'
    old = reader.read(lock)
    split_file, rank_file = paths.split/'roster.json', paths.ranking/'roster.json'
    if (old['model'] != sha(checkpoint) or old['split'] != sha(split_file) or old['ranking'] != sha(rank_file)
            or old['ranking_freeze'] != sha(paths.ranking/'freeze.json') or old['parser'] != sha(reader.PARSER)
            or old['source'] != sha(transfer.__file__) or old['read_budget'] != 1 or old['noise'] != guard.NOISE):
        raise ValueError('The archived MPNet, supervised models or read protocol changed')
    split, rank, official = (reader.read(path) for path in (split_file, rank_file, paths.official_roster))
    partitions = {**split['cohorts'], 'ranking': rank['dialogues']}
    transfer.check_partitions(partitions)
    if partitions['fit'] != old['train']:
        raise ValueError('The checkpoint used different supervision')
    for previous in partitions.values():
        for field, source in (('dialogue', 'dialogue'), ('transcript_sha', 'transcript')):
            if {r[field] for r in official['dialogues']} & {r[source] for r in previous}:
                raise ValueError('The official dev shares IDs or transcripts with the archived fit or evaluation')
    parser, model = joblib.load(reader.PARSER), joblib.load(checkpoint)
    if (official['mpnet_sha'] != parser['weight_sha'] or official['dev_release_sha'] != DEV_RELEASE
            or len(official['dialogues']) != 55):
        raise ValueError('The original official dev receipt changed')
    paths.output.mkdir()
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'prior': sha(lock), 'model': sha(checkpoint), 'split': sha(split_file),
                         'ranking': sha(rank_file), 'official': sha(paths.official_roster), 'mpnet': parser['weight_sha'],
                         'read_budget': 1, 'noise': guard.NOISE, 'ci_family': reader.previous.FAMILY,
                         'modes': MODES, 'methods': METHODS, 'stage': STAGE})
    data = {'fresh': reader.corpus(paths.split, paths.cache, 'fresh', split, parser),
            'ranking': transfer.ranking_frames(paths, parser, rank['dialogues'], reader.read(paths.ranking/'freeze.json')['text_sha']),
            'official': official_frames(paths, parser, official)}
    outcomes, all_rows = {}, []
    for cohort, frames in data.items():
        prev = {}
        roster = official['dialogues'] if cohort == 'official' else partitions[cohort]
        if cohort != 'official':
            archive = reader.read(paths.prior/f'{cohort}.json')
            if archive['freeze'] != sha(lock):
                raise ValueError('The baseline predictions do not belong to the frozen model')
            prev = {tuple(r['key']): r for r in archive['records']}
        expected = {(r['dialogue'], t) for r in roster for t in r['turns']}
        rows = [evaluate(raw, model, parser, prev[raw.key] if prev else None) for raw in frames]
        if len(rows) != len(expected) or {row['key'] for row in rows} != expected:
            raise ValueError('The number of evaluated development cases changed')
        atomic_json(paths.output/f'{cohort}.json', {'freeze': sha(freeze), 'records': rows})
        outcomes[cohort] = summarize(rows)
        if cohort == 'official':
            distinct_ids = {r['dialogue'] for r in roster if not r['multiwoz_id_match']}
            outcomes['official_distinct'] = summarize([row for row in rows if row['key'][0] in distinct_ids])
        else:
            all_rows.extend(rows)
        print('Checked', cohort, len(rows), 'frames', flush=True)
    outcomes['archived_pooled'] = summarize(all_rows)
    atomic_json(paths.output/'results.json', {'freeze': sha(freeze), 'cohorts': outcomes})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'ranking', 'spoken', 'official_roster', 'official_features', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
