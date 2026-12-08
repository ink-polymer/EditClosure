"""Measure public venue candidate coverage at the original one-read budget."""

import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_venue_crossfit as cross
from .benchmark_edit_closure_venue_crossfit import support
from .edit_closure_entities import canonical
from .edit_closure_open_spans import visible_prefix


ARMS = ('latest', 'addressed_history', 'visible_literals')
text = support.repair.text
public = support.repair.public


def positive_mention(sentence, name):
    padded = f' {sentence} '
    needle = f' {name} '
    position = padded.rfind(needle)
    return position >= 0 and not text.witness.NEGATED.search(sentence[max(0, position - 45):position])


def extend(prefix, turn, fields, paid, current):
    """Ground each candidate in a visible line, retaining the old candidates and order."""
    visible = {t: canonical(line) for t, _, line in prefix if t <= turn}
    visible_lines = [visible[t] for t in sorted(visible, reverse=True)]
    supported = set()
    for name in current[0][0]:
        if name:
            last = next((line for line in visible_lines if text.witness.contains(line, name)), '')
            if positive_mention(last, name):
                supported.add(name)
    addressed, literals = [], []
    for domain, (scores, latest) in enumerate(current):
        legal = sorted((t for d, t in fields if d == domain and t < turn and (d, t) != paid
                        and t in visible), reverse=True)
        new = list(latest)
        for name, score in scores.items():
            if name not in supported or any(value == name for _, value, _ in latest):
                continue
            witness = next((t for t in legal if positive_mention(visible[t], name)), None)
            if witness is not None:
                new.append(((domain, witness), name, score))
        seen = {name for _, name, _ in new}
        extra = [(name, name, score) for name, score in scores.items() if name in supported and name not in seen]
        addressed.append((scores, tuple(new)))
        literals.append((scores, (*new, *extra)))
    return current, tuple(addressed), tuple(literals)


def closed_groups(row, base, scope):
    """Within a fixed edit mask, new bindings have disjoint address domains."""
    previous = public.output_function(base, row)
    options = []
    for i, (_, available) in enumerate(scope):
        edits = [(atom, name) for atom, name, _ in available
                 if previous[i] is not None and name != previous[i] and atom != row.field]
        if any(isinstance(atom, tuple) and atom[0] != i for atom, _ in edits):
            raise ValueError('Joint choice requires disjoint edited address domains')
        options.append(tuple(enumerate(edits, start=1)))
    for edited in product((False, True), repeat=3):
        fixed_slots = [base[i] for i, edit in enumerate(edited) if not edit] + list(base[3:])
        fixed = {atom: value for atom, value in fixed_slots if isinstance(atom, tuple)}
        groups = [tuple((j, (atom, val)) for j, (atom, val) in options[i] if fixed.get(atom, val) == val)
                  if edit else ((0, base[i]),) for i, edit in enumerate(edited)]
        if all(groups):
            yield groups


def select(groups, probability, rule, base):
    """Maximize the existing additive score with the original product tie order."""
    confidence, margin = rule
    best = (0., (0, 0, 0))
    choice = base
    for group in groups:
        ranked = []
        for i, pool in enumerate(group):
            if pool[0][0] == 0:
                ranked.append((0., 0, base[i]))
                continue
            older = probability[i, base[i][1]]
            best_slot = None
            for j, binding in pool:
                score = probability[i, binding[1]]
                candidate = score - older, -j, binding
                if score >= confidence and candidate[0] >= margin and (best_slot is None or candidate[:2] > best_slot[:2]):
                    best_slot = candidate
            if best_slot is None:
                break
            ranked.append(best_slot)
        if len(ranked) != 3:
            continue
        key = sum(r[0] for r in ranked), tuple(r[1] for r in ranked)
        if key > best:
            best = key
            choice = (*[r[-1] for r in ranked], *base[3:])
    return choice


def unchanged_endpoints(row, bindings, baseline, score, sources):
    world = public.closed(row, bindings)
    if world is None:
        raise ValueError('An independent venue choice did not close')
    values = public.values(row, world, sources)
    if (values[1] != score[1] or world.plan[3:] != baseline.plan[3:]
            or world.answer[3:] != baseline.answer[3:]):
        raise ValueError('A venue candidate changed a route endpoint or source')
    return float(values[0] - score[0])


def rewards(row, base, baseline, before, sources, scope, probability):
    groups = tuple(closed_groups(row, base, scope))
    selected = [unchanged_endpoints(row, select(groups, probability, rule, base), baseline, before, sources)
                for rule in support.RULES]
    # Within a fixed mask all edits are static and independent. Correctness
    # membership for each edited slot is sufficient to maximize exact success.
    ceiling = 0.
    for group in groups:
        venues = [max(pool, key=lambda option: option[1][1] in row.reference[i])[1]
                  for i, pool in enumerate(group)]
        ceiling = max(ceiling, unchanged_endpoints(row, (*venues, *base[3:]), baseline, before, sources))
    return selected, ceiling


def evaluate(frame, sources, saved, prefix, original, rankers, extractor, heads, model):
    _, turn = frame.key
    paid = saved['fields'][saved['controls']['frozen']]
    names, features = original.features(prefix)
    latest = text.candidates(prefix, turn, saved['fields'], paid, names,
                             [ranker.predict_proba(features)[:, 1] for ranker in rankers])
    scopes = extend(prefix, turn, saved['fields'], paid, latest)
    links = public.links(prefix, turn, saved['fields'], paid)
    active = text.propagation.active_links(prefix, turn, saved['fields'], links)
    names_by_slot = [{name for _, name, _ in choices} for _, choices in scopes[-1]]
    original_scores, scenarios = [], []
    parents = np.zeros((2, 2))
    for row in frame.scenarios:
        if row.field != paid or paid[1] >= turn:
            raise ValueError('A candidate changed the single legal read')
        frozen = public.closed(row, tuple(pool[0] for pool in row.pools))
        old = public.values(row, frozen, sources)
        original_scores.append(old)
        by_parent = []
        for p, same in enumerate((True, False)):
            (_, bound, _), _ = public.propose(row, links, same)
            (baseline, base, _), _ = text.propagation.propagate(row, bound, active)
            before = public.values(row, baseline, sources)
            parents[p] += before - old
            for i, name in enumerate(baseline.answer[:3]):
                if isinstance(name, str):
                    names_by_slot[i].add(name)
            by_parent.append((base, baseline, before))
        scenarios.append((row, by_parent))
    keys, matrix = support.design(names_by_slot, latest, prefix, turn, saved['fields'], paid)
    names, features = extractor.features(prefix)
    matrix[:, 3:5] = cross.score_columns(keys, names, [h.predict_proba(features)[:, 1] for h in heads])
    probability = dict(zip(keys, model.predict_proba(matrix)[:, 1], strict=True))
    gains = np.zeros((len(scopes), 2, len(support.RULES)))
    oracle = np.zeros((len(scopes), 2))
    clean_gains = np.zeros((len(scopes), 2, len(support.RULES)))
    clean_oracle = np.zeros((len(scopes), 2))
    for row, parents_for_read in scenarios:
        for p, (base, baseline, before) in enumerate(parents_for_read):
            for a, scope in enumerate(scopes):
                changes, maximum = rewards(row, base, baseline, before, sources, scope, probability)
                oracle[a, p] += maximum
                gains[a, p] += changes
                if row.clean is not None:
                    clean_gains[a, p] += changes
                    clean_oracle[a, p] = maximum
    return {'key': list(frame.key), 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(paid),
            'original': np.sum(original_scores, axis=0).tolist(), 'parent_changes': parents.tolist(),
            'candidate_counts': [[len(choices) for _, choices in scope] for scope in scopes],
            'oracle': oracle.tolist(), 'clean_oracle': clean_oracle.tolist(), 'gains': gains.tolist(),
            'clean_gains': clean_gains.tolist()}


def run(paths):
    archive = json.loads(paths.baseline.read_bytes())
    if (archive['implementation'] != sha(cross.__file__) or archive['reference'] != sha(paths.reference)
            or archive['venue_model'] != sha(paths.venues)):
        raise ValueError('Use the archived fold, model and read receipts')
    parser, *_ = text.expanded.models(paths.artifact)
    original = text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    receipts = joblib.load(paths.reference)['rows']
    training_reads = {r['key']: r for r in receipts['train']}
    raw = {d['dialogue_id']: d for d in text.old.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*text.old.read_split(paths.data, 'val')[0],
                                      *text.old.masked_development(paths.data)[0])}
    if {cross.source(key) for key in raw} & {cross.source(key) for key in dev}:
        raise ValueError('Training and development provenance overlaps')
    train = list(support.prepare(support.repair.fitting.fitting_rows(paths), raw, training_reads, original, rankers))
    if len(train) != archive['training_frames'] or {f.key for f, *_ in train} != training_reads.keys():
        raise ValueError('The training roster changed')
    folded, extractor, heads, folds, upstream = cross.upstream_frames(train, raw)
    models, n, correct = support.fit(folded)
    if (folds != archive['folds'] or upstream != archive['upstream']
            or [n, correct] != [archive['training_names'], archive['training_positive']]
            or cross.low_correct(folded) != archive['low_positive_counts'][2]):
        raise ValueError('The original fold and name supervision changed')
    controls = {tuple(r['key']): r for r in archive['records']}
    held = {r['key']: r for r in receipts['val']}
    records = []
    for frame, sources in support.repair.join.compile_rows(paths):
        dialogue, t = frame.key
        record = evaluate(frame, sources, held[frame.key], visible_prefix(dev[dialogue], t), original, rankers,
                          extractor, heads, models['public_history'])
        known = controls.pop(frame.key)
        if (any(record[k] != known[k] for k in ('key', 'read', 'section', 'endpoints', 'original', 'parent_changes'))
                or record['oracle'][0] != known['oracle'] or record['gains'][0] != known['out_of_fold']):
            raise ValueError(f'The latest-history control changed for {frame.key}')
        records.append(record)
    if controls or len(records) != len(held):
        raise ValueError('Development roster changed')
    atomic_json(paths.output, {'arms': ARMS, 'rules': support.RULES, 'parents': text.PARENTS, 'records': records,
                               'training_frames': len(train), 'training_names': n, 'training_positive': correct,
                               'implementation': sha(__file__), 'baseline': sha(paths.baseline),
                               'reference': sha(paths.reference), 'venue_model': sha(paths.venues)})
    print('verified three nested candidate scopes on', len(records), 'development frames', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                 'venues', 'reference', 'baseline', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
