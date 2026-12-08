"""Predict relative venue references from causal dialogue text and a frozen decoder."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import re

import joblib
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_venue_commitment as previous
from .edit_closure_entities import VENUES, canonical, release_values
from .edit_closure_open_replan import materialize


route, public, venue, alias = previous.route, previous.public, previous.venue, previous.alias
history, directed, paid, text, support, cross = (previous.history, previous.directed, previous.paid, previous.text,
                                                previous.support, previous.cross)
CLASSES = ('text', 'flat', 'factorized')
SETTINGS = tuple(product(CLASSES, (.35, .55, .75)))
RELATION = re.compile(r'\b(?:near(?:by)?|around|next to|close to|surrounding|walking distance)\b', re.I)
REQUEST = re.compile(r'\b(?:find|look for|recommend|suggest|looking for|show|help|want|would like|which|are there|is there)\b', re.I)
CONSTRAINT = re.compile(r'\b(?:rated|rating|price|score|points|hours?|cost|per capita|fee|free|tickets?|fare|dishes)\b', re.I)
KINDS = tuple(re.compile(r'\b(?:' + p + r')\b', re.I) for p in (
    'hotel|hotels|hostel|guest house|accommodation|place to stay',
    'restaurant|restaurants|dining|food|meal|per capita|dishes',
    'attraction|attractions|scenic spot|scenic spots|museum|sightseeing|gallery|park|tickets?',
    'taxi|cab|(?:book|take|call) (?:a |the )?car|license plate',
))
LABEL = re.compile(r'appearing in (hotels|restaurants|attractions) near id ([1-9][0-9]*)')
POS_WEIGHT = 8.


def relation_id(names, slot):
    plural = VENUES[slot] + 's'
    values = {int(m[2]) for name in names if (m := LABEL.fullmatch(name)) and m[1] == plural}
    if len(values) > 1:
        raise ValueError('A venue slot has more than one relative reference label')
    return next(iter(values), 0)


def lexical_features(prefix, slot):
    out = {f'slot={slot}': 1.}
    for group, sentence in enumerate(reversed([t for _, _, t in prefix[-3:]])):
        words = canonical(sentence).split()
        scope = f'{slot}:{group}:'
        out.update({scope + w: 1. for w in words})
        out.update({scope + a + ' ' + b: 1. for a, b in zip(words, words[1:])})
    return out


def structure(prefix, slot, extractor):
    current = prefix[-1][2]
    first = {}
    for _, user, line in prefix[:-1]:
        if user and (REQUEST.search(line) or CONSTRAINT.search(line)):
            mentioned = sorted((m.start(), i) for i, expr in enumerate(KINDS) if (m := expr.search(line)))
            for _, i in mentioned:
                if i not in first:
                    first[i] = len(first) + 1
    prior = [raw for _, user, raw in prefix[:-1] if user]
    relation = list(RELATION.finditer(current))
    left, right = (current[:relation[-1].start()], current[relation[-1].end():]) if relation else (current, '')
    typed = previous.typed_mentions(extractor, right)
    flags = {f'{slot}:relation': bool(relation), f'{slot}:request': bool(REQUEST.search(current)),
             f'{slot}:has_constraint': bool(CONSTRAINT.search(current)), f'{slot}:relative_query_with_constraint':
                 bool(relation and (CONSTRAINT.search(current) or REQUEST.search(current))),
             f'{slot}:prefix_length': np.log1p(len(prefix)), f'{slot}:prior_relation': any(RELATION.search(t) for t in prior[-2:]),
             f'{slot}:requested_domain': bool(KINDS[slot].search(left))}
    for i, expr in enumerate(KINDS):
        match = bool(expr.search(right)) or (i < len(typed) and bool(typed[i]))
        flags[f'{slot}:anchor={i}'] = match
        if match:
            flags[f'{slot}:anchor={i}:seen_id={first.get(i, 0)}'] = True
        if i in first:
            flags[f'{slot}:intro_order:{i}={first[i]}'] = True
    return flags


def features(prefix, extractor):
    plain = [lexical_features(prefix, d) for d in range(3)]
    extra = [dict(f, **structure(prefix, d, extractor)) for d, f in enumerate(plain)]
    return plain, extra


def fit_relative(receipts, raw, extractor):
    base, linked, labels = [], [], []
    for (key, turn) in sorted(receipts):
        d = raw[key]
        prefix = directed.visible_prefix(d, turn)
        lexical, structural = features(prefix, extractor)
        base.extend(lexical)
        linked.extend(structural)
        labels.extend(relation_id(r, i) for i, r in enumerate(release_values(d['turns'][turn])[:3]))
    labels = np.array(labels)
    enabled = labels > 0
    if len(np.unique(labels[enabled])) < 2:
        raise ValueError('The matching supervision must contain different relative IDs')
    v0, v1 = DictVectorizer(), DictVectorizer()
    x0, x1 = v0.fit_transform(base), v1.fit_transform(linked)
    weights = np.where(enabled, POS_WEIGHT, 1.)
    def train(x, y, w=None):
        return LogisticRegression(C=.65, max_iter=250, random_state=3851).fit(x, y, sample_weight=w)
    models = (v0, v1, train(x0, labels, weights), train(x1, labels, weights),
              train(x1, enabled, weights), train(x1[enabled], labels[enabled]))
    return models, {str(k): int(v) for k, v in sorted(Counter(labels).items())}


def unweight(probability, classes):
    adjusted = probability / np.where(np.asarray(classes) > 0, POS_WEIGHT, 1.)
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def propose(prefix, extractor, models):
    v0, v1, text_model, flat, event, identifier = models
    plain, linked = features(prefix, extractor)
    x0, x1 = v0.transform(plain), v1.transform(linked)
    active = unweight(event.predict_proba(x1), event.classes_)[:, 1]
    by_mode = (unweight(text_model.predict_proba(x0), text_model.classes_),
               unweight(flat.predict_proba(x1), flat.classes_),
               np.column_stack((1. - active, active[:, None] * identifier.predict_proba(x1))))
    classes = (text_model.classes_, flat.classes_, np.r_[0, identifier.classes_])
    predictions = {}
    for mode, classes, probability in zip(CLASSES, classes, by_mode, strict=True):
        best = probability.argmax(axis=1)
        predictions[mode] = tuple((int(classes[i]), float(p[i])) for i, p in zip(best, probability, strict=True))
    return predictions


def suggestions(prediction, turn, threshold):
    return tuple((turn, f'appearing in {VENUES[i]}s near id {identifier}') if identifier and confidence >= threshold else None
                 for i, (identifier, confidence) in enumerate(prediction))


def branches(frame, prefix, receipt, original, rankers, extractor, heads, model):
    _, turn = frame.key
    fields = receipt['fields']
    addr = fields[receipt['controls']['frozen']]
    guarded = route.taxi_prefix(prefix)
    peers = route.peer_names(guarded, turn, fields, addr, original)
    context = route.route_context(prefix, guarded, fields, turn, addr, original)
    proofs = alias.public_aliases(prefix, fields, addr, turn, {p[2][1] for p in peers.values() if p[1] is None and p[2]}, original)
    names, matrix = original.features(prefix)
    scope = text.candidates(prefix, turn, fields, addr, names, [m.predict_proba(matrix)[:, 1] for m in rankers])
    all_names = [{n for _, n, _ in pool} for _, pool in scope]
    rows = []
    for row in frame.scenarios:
        if row.field != addr or addr[1] >= turn:
            raise ValueError('Expected the original single read')
        world, bound, _ = route.joint.route_variants(row, *context)[3]
        for i, name in enumerate(world.answer[:3]):
            if isinstance(name, str):
                all_names[i].add(name)
        rows.append((row, bound))
    keys, view = support.design(all_names, scope, prefix, turn, fields, addr)
    names, matrix = extractor.features(prefix)
    view[:, 3:5] = cross.score_columns(keys, names, [h.predict_proba(matrix)[:, 1] for h in heads])
    probability = dict(zip(keys, model.predict_proba(view)[:, 1], strict=True))
    accepted = previous.commitments(prefix, original, True)
    for row, bound in rows:
        chosen = history.select(history.closed_groups(row, bound, scope), probability, route.joint.RULE, bound)
        initial = public.closed(row, chosen)
        split = frozenset(row.alternatives)
        used, events = set(), []
        for observed, (role, link, literal) in sorted(peers.items()):
            if observed not in split and observed != row.clean:
                continue
            event = paid.subcase(row, observed, split)
            world = route.coupled(event, initial, observed, role, link or literal, True)
            answer = materialize(world, row.field, observed)
            if link is None and literal is not None and answer[3 + role] == observed and answer[4 - role] == literal[1]:
                options = proofs[literal[1]]
                address = alias.address_options(event, initial, world, observed, role, options)[-1]
                world = alias.restore(event, world, observed, role, address, options)
            events.append((event, world))
            used.add(observed)
        remaining = tuple(value for value in row.alternatives if value not in used)
        clean = row.clean if row.clean not in used else None
        weight = (1. - paid.RATE) * (clean is not None) + paid.RATE * len(remaining) / row.alphabet
        if weight:
            events.append((replace(row, alternatives=remaining, clean=clean, weight=weight), initial))
        if abs(sum(r.weight for r, _ in events) - row.weight) > 1e-12:
            raise ValueError('Response-class mass changed')
        for event, baseline in events:
            yield event, previous.patch(event, baseline, accepted, fields, prefix, turn)


def evaluate(frame, sources, prefix, receipt, original, rankers, extractor, heads, model, relative):
    _, turn = frame.key
    fields = receipt['fields']
    predictions = propose(prefix, original, relative)
    choices = [suggestions(predictions[name], turn, threshold) for name, threshold in SETTINGS]
    base, upper = np.zeros(2), np.zeros(2)
    results, changed = np.zeros((len(choices), 2)), np.zeros(len(choices))
    clean, labels = None, None
    for row, before in branches(frame, prefix, receipt, original, rankers, extractor, heads, model):
        control = public.values(row, before, sources)
        worlds = [previous.patch(row, before, a, fields, prefix, turn) if any(a) else before for a in choices]
        scores = np.asarray([public.values(row, w, sources) for w in worlds])
        np.testing.assert_allclose(scores[:, 1], control[1], atol=1e-12, rtol=0.)
        base += control
        results += scores
        upper += np.maximum(control, scores.max(axis=0))
        changed += row.weight * np.asarray([w.answer != before.answer or w.plan != before.plan for w in worlds])
        if row.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate clean observation')
            clean = [list(venue.mistakes(row, w)) for w in (before, *worlds)]
            labels = [relation_id(r, i) for i, r in enumerate(row.reference[:3])]
    if clean is None:
        raise ValueError('Missing clean response')
    return {'key': list(frame.key), 'section': frame.section, 'endpoints': frame.endpoints,
            'read': list(fields[receipt['controls']['frozen']]), 'baseline': base.tolist(), 'values': results.tolist(),
            'oracle': upper.tolist(), 'changed': changed.tolist(), 'clean': clean, 'predictions': predictions, 'labels': labels}


def run(paths):
    baseline, folded = (json.loads(p.read_bytes()) for p in (paths.baseline, paths.training))
    if (baseline['implementation'] != sha(previous.__file__) or baseline['reference'] != sha(paths.reference)
            or baseline['training'] != sha(paths.training) or folded['implementation'] != sha(cross.__file__)
            or folded['venue_model'] != sha(paths.venues)):
        raise ValueError('Expected the original confirmed venue and fitting controls')
    parser, *_ = public.expanded.models(paths.artifact)
    original = text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    receipts = joblib.load(paths.reference)['rows']
    train = {d['dialogue_id']: d for d in text.old.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*text.old.read_split(paths.data, 'val')[0], *text.old.masked_development(paths.data)[0])}
    if {cross.source(k) for k in train} & {cross.source(k) for k in dev}:
        raise ValueError('Fitting would reuse a development dialogue')
    saved = {r['key']: r for r in receipts['train']}
    relative, counts = fit_relative(saved, train, original)
    print('Relative head supervision', counts, flush=True)
    batch = list(support.prepare(support.repair.fitting.fitting_rows(paths), train, saved, original, rankers))
    if {r.key for r, *_ in batch} != saved.keys() or len(batch) != folded['training_frames']:
        raise ValueError('The original training roster changed')
    fitted, extractor, heads, folds, upstream = cross.upstream_frames(batch, train)
    models, n, pos = support.fit(fitted)
    if [n, pos] != [folded['training_names'], folded['training_positive']] or folds != folded['folds'] or upstream != folded['upstream']:
        raise ValueError('The original name supervision changed')
    receipts = {r['key']: r for r in receipts['val']}
    archived = {tuple(r['key']): r for r in baseline['records']}
    rows = []
    for frame, sources in venue.join.compile_rows(paths):
        key, t = frame.key
        r = evaluate(frame, sources, directed.visible_prefix(dev[key], t), receipts.pop(frame.key), original, rankers,
                     extractor, heads, models['public_history'], relative)
        old = archived.pop(frame.key)
        if any(r[k] != old[k] for k in ('key', 'section', 'read', 'endpoints')) or r['clean'][0] != old['clean'][-1]:
            raise ValueError('The original confirmed venue output changed')
        np.testing.assert_allclose(r['baseline'], old['values'][-1], rtol=0., atol=1e-12)
        rows.append(r)
    if archived or receipts:
        raise ValueError('A development frame was omitted')
    atomic_json(paths.output, {'records': rows, 'settings': SETTINGS, 'counts': counts, 'implementation': sha(__file__),
                               'baseline': sha(paths.baseline), 'training': sha(paths.training), 'reference': sha(paths.reference),
                               'training_names': n, 'training_positive': pos, 'training_frames': len(batch)})
    print('Matched venue baseline in', len(rows), 'development frames', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                'venues', 'reference', 'baseline', 'training', 'output'):
        cli.add_argument('--' + key.replace('_', '-'), dest=key, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
