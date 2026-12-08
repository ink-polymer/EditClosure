"""Recover a public venue choice from an explicit commitment to a previous offer."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import re

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_post_route_venues as post
from .edit_closure_entities import NULLS, VENUE_REFERENCES, canonical
from .edit_closure_open_replan import materialize
from .edit_closure_venue_evidence import OFFER


alias, route, public, venue = post.previous, post.route, post.public, post.venue
history, directed, paid, text, support, cross = post.history, post.directed, post.paid, post.text, post.support, post.cross
ARMS = ('explicit', 'unique_alias')
COMMIT = re.compile(r"\b(?:then (?:go|visit)|(?:i(?:'ll| will)|let's) (?:go|visit|book|take|choose)|(?:i choose|i pick))\s+(?:to\s+)?(.+)", re.I)
END = re.compile(r'[,.!?;]|\b(?:can you|could you|please tell|do you|where is|what is)\b', re.I)
GENERIC = frozenset('a an the at in to one this that place hotel restaurant attraction spot for me it'.split())


def typed_mentions(extractor, line):
    sentence = canonical(line)
    typed = {i for i, pattern in enumerate(VENUE_REFERENCES) if pattern.search(sentence)}
    result = [set(), set(), set()]
    for name, *_ in extractor.mentions(line):
        known = {i for i, counts in enumerate(extractor.venue_counts) if counts.get(name, 0)}
        if not known and name not in extractor.place_names:
            continue
        use = known if len(known) == 1 else typed & known if known else typed
        if len(use) == 1 and history.positive_mention(sentence, name):
            result[next(iter(use))].add(name)
    return result


def commitments(prefix, extractor, use_alias):
    accepted = [None] * 3
    offer = None
    for t, user, line in prefix:
        sentence = canonical(line)
        available = typed_mentions(extractor, line)
        if not user:
            offer = (t, available) if OFFER.search(line) and any(available) else None
            continue
        for i, item in enumerate(accepted):
            if item is not None and ((text.witness.contains(sentence, item[1]) and
                                      not history.positive_mention(sentence, item[1])) or available[i] - {item[1]}):
                accepted[i] = None
        action = COMMIT.search(line)
        if action and not directed.TAXI.search(line) and not directed.witness.CAR.search(line):
            phrase = END.split(action[1].strip(), maxsplit=1)[0]
            named = typed_mentions(extractor, phrase)
            if sum(map(len, named)) == 1:
                i = next(k for k, values in enumerate(named) if values)
                accepted[i] = t, next(iter(named[i]))
            elif use_alias and not any(named) and offer is not None:
                stamp, options = offer
                words = set(canonical(phrase).split()) - GENERIC
                hits = [(i, name) for i, group in enumerate(options) for name in group if words & set(name.split())]
                if len(hits) == 1:
                    i, name = hits[0]
                    accepted[i] = stamp, name
        # A generic confirmation can refer only to the immediately preceding system offer.
        offer = None
    end = prefix[-1][0]
    return tuple(item if item is not None and end - item[0] <= 6 else None for item in accepted)


def patch(row, world, accepted, fields, prefix, turn):
    initial = post.bindings(row, world)
    symbol = public.output_function(initial, row)
    lines = {t: canonical(line) for t, _, line in prefix if t < turn}
    options = []
    for i, choice in enumerate(accepted):
        if choice is None or symbol[i] is None or choice[1] == symbol[i]:
            options.append((initial[i],))
            continue
        _, name = choice
        addresses = [h for h in fields if h[0] == i and h != row.field and history.positive_mention(lines.get(h[1], ''), name)]
        field = max(addresses, key=lambda h: h[1]) if addresses else name
        options.append((initial[i], (field, name)))
    worlds = []
    for places in product(*options):
        bound = (*places, *initial[3:])
        result = public.closed(row, bound)
        if result is not None:
            if result.plan[3:] != world.plan[3:] or result.answer[3:] != world.answer[3:]:
                raise ValueError('A venue commitment changed a frozen COPY endpoint')
            worlds.append((sum(a != b for a, b in zip(places, initial[:3], strict=True)), result))
    return max(worlds, key=lambda item: item[0])[1]


def audit(row, baseline, scope, prefix, alternatives):
    initial = post.bindings(row, baseline)
    wrong = [i for i, (_, value) in enumerate(initial[:3]) if value not in row.reference[i]]
    if not wrong or any(v not in gold for (_, v), gold in zip(initial[3:], row.reference[3:], strict=True)):
        return None
    lines = [canonical(line) for _, _, line in prefix]
    visible = all(any(text.witness.contains(line, name) for line in lines for name in row.reference[i] - NULLS) for i in wrong)
    groups = tuple(history.closed_groups(row, initial, scope))
    in_menu = all(any(name in row.reference[i] for _, name, _ in scope[i][1]) for i in wrong)
    closes = any(all(any(value in row.reference[i] for _, (_, value) in group[i]) for i in range(3)) for group in groups)
    stage = ('available_and_closed' if closes else 'blocked_by_closure' if in_menu else
             'visible_outside_menu' if visible else 'missing_exact_public_name')
    return {'wrong_slots': wrong, 'status': stage, 'all_names_visible': visible,
            'relative_label': any(any(re.search(r'\bnear id \d+\b', n) for n in row.reference[i]) for i in wrong),
            'has_null_label': any(bool(row.reference[i] & NULLS) for i in wrong),
            'commitment_correct': [all(answer[i] in row.reference[i] for i in wrong)
                                   for answer in (materialize(w, row.field, row.response) for w in alternatives)]}


def evaluate(frame, sources, prefix, receipt, original, rankers, extractor, heads, model):
    _, turn = frame.key
    fields = receipt['fields']
    addr = fields[receipt['controls']['frozen']]
    guarded = route.taxi_prefix(prefix)
    peers = route.peer_names(guarded, turn, fields, addr, original)
    context = route.route_context(prefix, guarded, fields, turn, addr, original)
    proofs = alias.public_aliases(prefix, fields, addr, turn, {p[2][1] for p in peers.values() if p[1] is None and p[2]}, original)
    names, x = original.features(prefix)
    scope = text.candidates(prefix, turn, fields, addr, names, [m.predict_proba(x)[:, 1] for m in rankers])
    supported_names = [{name for _, name, _ in choices} for _, choices in scope]
    prepared = []
    for row in frame.scenarios:
        if row.field != addr or addr[1] >= turn:
            raise ValueError('The original read address changed')
        world, bound, _ = route.joint.route_variants(row, *context)[3]
        for i, name in enumerate(world.answer[:3]):
            if isinstance(name, str):
                supported_names[i].add(name)
        prepared.append((row, bound))
    keys, design = support.design(supported_names, scope, prefix, turn, fields, addr)
    names, x = extractor.features(prefix)
    design[:, 3:5] = cross.score_columns(keys, names, [h.predict_proba(x)[:, 1] for h in heads])
    probability = dict(zip(keys, model.predict_proba(design)[:, 1], strict=True))
    accepted = [commitments(prefix, original, mode == 'unique_alias') for mode in ARMS]
    base, upper = np.zeros(2), np.zeros(2)
    values, changed = np.zeros((len(ARMS), 2)), np.zeros(len(ARMS))
    clean, diagnosis = None, None
    for row, bound in prepared:
        chosen = history.select(history.closed_groups(row, bound, scope), probability, route.joint.RULE, bound)
        initial = public.closed(row, chosen)
        noise = frozenset(row.alternatives)
        branches, handled = [], set()
        for observed, (role, link, literal) in sorted(peers.items()):
            if observed not in noise and observed != row.clean:
                continue
            event = paid.subcase(row, observed, noise)
            revised = route.coupled(event, initial, observed, role, link or literal, True)
            answer = materialize(revised, row.field, observed)
            if link is None and literal is not None and answer[3 + role] == observed and answer[4 - role] == literal[1]:
                options = proofs[literal[1]]
                address = alias.address_options(event, initial, revised, observed, role, options)[-1]
                revised = alias.restore(event, revised, observed, role, address, options)
            branches.append((event, revised))
            handled.add(observed)
        remaining = tuple(n for n in row.alternatives if n not in handled)
        clean_left = row.clean if row.clean not in handled else None
        mass = (1. - paid.RATE) * (clean_left is not None) + paid.RATE * len(remaining) / row.alphabet
        if mass:
            branches.append((replace(row, clean=clean_left, alternatives=remaining, weight=mass), initial))
        if abs(sum(event.weight for event, _ in branches) - row.weight) > 1e-12:
            raise ValueError('Response mass changed')
        for event, original_plan in branches:
            worlds = [patch(event, original_plan, a, fields, prefix, turn) for a in accepted]
            old = public.values(event, original_plan, sources)
            scores = np.asarray([public.values(event, w, sources) for w in worlds])
            np.testing.assert_allclose(scores[:, 1], old[1], rtol=0., atol=1e-12)
            base += old
            values += scores
            upper += np.maximum(old, scores.max(axis=0))
            changed += event.weight * np.asarray([w.plan != original_plan.plan or w.answer != original_plan.answer for w in worlds])
            if event.clean is not None:
                if clean is not None:
                    raise ValueError('More than one clean response')
                clean = [list(venue.mistakes(event, w)) for w in (original_plan, *worlds)]
                clean_event = paid.subcase(event, event.clean, event.alternatives)
                diagnosis = audit(clean_event, original_plan, scope, prefix, worlds)
    if clean is None:
        raise ValueError('The clean evaluation branch is missing')
    return {'key': list(frame.key), 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(addr),
            'baseline': base.tolist(), 'values': values.tolist(), 'clean': clean, 'oracle': upper.tolist(),
            'changed_mass': changed.tolist(), 'diagnosis': diagnosis, 'commitments': [sum(a is not None for a in v) for v in accepted]}


def run(paths):
    baseline, training = (json.loads(p.read_bytes()) for p in (paths.baseline, paths.training))
    if (baseline['implementation'] != sha(post.__file__) or baseline['reference'] != sha(paths.reference)
            or baseline['training'] != sha(paths.training) or training['implementation'] != sha(cross.__file__)
            or training['venue_model'] != sha(paths.venues)):
        raise ValueError('Use the saved post-route decoder and name supervision')
    parser, *_ = public.expanded.models(paths.artifact)
    original = text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    reads = joblib.load(paths.reference)['rows']
    train = {d['dialogue_id']: d for d in text.old.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*text.old.read_split(paths.data, 'val')[0], *text.old.masked_development(paths.data)[0])}
    if {cross.source(k) for k in train} & {cross.source(k) for k in dev}:
        raise ValueError('Training and development overlap')
    receipts = {r['key']: r for r in reads['train']}
    rows = list(support.prepare(support.repair.fitting.fitting_rows(paths), train, receipts, original, rankers))
    batch, extractor, heads, folds, upstream = cross.upstream_frames(rows, train)
    models, n, pos = support.fit(batch)
    if ({r.key for r, *_ in rows} != receipts.keys() or len(rows) != training['training_frames'] or
            [n, pos] != [training['training_names'], training['training_positive']] or
            folds != training['folds'] or upstream != training['upstream']):
        raise ValueError('The matching training roster changed')
    saved = {r['key']: r for r in reads['val']}
    expected = {tuple(r['key']): r for r in baseline['records']}
    collected = []
    for frame, sources in venue.join.compile_rows(paths):
        d, t = frame.key
        row = evaluate(frame, sources, directed.visible_prefix(dev[d], t), saved.pop(frame.key), original, rankers,
                       extractor, heads, models['public_history'])
        previous = expected.pop(frame.key)
        assert row['clean'][0] == previous['clean'][0]
        assert all(row[k] == previous[k] for k in ('key', 'section', 'read', 'endpoints'))
        np.testing.assert_allclose(row['baseline'], previous['baseline'], rtol=0., atol=1e-12)
        collected.append(row)
    if saved or expected:
        raise ValueError('A development frame was omitted')
    atomic_json(paths.output, {'records': collected, 'arms': ARMS, 'implementation': sha(__file__), 'baseline': sha(paths.baseline),
                               'reference': sha(paths.reference), 'training': sha(paths.training), 'training_frames': len(rows),
                               'training_names': n, 'training_positive': pos})
    print('Replayed the matched route and venue decoder on', len(collected), 'development frames', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
              'venues', 'reference', 'baseline', 'training', 'output'):
        p.add_argument('--' + k.replace('_', '-'), dest=k, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output path')
    run(args)
