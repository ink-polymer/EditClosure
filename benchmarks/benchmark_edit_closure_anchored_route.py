"""Use the paid name to constrain the other endpoint of a taxi request."""

import argparse
import json
from pathlib import Path
import re

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_paid_endpoints as paid
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import ENTITY_END


joint = paid.joint
public, venue, history, directed = paid.public, paid.venue, paid.history, paid.directed
text, support, cross = paid.text, paid.support, paid.cross
ARMS = ('transport_guard', 'anchored_address', 'anchored_name', 'complete_pair')
MODES = r'taxi|taxis|cab|cabs|car|cars|subway|metro|train|railway|tram|bus|buses|light rail'
CHOSEN_MODE = re.compile(r'\b(?:take|taking|took|ride|riding|rode|catch|board|use|by|via)\s+(?:the\s+|a\s+|an\s+)?(' + MODES + r')\b', re.I)
TAXI_MODES = {'taxi', 'taxis', 'cab', 'cabs', 'car', 'cars'}
PICKUP_AT = re.compile(r'(\b(?:take|taking|took|caught|boarded)\s+(?:a\s+|the\s+)?(?:taxi|cab|car))\s+at\b', re.I)
GO_TO = re.compile(r'\s+and\s+(?:went|go|going|headed|head)\s+to\b', re.I)


def taxi_prefix(prefix):
    """Mask a user's route-control role when another transport was explicitly chosen."""
    filtered = []
    for stamp, user, line in prefix:
        modes = list(CHOSEN_MODE.finditer(line)) if user else []
        cancels_taxi = directed.witness.NEGATION.search(line) and (directed.TAXI.search(line) or directed.witness.CAR.search(line))
        if modes and not cancels_taxi and all(m[1].casefold() not in TAXI_MODES for m in modes):
            user = False
        filtered.append((stamp, user, line))
    return tuple(filtered)


def peer_names(prefix, turn, fields, address, extractor):
    """Find directed partners in one active taxi utterance containing the paid name."""
    normalized = []
    for t, user, line in prefix:
        if user:
            line, changed = PICKUP_AT.subn(r'\1 from', line)
            if changed:
                line = GO_TO.sub(' to', line, count=1)
        normalized.append((t, user, line))
    request = directed.witness.request(tuple(normalized), turn)
    if request is None:
        return {}
    stamp, route = request
    mentions = tuple((t, user and t == stamp, line) for t, user, line in normalized)
    exact = paid.paid_names(mentions, turn, address, extractor)
    links = directed.grounding(mentions, turn, fields, address, extractor)
    out = {}
    for name, role in exact.items():
        anchor = route[role]
        if name != anchor and not directed.prefix_match(name, anchor):
            continue
        other = route[1 - role]
        link = links[1 - role]
        if link is not None and not (link[1] == other or directed.prefix_match(link[1], other)
                                     or directed.prefix_match(other, link[1])):
            link = None
        distinguished = other != name and other != anchor
        strong_name = other in extractor.place_names or (len(other.split()) >= 2 and other.split()[-1] in ENTITY_END)
        literal = (other, other) if distinguished and strong_name else None
        if link is not None or literal is not None:
            out[name] = role, link, literal
    return out


def coupled(row, world, observed, role, peer, fill_anchor=False):
    """Check one paid anchor and one independently proposed peer in a closed edit."""
    if peer is None:
        return world
    anchor_slot, target_slot = 3 + role, 4 - role
    answer = materialize(world, row.field, observed)
    start = world
    if answer[anchor_slot] != observed:
        if not fill_anchor:
            return world
        start = paid.patch(row, world, observed, role, None, 'all_witnessed')
        answer = materialize(start, row.field, observed)
        if answer[anchor_slot] != observed:
            return world
    if peer[0] == row.field or peer[1] == observed:
        return world
    if answer[target_slot] == peer[1] and isinstance(start.plan[target_slot], tuple):
        return start
    bindings = list(zip(start.plan, answer, strict=True))
    bindings[target_slot] = peer
    result = public.closed(row, bindings)
    if result is None:
        return world
    actual = materialize(result, row.field, observed)
    if actual[:3] != answer[:3] or actual[anchor_slot] != observed or actual[target_slot] != peer[1]:
        raise ValueError('The peer edit violated the anchored state')
    return result


def route_context(prefix, route_prefix, fields, turn, address, extractor):
    paired = public.links(route_prefix, turn, fields, address)
    split = directed.grounding(route_prefix, turn, fields, address, extractor)
    old_active = venue.active_links(prefix, turn, fields, paired)
    new_active = venue.active_links(prefix, turn, fields, split)
    return paired, split, old_active, new_active


def score(frame, sources, prefix, receipt, original, rankers, extractor, heads, model):
    _, turn = frame.key
    fields = receipt['fields']
    address = fields[receipt['controls']['frozen']]
    guarded = taxi_prefix(prefix)
    paired = peer_names(guarded, turn, fields, address, original)
    contexts = [route_context(prefix, view, fields, turn, address, original) for view in (prefix, guarded)]
    names, features = original.features(prefix)
    scope = text.candidates(prefix, turn, fields, address, names, [r.predict_proba(features)[:, 1] for r in rankers])
    names_by_slot = [{name for _, name, _ in choices} for _, choices in scope]
    prepared = []
    for row in frame.scenarios:
        if row.field != address or address[1] >= turn:
            raise ValueError('Expected one original legal read')
        variants = [joint.route_variants(row, *context)[3] for context in contexts]
        for world, _, _ in variants:
            for i, name in enumerate(world.answer[:3]):
                if isinstance(name, str):
                    names_by_slot[i].add(name)
        prepared.append((row, variants))
    keys, matrix = support.design(names_by_slot, scope, prefix, turn, fields, address)
    names, features = extractor.features(prefix)
    matrix[:, 3:5] = cross.score_columns(keys, names, [h.predict_proba(features)[:, 1] for h in heads])
    probability = dict(zip(keys, model.predict_proba(matrix)[:, 1], strict=True))
    base = np.zeros(2)
    values = np.zeros((len(ARMS), 2))
    clean_before = clean_guard = clean_after = None
    opportunity = np.zeros(2)
    edited = np.zeros(len(ARMS) - 1)
    for row, variants in prepared:
        fitted = []
        for world, bound, _ in variants:
            choices = history.closed_groups(row, bound, scope)
            selected = history.select(choices, probability, joint.RULE, bound)
            fit = public.closed(row, selected)
            before = public.values(row, world, sources)
            history.unchanged_endpoints(row, selected, world, before, sources)
            fitted.append(fit)
        baseline, protected = fitted
        base += public.values(row, baseline, sources)
        values += public.values(row, protected, sources)
        if row.clean is not None:
            if clean_before is not None:
                raise ValueError('Duplicate clean observation')
            clean_before = list(venue.mistakes(row, baseline))
            clean_guard = list(venue.mistakes(row, protected))
            clean_after = [clean_guard] * (len(ARMS) - 1)
        noise = frozenset(row.alternatives)
        for observed, (role, link, literal) in sorted(paired.items()):
            if observed not in noise and observed != row.clean:
                continue
            event = paid.subcase(row, observed, noise)
            previous = public.values(event, protected, sources)
            changes = []
            for j, (candidate, fill) in enumerate(((link, False), (link or literal, False), (link or literal, True))):
                idea = coupled(event, protected, observed, role, candidate, fill)
                outcome = public.values(event, idea, sources) - previous
                changes.append(outcome)
                values[j + 1] += outcome
                if idea is not protected:
                    edited[j] += event.weight
                if event.clean is not None:
                    clean_after[j] = list(venue.mistakes(event, idea))
            opportunity += np.maximum(0., np.max(changes, axis=0))
    if clean_before is None:
        raise ValueError('Missing clean observation')
    return {'key': list(frame.key), 'section': frame.section, 'read': list(address), 'endpoints': frame.endpoints,
            'baseline': base.tolist(), 'values': values.tolist(), 'clean_before': clean_before,
            'clean_after': [clean_guard, *clean_after], 'route_excluded': int(sum(a[1] and not b[1] for a, b in zip(prefix, guarded, strict=True))),
            'licensed_peer_count': len(paired), 'edit_mass': edited.tolist(), 'opportunity': opportunity.tolist()}


def run(paths):
    old = json.loads(paths.baseline.read_bytes())
    training = json.loads(paths.training.read_bytes())
    if (old['reference'] != sha(paths.reference) or old['implementation'] != sha(joint.__file__)
            or old['baseline'] != sha(paths.training) or training['venue_model'] != sha(paths.venues)
            or training['implementation'] != sha(cross.__file__)):
        raise ValueError('Expected the composed and folded control archive')
    parser, *_ = public.expanded.models(paths.artifact)
    original = text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    fields = joblib.load(paths.reference)['rows']
    training_receipts = {r['key']: r for r in fields['train']}
    train = {d['dialogue_id']: d for d in text.old.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*text.old.read_split(paths.data, 'val')[0], *text.old.masked_development(paths.data)[0])}
    if {cross.source(k) for k in train} & {cross.source(k) for k in dev}:
        raise ValueError('Development shares a raw source with training')
    fitted = list(support.prepare(support.repair.fitting.fitting_rows(paths), train, training_receipts, original, rankers))
    if len(fitted) != old['training_frames'] or {f.key for f, *_ in fitted} != training_receipts.keys():
        raise ValueError('The supervised training frames changed')
    batch, extractor, heads, folds, upstream = cross.upstream_frames(fitted, train)
    models, n, positive = support.fit(batch)
    if (folds != training['folds'] or upstream != training['upstream'] or [n, positive] != [old['training_names'], old['training_positive']]
            or cross.low_correct(batch) != training['low_positive_counts'][2]):
        raise ValueError('The original folds or name supervision changed')
    receipts = {r['key']: r for r in fields['val']}
    archived = {tuple(r['key']): r for r in old['records']}
    records = []
    for frame, sources in venue.join.compile_rows(paths):
        key, t = frame.key
        r = score(frame, sources, directed.visible_prefix(dev[key], t), receipts.pop(frame.key), original,
                  rankers, extractor, heads, models['public_history'])
        control = archived.pop(frame.key)
        if (any(r[k] != control[k] for k in ('key', 'read', 'section', 'endpoints'))
                or r['clean_before'] != control['clean_errors'][3]):
            raise ValueError(f'The original route receipt changed for {frame.key}')
        np.testing.assert_allclose(r['baseline'], control['values'][3], rtol=0., atol=1e-12)
        records.append(r)
    if receipts or archived:
        raise ValueError('Missing development frames')
    atomic_json(paths.output, {'arms': ARMS, 'records': records, 'training_frames': len(fitted), 'training_names': n,
                               'training_positive': positive, 'implementation': sha(__file__), 'baseline': sha(paths.baseline),
                               'training': sha(paths.training), 'reference': sha(paths.reference)})
    print('replayed the original composed control on', len(records), 'development frames', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                 'venues', 'reference', 'baseline', 'training', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
