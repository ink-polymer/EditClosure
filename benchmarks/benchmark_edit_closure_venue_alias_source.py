"""Restore a public venue address for a corrected literal route endpoint."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_anchored_route as route
from .edit_closure_entities import canonical
from .edit_closure_open_replan import materialize


ARMS = ('original_address', 'corroborated_address', 'unique_public_address')
public, venue, history, directed, paid = route.public, route.venue, route.history, route.directed, route.paid
text, support, cross = route.text, route.support, route.cross


def near_alias(first, second):
    """Allow a single long transliterated token to differ between typed names."""
    a, b = first.split(), second.split()
    if len(a) != len(b) or len(a) < 3 or a[-1] != b[-1] or a[-1] not in route.ENTITY_END:
        return False
    mismatched = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
    return len(mismatched) == 1 and all(min(len(x), len(y)) >= 6 and x[:4] == y[:4] for x, y in mismatched)


def public_aliases(prefix, fields, address, turn, names, extractor):
    visible = {t: line for t, _, line in prefix if t < turn}
    evidence = {name: {} for name in names}
    for field in fields:
        if field == address or field[1] not in visible:
            continue
        line = visible[field[1]]
        mentions = {entry[0] for entry in extractor.mentions(line)}
        for name, pool in evidence.items():
            matches = {m for m in mentions if near_alias(name, m) and history.positive_mention(canonical(line), m)}
            if len(matches) == 1:
                pool[field] = next(iter(matches))
    return evidence


def address_options(row, guard, anchored, observed, role, aliases):
    """Return only addresses supported by the original or active venue state."""
    peer = 4 - role
    answer = materialize(anchored, row.field, observed)
    name, atom = answer[peer], anchored.plan[peer]
    if atom != name or not name or not aliases:
        return (None,) * len(ARMS)
    previous = guard.plan[peer]
    was = materialize(guard, row.field, observed)[peer]
    agree = {d for d in range(3) if answer[d] == name}
    original = previous if previous in aliases and previous[0] in agree else None
    original_witness = previous if previous in aliases and aliases[previous] == was else None
    by_venue = [h for h in aliases if h[0] in agree and anchored.plan[h[0]] == h]
    active = by_venue[0] if len(by_venue) == 1 else None
    corroborated = original or original_witness or active
    pool = {h: m for h, m in aliases.items() if h[0] in agree}
    unique = None
    if len({(h[0], m) for h, m in pool.items()}) == 1:
        unique = max(pool, key=lambda h: h[1])
    return original, corroborated, corroborated or unique


def restore(row, world, observed, role, address, aliases):
    if address is None or address == row.field or address not in aliases:
        return world
    answer = materialize(world, row.field, observed)
    peer = 4 - role
    bindings = list(zip(world.plan, answer, strict=True))
    bindings[peer] = (address, answer[peer])
    revised = public.closed(row, bindings)
    if revised is None:
        return world
    if materialize(revised, row.field, observed) != answer:
        raise ValueError('A source edit changed the materialized state')
    return revised


def score(frame, sources, prefix, receipt, original, rankers, extractor, heads, model):
    _, turn = frame.key
    fields = receipt['fields']
    address = fields[receipt['controls']['frozen']]
    guarded = route.taxi_prefix(prefix)
    paired = route.peer_names(guarded, turn, fields, address, original)
    context = route.route_context(prefix, guarded, fields, turn, address, original)
    literals = {literal[1] for _, link, literal in paired.values() if link is None and literal is not None}
    proofs = public_aliases(prefix, fields, address, turn, literals, original)
    names, matrix = original.features(prefix)
    scope = text.candidates(prefix, turn, fields, address, names, [m.predict_proba(matrix)[:, 1] for m in rankers])
    venue_names = [{n for _, n, _ in candidates} for _, candidates in scope]
    prepared = []
    for row in frame.scenarios:
        if row.field != address or address[1] >= turn:
            raise ValueError('Expected the original single read')
        world, bound, _ = route.joint.route_variants(row, *context)[3]
        for i, n in enumerate(world.answer[:3]):
            if isinstance(n, str):
                venue_names[i].add(n)
        prepared.append((row, world, bound))
    keys, design = support.design(venue_names, scope, prefix, turn, fields, address)
    names, matrix = extractor.features(prefix)
    design[:, 3:5] = cross.score_columns(keys, names, [h.predict_proba(matrix)[:, 1] for h in heads])
    probability = dict(zip(keys, model.predict_proba(design)[:, 1], strict=True))
    guard_scores = np.zeros(2)
    base = np.zeros(2)
    gains = np.zeros((len(ARMS), 2))
    upper = np.zeros(2)
    mass = np.zeros(len(ARMS))
    clean = None
    restored = []
    for row, world, bound in prepared:
        choices = history.closed_groups(row, bound, scope)
        chosen = history.select(choices, probability, route.joint.RULE, bound)
        guard = public.closed(row, chosen)
        before = public.values(row, world, sources)
        history.unchanged_endpoints(row, chosen, world, before, sources)
        row_score = public.values(row, guard, sources)
        guard_scores += row_score
        base += row_score
        if row.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate clean read')
            clean = list(venue.mistakes(row, guard))
        alternatives = frozenset(row.alternatives)
        for observed, (role, link, literal) in sorted(paired.items()):
            if observed not in alternatives and observed != row.clean:
                continue
            event = paid.subcase(row, observed, alternatives)
            revised = route.coupled(event, guard, observed, role, link or literal, True)
            source_score = public.values(event, revised, sources)
            base += source_score - public.values(event, guard, sources)
            if event.clean is not None:
                clean = list(venue.mistakes(event, revised))
            if link is not None or literal is None:
                continue
            answer = materialize(revised, row.field, observed)
            if answer[3 + role] != observed or answer[4 - role] != literal[1]:
                continue
            aliases = proofs[literal[1]]
            options = address_options(event, guard, revised, observed, role, aliases)
            changes = []
            for i, option in enumerate(options):
                fresh = restore(event, revised, observed, role, option, aliases)
                delta = public.values(event, fresh, sources) - source_score
                gains[i] += delta
                changes.append(delta)
                if fresh is not revised:
                    mass[i] += event.weight
                    if event.clean is not None:
                        restored.append((i, role, option, aliases[option], literal[1]))
            upper += np.maximum(0., np.max(changes, axis=0))
    if clean is None:
        raise ValueError('Missing clean observation')
    return {'key': list(frame.key), 'section': frame.section, 'read': list(address), 'endpoints': frame.endpoints,
            'guard': guard_scores.tolist(), 'baseline': base.tolist(), 'gains': gains.tolist(), 'upper': upper.tolist(),
            'clean': clean, 'restored': restored, 'edit_mass': mass.tolist(),
            'alias_candidates': sum(len(links) for links in proofs.values())}


def run(paths):
    parent = json.loads(paths.baseline.read_bytes())
    training = json.loads(paths.training.read_bytes())
    if (parent['reference'] != sha(paths.reference) or parent['implementation'] != sha(route.__file__)
            or parent['training'] != sha(paths.training) or training['implementation'] != sha(cross.__file__)
            or training['venue_model'] != sha(paths.venues)):
        raise ValueError('Expected the recorded anchored plan and name supervision')
    parser, *_ = public.expanded.models(paths.artifact)
    original = text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    reads = joblib.load(paths.reference)['rows']
    original_reads = {r['key']: r for r in reads['train']}
    train = {d['dialogue_id']: d for d in text.old.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*text.old.read_split(paths.data, 'val')[0], *text.old.masked_development(paths.data)[0])}
    if {cross.source(k) for k in train} & {cross.source(k) for k in dev}:
        raise ValueError('Train and development overlap at the conversation level')
    fitted = list(support.prepare(support.repair.fitting.fitting_rows(paths), train, original_reads, original, rankers))
    if len(fitted) != parent['training_frames'] or {f.key for f, *_ in fitted} != original_reads.keys():
        raise ValueError('The roster of training conversations changed')
    batch, extractor, heads, folds, upstream = cross.upstream_frames(fitted, train)
    models, n, pos = support.fit(batch)
    if (folds != training['folds'] or upstream != training['upstream'] or [n, pos] != [parent['training_names'], parent['training_positive']]
            or cross.low_correct(batch) != training['low_positive_counts'][2]):
        raise ValueError('The original folds and name supervision changed')
    signed = {r['key']: r for r in reads['val']}
    old = {tuple(r['key']): r for r in parent['records']}
    out = []
    for frame, sources in venue.join.compile_rows(paths):
        dialogue, turn = frame.key
        row = score(frame, sources, directed.visible_prefix(dev[dialogue], turn), signed.pop(frame.key), original, rankers,
                    extractor, heads, models['public_history'])
        r = old.pop(frame.key)
        if any(row[k] != r[k] for k in ('key', 'read', 'endpoints', 'section')) or row['clean'] != r['clean_after'][-1]:
            raise ValueError(f'The earlier route state changed at {frame.key}')
        np.testing.assert_allclose([row['guard'], row['baseline']], [r['values'][0], r['values'][-1]], atol=1e-12, rtol=0.)
        out.append(row)
    if old or signed:
        raise ValueError('Development frames were omitted')
    atomic_json(paths.output, {'records': out, 'arms': ARMS, 'implementation': sha(__file__), 'baseline': sha(paths.baseline),
                               'training': sha(paths.training), 'reference': sha(paths.reference), 'training_frames': len(fitted),
                               'training_names': n, 'training_positive': pos})
    print('Replayed both original route controls on', len(out), 'development frames', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                 'venues', 'reference', 'baseline', 'training', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
