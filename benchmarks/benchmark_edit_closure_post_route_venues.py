"""Re-evaluate closed venue edits after the route has used its single paid read."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_venue_alias_source as previous
from .edit_closure_entities import canonical
from .edit_closure_open_replan import materialize


route = previous.route
public, venue, history, directed, paid = (previous.public, previous.venue, previous.history, previous.directed, previous.paid)
text, support, cross = previous.text, previous.support, previous.cross
ARMS = ('rerank', 'route_supported_rerank', 'propagate_then_rerank')


def bindings(row, world):
    return tuple(zip(world.plan, materialize(world, row.field, row.response), strict=True))


def supported_links(row, base, prefix, turn, fields):
    links = tuple(b for b in base[3:] if isinstance(b[0], tuple) and b[0] != row.field and b[0] in fields and b[0][1] < turn)
    lines = {t: canonical(s) for t, _, s in prefix if t <= turn}
    accepted = []
    for field, name in venue.active_links(prefix, turn, fields, links):
        if not history.positive_mention(lines.get(field[1], ''), name):
            continue
        last = max((t for t in lines if text.witness.contains(lines[t], name)), default=-1)
        latest_domain = max((t for d, t in fields if d == field[0] and t < turn and t in lines), default=-1)
        if history.positive_mention(lines.get(last, ''), name) and history.positive_mention(lines.get(latest_domain, ''), name):
            accepted.append((field, name))
    return tuple(accepted)


def extend(scope, links):
    extended = []
    for i, (scores, options) in enumerate(scope):
        known = {(field, name) for field, name, _ in options}
        proposed = [(field, name, scores.get(name, 0.)) for field, name in links if field[0] == i and (field, name) not in known]
        extended.append((scores, (*options, *proposed)))
    return tuple(extended)


def variants(row, world, scope, probability, prefix, turn, fields):
    base = bindings(row, world)
    active = supported_links(row, base, prefix, turn, fields)
    scope2 = extend(scope, active)
    _, propagated, _ = venue.propagate(row, base, active)[0]
    built = []
    for old, options in ((base, scope), (base, scope2), (propagated, scope)):
        groups = history.closed_groups(row, old, options)
        revised = public.closed(row, history.select(groups, probability, route.joint.RULE, old))
        if revised is None or revised.plan[3:] != world.plan[3:] or revised.answer[3:] != world.answer[3:]:
            raise ValueError('Venue composition changed a route endpoint or did not close')
        built.append(revised)
    return built, len(active)


def evaluate(frame, sources, prefix, receipt, original, rankers, extractor, heads, model):
    _, turn = frame.key
    fields = receipt['fields']
    address = fields[receipt['controls']['frozen']]
    guarded = route.taxi_prefix(prefix)
    paired = route.peer_names(guarded, turn, fields, address, original)
    context = route.route_context(prefix, guarded, fields, turn, address, original)
    literals = {literal[1] for _, link, literal in paired.values() if link is None and literal is not None}
    proofs = previous.public_aliases(prefix, fields, address, turn, literals, original)
    names, matrix = original.features(prefix)
    scope = text.candidates(prefix, turn, fields, address, names, [m.predict_proba(matrix)[:, 1] for m in rankers])
    fitted_names = [set(names) for _ in scope]
    parents = []
    for row in frame.scenarios:
        if row.field != address or address[1] >= turn:
            raise ValueError('The original legal read must remain fixed')
        world, bound, _ = route.joint.route_variants(row, *context)[3]
        for (i, name) in enumerate(world.answer):
            if isinstance(name, str):
                for domain in (range(3) if i >= 3 else (i,)):
                    fitted_names[domain].add(name)
        parents.append((row, world, bound))
    peer_names = {b[1] for _, link, literal in paired.values() for b in (link, literal) if b is not None}
    for names in fitted_names:
        names.update(peer_names)
    keys, design = support.design(fitted_names, scope, prefix, turn, fields, address)
    names, matrix = extractor.features(prefix)
    design[:, 3:5] = cross.score_columns(keys, names, [h.predict_proba(matrix)[:, 1] for h in heads])
    probability = dict(zip(keys, model.predict_proba(design)[:, 1], strict=True))
    totals = np.zeros((len(ARMS), 2))
    base, oracle = np.zeros(2), np.zeros(2)
    clean = None
    activated = np.zeros(len(ARMS))
    supported = False
    for row, world, bound in parents:
        choice = history.select(history.closed_groups(row, bound, scope), probability, route.joint.RULE, bound)
        initial = public.closed(row, choice)
        alternatives = frozenset(row.alternatives)
        handled = []
        branches = []
        for observed, (role, link, literal) in sorted(paired.items()):
            if observed not in alternatives and observed != row.clean:
                continue
            event = paid.subcase(row, observed, alternatives)
            revised = route.coupled(event, initial, observed, role, link or literal, True)
            answer = materialize(revised, row.field, observed)
            if link is None and literal is not None and answer[3 + role] == observed and answer[4 - role] == literal[1]:
                aliases = proofs[literal[1]]
                option = previous.address_options(event, initial, revised, observed, role, aliases)[-1]
                revised = previous.restore(event, revised, observed, role, option, aliases)
            branches.append((event, revised))
            handled.append(observed)
        remaining = tuple(v for v in row.alternatives if v not in handled)
        observed = row.clean if row.clean not in handled else None
        remainder = (1. - paid.RATE) * (observed is not None) + paid.RATE * len(remaining) / row.alphabet
        if remainder:
            residual = replace(row, alternatives=remaining, clean=observed, weight=remainder)
            branches.append((residual, initial))
        if abs(sum(event.weight for event, _ in branches) - row.weight) > 1e-12:
            raise ValueError('The exact observation split changed its probability')
        for event, baseline in branches:
            rest, n = variants(event, baseline, scope, probability, prefix, turn, fields)
            supported |= n > 0
            reference = public.values(event, baseline, sources)
            base += reference
            scores = np.array([public.values(event, w, sources) for w in rest])
            if not np.allclose(scores[:, 1], reference[1], atol=1e-12, rtol=0.):
                raise ValueError('Venue composition changed COPY source credit')
            totals += scores
            oracle += np.maximum(reference, scores.max(axis=0))
            activated += event.weight * np.asarray([w.plan != baseline.plan or w.answer != baseline.answer for w in rest])
            if event.clean is not None:
                if clean is not None:
                    raise ValueError('More than one branch carried the clean read')
                clean = [list(venue.mistakes(event, w)) for w in (baseline, *rest)]
    if clean is None:
        raise ValueError('Missing clean read')
    return {'key': list(frame.key), 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(address),
            'baseline': base.tolist(), 'values': totals.tolist(), 'oracle': oracle.tolist(), 'clean': clean,
            'edit_mass': activated.tolist(), 'has_route_venue_link': supported}


def run(paths):
    control, folded = (json.loads(p.read_bytes()) for p in (paths.baseline, paths.training))
    if (control['implementation'] != sha(previous.__file__) or control['training'] != sha(paths.training)
            or control['reference'] != sha(paths.reference) or folded['implementation'] != sha(cross.__file__)
            or folded['venue_model'] != sha(paths.venues)):
        raise ValueError('Use the recorded alias-restored control and training receipts')
    parser, *_ = public.expanded.models(paths.artifact)
    original = text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    reads = joblib.load(paths.reference)['rows']
    fitting = {r['key']: r for r in reads['train']}
    train = {d['dialogue_id']: d for d in text.old.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*text.old.read_split(paths.data, 'val')[0], *text.old.masked_development(paths.data)[0])}
    if {cross.source(k) for k in train} & {cross.source(k) for k in dev}:
        raise ValueError('The development dialogues overlap training')
    prepared = list(support.prepare(support.repair.fitting.fitting_rows(paths), train, fitting, original, rankers))
    if {f.key for f, *_ in prepared} != fitting.keys() or len(prepared) != folded['training_frames']:
        raise ValueError('The original supervision roster changed')
    batch, extractor, heads, folds, upstream = cross.upstream_frames(prepared, train)
    models, n, pos = support.fit(batch)
    if (folds != folded['folds'] or upstream != folded['upstream'] or [n, pos] != [folded['training_names'], folded['training_positive']]
            or cross.low_correct(batch) != folded['low_positive_counts'][2]):
        raise ValueError('The original fold and name supervision changed')
    signed = {r['key']: r for r in reads['val']}
    archived = {tuple(r['key']): r for r in control['records']}
    records = []
    for frame, sources in venue.join.compile_rows(paths):
        d, t = frame.key
        row = evaluate(frame, sources, directed.visible_prefix(dev[d], t), signed.pop(frame.key), original, rankers,
                       extractor, heads, models['public_history'])
        old = archived.pop(frame.key)
        if any(row[k] != old[k] for k in ('key', 'section', 'read', 'endpoints')) or row['clean'][0] != old['clean']:
            raise ValueError(f'The frozen route response changed at {frame.key}')
        np.testing.assert_allclose(row['baseline'], np.array(old['baseline']) + old['gains'][-1], rtol=0., atol=1e-12)
        records.append(row)
    if signed or archived:
        raise ValueError('A development frame was omitted')
    atomic_json(paths.output, {'records': records, 'arms': ARMS, 'training_frames': len(prepared), 'training_names': n,
                               'training_positive': pos, 'implementation': sha(__file__), 'baseline': sha(paths.baseline),
                               'training': sha(paths.training), 'reference': sha(paths.reference)})
    print('Replayed the alias-restored control on', len(records), 'development frames', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
              'venues', 'reference', 'baseline', 'training', 'output'):
        p.add_argument('--' + k.replace('_', '-'), dest=k, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a fresh output path')
    run(args)
