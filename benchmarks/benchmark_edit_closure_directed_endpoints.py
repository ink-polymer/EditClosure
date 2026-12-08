"""Bind independently directed place mentions in the existing single-read plan."""

import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_public_bindings as public
from . import benchmark_edit_closure_route_witness as witness
from . import benchmark_edit_closure_venue_propagation as venue
from .edit_closure_entities import TAXI, canonical
from .edit_closure_open_spans import visible_prefix
from .edit_closure_route_evidence import REVISION_WORD, ROUTE_WORD, RouteEvidence
from .edit_closure_route_recovery import ENDPOINT


MODES = ('fill', 'boundary', 'direct')
ARMS = ('same_plus_venue', 'route_plus_venue', *(f'{mode}_{parent}' for mode in MODES for parent in ('same', 'route')))


def directional_names(prefix, turn, extractor):
    recent = [None, None]
    for stamp, user, text in prefix:
        if not user or stamp > turn:
            continue
        transport = TAXI.search(text) or witness.CAR.search(text) or ROUTE_WORD.search(text)
        revision = REVISION_WORD.search(text) and ENDPOINT.search(text)
        if not (transport or revision):
            continue
        if witness.NEGATION.search(text):
            recent = [None, None]
            continue
        mentions = extractor.mentions(text)
        for i in range(2):
            names = {name for name, _, _, direction, _, _ in mentions if direction[i]}
            if names:
                recent[i] = stamp, names
    return tuple(recent)


def prefix_match(short, long):
    return short != long and long.startswith(short + ' ')


def grounding(prefix, turn, fields, paid, extractor):
    mentions = directional_names(prefix, turn, extractor)
    visible = {t: canonical(line) for t, _, line in prefix if t < turn}
    fields = tuple(q for q in fields if q[1] in visible)
    links = []
    for i, part in enumerate(mentions):
        if part is None:
            links.append(None)
            continue
        stamp, names = part
        rival = mentions[1 - i]
        other = (rival[1] - names) if rival is not None else set()
        # Only independently witnessed names may determine the boundary of a role.
        matched = {}
        for name in names:
            addressed = {q for q in fields if q[1] <= stamp and witness.witness.contains(visible[q[1]], name)}
            typed = {q for q in addressed if name in extractor.venue_names[q[0]]}
            if typed:
                addressed = typed
            eligible = [q for q in addressed if q != paid and not any(witness.witness.contains(visible[q[1]], n) for n in other)]
            if len({q[0] for q in addressed}) == 1 and eligible:
                matched[name] = max(eligible, key=lambda q: q[1])
        full = [name for name in matched if not any(prefix_match(name, other) for other in matched)]
        links.append((matched[full[0]], full[0]) if len(full) == 1 else None)
    return tuple(links)


def accepted(old_link, new_link, mode):
    if new_link is None or new_link == old_link:
        return False
    if old_link is None or mode == 'direct':
        return True
    return mode == 'boundary' and (prefix_match(old_link[1], new_link[1]) or prefix_match(new_link[1], old_link[1]))


def rewrite(row, parent, paired, directed, mode, keep_values):
    """Retain the paired plan as a candidate when a directed proposal conflicts."""
    _, base, _ = parent
    prior = public.output_function(base, row)
    pools = []
    for i, (old, pair, proposal) in enumerate(zip(base[3:], paired, directed, strict=True), 3):
        valid = (accepted(pair, proposal, mode) and proposal != old and proposal[0] != row.field
                 and (not keep_values or proposal[1] == prior[i]))
        pools.append((old, proposal) if valid else (old,))
    candidates = []
    for endpoints in product(*pools):
        bindings = (*base[:3], *endpoints)
        world = public.closed(row, bindings)
        if world is not None:
            if keep_values and public.output_function(bindings, row) != prior:
                raise ValueError('A source-only edit changed an answer function')
            candidates.append((world, bindings, sum(a != b for a, b in zip(bindings[3:], base[3:], strict=True))))
    return max(candidates, key=lambda entry: entry[2]), candidates


def evaluate(frame, sources, prefix, receipt, extractor):
    _, turn = frame.key
    fields = receipt['fields']
    paid = fields[receipt['controls']['frozen']]
    paired = public.links(prefix, turn, fields, paid)
    directed = grounding(prefix, turn, fields, paid, extractor)
    old_active = venue.active_links(prefix, turn, fields, paired)
    new_active = venue.active_links(prefix, turn, fields, directed)
    values = np.zeros((len(ARMS), 2))
    opportunity = np.zeros_like(values)
    original = []
    clean = None
    for row in frame.scenarios:
        if row.field != paid or paid[1] >= turn:
            raise ValueError('The legal single read changed')
        original.append(public.values(row, public.closed(row, tuple(pool[0] for pool in row.pools)), sources))
        outcomes = [None] * len(ARMS)
        for p, keep in enumerate((True, False)):
            paired_choice, _ = public.propose(row, paired, keep)
            (before, _, _), _ = venue.propagate(row, paired_choice[1], old_active)
            outcomes[p] = before
            parent_value = public.values(row, before, sources)
            opportunity[p] += parent_value
            for m, mode in enumerate(MODES, 1):
                j = 2 * m + p
                (selected, bindings, changes), alternatives = rewrite(row, paired_choice, paired, directed, mode, keep)
                active = (*old_active, *new_active)
                if changes:
                    (selected, _, _), _ = venue.propagate(row, bindings, active)
                else:
                    selected = before
                outcomes[j] = selected
                best = [parent_value]
                for _, candidate, count in alternatives:
                    if count:
                        _, expansions = venue.propagate(row, candidate, active)
                        best.extend(public.values(row, world, sources) for world, _, _ in expansions)
                opportunity[j] += np.max(best, axis=0)
        values += np.asarray([public.values(row, world, sources) for world in outcomes])
        if row.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate clean response class')
            clean = [list(venue.mistakes(row, world)) for world in outcomes]
    if clean is None:
        raise ValueError('Missing clean response class')
    return {'key': list(frame.key), 'section': frame.section, 'endpoints': frame.endpoints, 'read': list(paid),
            'paired': paired, 'directed': directed, 'original': np.sum(original, axis=0).tolist(),
            'values': values.tolist(), 'opportunity': opportunity.tolist(), 'clean_errors': clean}


def run(paths):
    old = json.loads(paths.baseline.read_bytes())
    if old['implementation'] != sha(venue.__file__) or old['reference'] != sha(paths.reference):
        raise ValueError('Use the recorded paired route controls')
    parser, *_ = public.expanded.models(paths.artifact)
    extractor = RouteEvidence(parser['routes']['places'], parser['routes']['vocab'])
    raw = {d['dialogue_id']: d for d in (*venue.old.read_split(paths.data, 'val')[0],
                                      *venue.old.masked_development(paths.data)[0])}
    receipts = {r['key']: r for r in joblib.load(paths.reference)['rows']['val']}
    expected = {tuple(r['key']): r for r in old['records']}
    records = []
    for frame, sources in venue.join.compile_rows(paths):
        key, turn = frame.key
        row = evaluate(frame, sources, visible_prefix(raw[key], turn), receipts[frame.key], extractor)
        ref = expected.pop(frame.key)
        if (any(row[n] != ref[n] for n in ('key', 'section', 'endpoints', 'read', 'original'))
                or row['clean_errors'][:2] != ref['clean_slot_errors'][3:]):
            raise ValueError(f'The paired route controls changed for {frame.key}')
        np.testing.assert_allclose(row['values'][:2], np.array(ref['original']) + ref['changes'][2:], rtol=0., atol=1e-12)
        records.append(row)
    if expected or len(records) != len(receipts):
        raise ValueError('The development roster changed')
    atomic_json(paths.output, {'records': records, 'arms': ARMS, 'baseline': sha(paths.baseline),
                               'reference': sha(paths.reference), 'implementation': sha(__file__)})
    print('verified paired route and single-read controls on', len(records), 'development frames', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                 'venues', 'reference', 'baseline', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
