"""Resolve a directed endpoint using the response to the already selected read."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_directed_venue as joint
from .benchmark_edit_closure_copy_rank import RATE
from .edit_closure_entities import canonical
from .edit_closure_open_replan import materialize


ARMS = ('same_value', 'unlinked_or_boundary', 'all_witnessed')
public, venue, history, directed, text, cross, support = (joint.public, joint.venue, joint.history, joint.directed,
                                                         joint.text, joint.cross, joint.support)


def paid_names(prefix, turn, paid, extractor):
    """A name needs both a directed public mention and the paid line as evidence."""
    line = next((canonical(line) for mark, _, line in prefix if mark == paid[1] < turn), '')
    groups = directed.directional_names(prefix, turn, extractor)
    pending = [{n for n in part[1] if history.positive_mention(line, n)} if part is not None else set()
               for part in groups]
    return {n: role for role, names in enumerate(pending) for n in names - pending[1 - role]
            if not any(directed.prefix_match(n, other) for other in names)}


def patch(row, world, observed, role, other_link, mode):
    """Only the already observed value may enter a new paid COPY binding."""
    i = 3 + role
    answer = materialize(world, row.field, observed)
    before = tuple(zip(world.plan, answer, strict=True))
    atom, value = before[i]
    if (atom, value) == (row.field, observed):
        return world
    protected = other_link == before[i] and isinstance(atom, tuple) and atom[0] != row.field[0]
    changes_boundary = directed.prefix_match(value, observed) or directed.prefix_match(observed, value)
    allowed = (mode == 'all_witnessed' or not protected and (value == observed or
               (mode == 'unlinked_or_boundary' and (not isinstance(atom, tuple) or changes_boundary))))
    if not allowed:
        return world
    bindings = (*before[:i], (row.field, observed), *before[i + 1:])
    proposed = public.closed(row, bindings)
    if proposed is None:
        return world
    checked = materialize(proposed, row.field, observed)
    if checked[:i] != answer[:i] or checked[i + 1:] != answer[i + 1:]:
        raise ValueError('A paid COPY changed another slot')
    return proposed


def subcase(row, name, alternatives):
    """Score the exact observation inside the original frozen response class."""
    choices = (name,) if name in alternatives else ()
    clean = name if row.clean == name else None
    weight = RATE * len(choices) / row.alphabet + (1. - RATE) * (clean is not None)
    return replace(row, response=name, alternatives=choices, clean=clean, weight=weight)


def score(frame, sources, prefix, receipt, original, rankers, extractor, heads, model):
    _, turn = frame.key
    fields = receipt['fields']
    paid = fields[receipt['controls']['frozen']]
    names_by_role = paid_names(prefix, turn, paid, original)
    paired = public.links(prefix, turn, fields, paid)
    split = directed.grounding(prefix, turn, fields, paid, original)
    old_active = venue.active_links(prefix, turn, fields, paired)
    new_active = venue.active_links(prefix, turn, fields, split)
    names, features = original.features(prefix)
    scope = text.candidates(prefix, turn, fields, paid, names, [r.predict_proba(features)[:, 1] for r in rankers])
    names_by_slot = [{name for _, name, _ in choices} for _, choices in scope]
    prepared = []
    for row in frame.scenarios:
        if row.field != paid or paid[1] >= turn:
            raise ValueError('The original one-read address changed')
        world, bound, _ = joint.route_variants(row, paired, split, old_active, new_active)[3]
        for i, name in enumerate(world.answer[:3]):
            if isinstance(name, str):
                names_by_slot[i].add(name)
        prepared.append((row, world, bound))
    keys, matrix = support.design(names_by_slot, scope, prefix, turn, fields, paid)
    names, features = extractor.features(prefix)
    matrix[:, 3:5] = cross.score_columns(keys, names, [h.predict_proba(features)[:, 1] for h in heads])
    probability = dict(zip(keys, model.predict_proba(matrix)[:, 1], strict=True))
    baseline = np.zeros(2)
    gains = np.zeros((len(ARMS), 2))
    upper = np.zeros(2)
    clean = None
    clean_modes = None
    activated = np.zeros(len(ARMS))
    clean_match = None
    for row, world, bound in prepared:
        groups = history.closed_groups(row, bound, scope)
        choice = history.select(groups, probability, joint.RULE, bound)
        before = public.values(row, world, sources)
        fit = public.closed(row, choice)
        history.unchanged_endpoints(row, choice, world, before, sources)
        baseline += public.values(row, fit, sources)
        if row.clean is not None:
            if clean is not None:
                raise ValueError('Duplicate clean response class')
            clean = list(venue.mistakes(row, fit))
            clean_modes = [clean] * len(ARMS)
            clean_match = {'direction': names_by_role.get(row.clean), 'matches_endpoint': [row.clean in refs for refs in row.reference[3:]]}
        alternatives = frozenset(row.alternatives)
        for observed, i in sorted(names_by_role.items()):
            if observed not in alternatives and observed != row.clean:
                continue
            event = subcase(row, observed, alternatives)
            controls = (split[i], paired[i])
            actual = materialize(fit, row.field, observed)
            old_binding = (fit.plan[i + 3], actual[i + 3])
            pinned = old_binding if old_binding in controls else None
            original_score = public.values(event, fit, sources)
            changes = []
            for j, mode in enumerate(ARMS):
                candidate = patch(event, fit, observed, i, pinned, mode)
                delta = public.values(event, candidate, sources) - original_score
                if candidate is not fit:
                    activated[j] += event.weight
                if event.clean is not None:
                    clean_modes[j] = list(venue.mistakes(event, candidate))
                gains[j] += delta
                changes.append(delta)
            upper += np.maximum(0., np.max(changes, axis=0))
    if clean is None:
        raise ValueError('Missing clean response class')
    return {'key': list(frame.key), 'section': frame.section, 'read': list(paid), 'endpoints': frame.endpoints,
            'baseline': baseline.tolist(), 'gains': gains.tolist(), 'oracle': upper.tolist(),
            'clean_before': clean, 'clean_after': clean_modes, 'clean_match': clean_match,
            'edited_mass': activated.tolist(), 'licensed': sorted(names_by_role.items())}


def run(paths):
    before = json.loads(paths.baseline.read_bytes())
    training = json.loads(paths.training.read_bytes())
    if (before['reference'] != sha(paths.reference) or before['implementation'] != sha(joint.__file__)
            or before['baseline'] != sha(paths.training) or training['implementation'] != sha(cross.__file__)
            or training['venue_model'] != sha(paths.venues)):
        raise ValueError('Use the frozen composed control and original cross-fit references')
    parser, *_ = public.expanded.models(paths.artifact)
    original = text.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = joblib.load(paths.venues)['models']
    receipts = joblib.load(paths.reference)['rows']
    train_receipt = {r['key']: r for r in receipts['train']}
    raw = {d['dialogue_id']: d for d in text.old.read_split(paths.data, 'train')[0]}
    dev = {d['dialogue_id']: d for d in (*text.old.read_split(paths.data, 'val')[0], *text.old.masked_development(paths.data)[0])}
    if {cross.source(k) for k in raw} & {cross.source(k) for k in dev}:
        raise ValueError('A development dialogue was used for fitting')
    prepared = list(support.prepare(support.repair.fitting.fitting_rows(paths), raw, train_receipt, original, rankers))
    if len(prepared) != before['training_frames'] or {r.key for r, *_ in prepared} != train_receipt.keys():
        raise ValueError('The supervised train roster changed')
    batch, extractor, heads, folds, upstream = cross.upstream_frames(prepared, raw)
    models, n, correct = support.fit(batch)
    if (folds != training['folds'] or upstream != training['upstream'] or
            [n, correct] != [before['training_names'], before['training_positive']] or
            cross.low_correct(batch) != training['low_positive_counts'][2]):
        raise ValueError('The original training supervision or fold addresses changed')
    signed = {r['key']: r for r in receipts['val']}
    archive = {tuple(r['key']): r for r in before['records']}
    records = []
    for frame, sources in venue.join.compile_rows(paths):
        dialogue, turn = frame.key
        result = score(frame, sources, directed.visible_prefix(dev[dialogue], turn), signed.pop(frame.key), original,
                       rankers, extractor, heads, models['public_history'])
        previous = archive.pop(frame.key)
        if (any(result[k] != previous[k] for k in ('key', 'read', 'section', 'endpoints'))
                or result['clean_before'] != previous['clean_errors'][3]):
            raise ValueError(f'Single-read baseline changed for {frame.key}')
        np.testing.assert_allclose(result['baseline'], previous['values'][3], rtol=0., atol=1e-12)
        records.append(result)
    if signed or archive:
        raise ValueError('Some development frames were omitted')
    atomic_json(paths.output, {'arms': ARMS, 'records': records, 'implementation': sha(__file__),
                               'baseline': sha(paths.baseline), 'training': sha(paths.training), 'reference': sha(paths.reference),
                               'training_frames': len(prepared), 'training_names': n, 'training_positive': correct})
    print('Verified the composed baseline and paid-response refinement on', len(records), 'development frames', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'features', 'cache', 'reader', 'artifact', 'spans', 'prior', 'guard', 'open_model',
                 'venues', 'reference', 'baseline', 'training', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a fresh output path')
    run(args)
