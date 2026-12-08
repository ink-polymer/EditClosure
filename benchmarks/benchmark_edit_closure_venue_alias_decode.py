"""Measure candidate reachability and closed alias decoding on development only."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_paid_venue_prior as prior
from . import benchmark_edit_closure_venue_alias_catalog as fit
from . import edit_closure_venue_alias_decode as decoder


route, trial, guard = prior.route, prior.trial, prior.guard
METHODS = ('alias_conservation', 'typed_completion', 'learned_display', 'legal_first', 'legal_with_aliases')
AMOUNTS = ('missing_without_exact', 'any_training_alias', 'licensed_alias')


def coverage(seen, catalog, residual):
    names = set(seen)
    zeros = np.zeros(3)
    for slot, mass in residual['missing'].items():
        i = prior.diagnostic.SLOTS.index(slot)
        reference = set(residual['clean']['reference'][i])
        if names & reference:
            continue
        mapped = any(value in reference for surface in names for value, _ in catalog[i].get(surface, ()))
        licensed = any(fit.candidate.licensed(catalog, i, surface) in reference for surface in names)
        zeros += mass * np.array([1, int(mapped), int(licensed)])
    return zeros.tolist()


def frame(view, row, base_expected, metadata, extractor, patterns, models, catalog, *, prior_expected=None, residual=None):
    sources, prefix, fields, _ = view
    key, paid = tuple(row['key']), tuple(row['read'])
    lines = {t: trial.old.canonical(line) for t, _, line in prefix}
    typed_choices = prior.completion.proposals(prefix, fields, lines, extractor, models)
    (exact_choices, alias_choices), seen = decoder.addressed(prefix, fields, lines, extractor, models, catalog)
    request = row['selected']
    anchors = tuple(tuple(tuple(q) for q in slot) for slot in row['exact_anchors'])
    events = trial.events(view, key, extractor, patterns)
    baseline = trial.METHODS.index('offered_venue')
    plans = prior.diagnostic.frozen.prior.prior.guarded_plans(events, metadata, baseline)
    scores = np.zeros((len(METHODS), 2))
    changes = np.zeros((len(METHODS) - 1, 3))
    clean, trace, mass = None, [], 0.
    probe = trial.old.prior.current.upstream.previous.observed_score
    for event, base in plans:
        if event.field != paid or paid[1] >= key[1]:
            raise ValueError(f'The original read interface changed at {key}')
        joint = route.replan(event, base, request, anchors, lines, shared_write=True)
        protected = guard.conserve(event, base, joint)
        typed, exact, aliased = (prior.completion.apply(event, protected, choices, lines, extractor.venue_counts, allow_unwitnessed=True)
                                 for choices in (typed_choices, exact_choices, alias_choices))
        normalized = decoder.normalize(event, protected, lines, catalog)
        normalized_alias = decoder.normalize(event, aliased, lines, catalog)
        methods = (protected, typed, normalized, exact, normalized_alias)
        signature = route.public.source_signature(protected.world)
        for p in methods:
            if (route.public.source_signature(p.world) != signature
                    or any(a not in fields for a in p.world.plan if isinstance(a, tuple) and a not in protected.world.plan)):
                raise ValueError(f'An alias intervention changed a COPY category or introduced an illegal address at {key}')
        if normalized.world != protected.world or normalized_alias.world != aliased.world:
            raise ValueError('A surface normalization changed an internal assignment')
        values = np.array([probe(p, event, event.response, sources) for p in methods])
        if (values[:, 1] != values[0, 1]).any():
            raise ValueError('Alias rendering changed COPY correctness')
        changed = np.array([p != protected for p in methods[1:]])
        local = values[1:, 0] - values[0, 0]
        scores += event.weight * values
        changes += event.weight * np.column_stack((changed, local > 0, local < 0))
        mass += event.weight
        if event.clean is not None:
            if clean is not None:
                raise ValueError(f'Duplicate factual response at {key}')
            clean = values.tolist()
        if changed.any() and (event.clean is not None or local.any()):
            trace.append({'response': event.response, 'weight': event.weight, 'clean': event.clean is not None,
                          'values': [prior.diagnostic.View.observed(p, event).output for p in methods],
                          'scores': values.tolist()})
    if clean is None or clean[0] != base_expected['clean'][2] or abs(mass - 1.) > 1e-12:
        raise ValueError('The original read distribution changed')
    np.testing.assert_allclose(scores[0], base_expected['scores'][2], atol=1e-12, rtol=0.)
    if prior_expected is not None:
        typed_index = prior.METHODS.index('typed_completion')
        if clean[1] != prior_expected['clean'][typed_index]:
            raise ValueError('The original typed completion changed on the factual read')
        np.testing.assert_allclose(scores[1], prior_expected['scores'][typed_index], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(scores[1:, 0] - scores[0, 0], changes[:, 1] - changes[:, 2], atol=1e-12, rtol=0.)
    result = {'key': key, 'read': paid, 'endpoints': row['endpoints'], 'scores': scores.tolist(), 'clean': clean,
              'changed_fixed_lost': changes.tolist(), 'trace': trace}
    if residual is not None:
        result['coverage'] = coverage(seen, catalog, residual)
    return result


def summarize(groups):
    family = 2 * len(groups) * (len(METHODS) - 1)
    result = {}
    for group, rows in groups.items():
        scores = np.asarray([r['scores'] for r in rows])
        delta = scores[:, 1:] - scores[:, :1]
        delta[np.abs(delta) < 1e-12] = 0.
        denom = [len(rows), sum(r['endpoints'] for r in rows)]
        bounds = prior.intervals(rows, delta, family)
        counts = np.sum([r['changed_fixed_lost'] for r in rows], axis=0)
        totals = 100. * scores.sum(axis=0) / denom
        cov = dict(zip(AMOUNTS, np.sum([r['coverage'] for r in rows], axis=0).tolist(), strict=True))
        outcome = {'percent': dict(zip(METHODS, totals.tolist(), strict=True)), 'coverage': cov,
                   'contrasts': dict(zip(METHODS[1:], bounds.transpose(1, 2, 0).tolist(), strict=True)),
                   'changed_fixed_lost': dict(zip(METHODS[1:], counts.tolist(), strict=True))}
        result[group] = outcome
        print(group, outcome, flush=True)
    return family, result


def run(paths):
    inputs = {k: sha(getattr(paths, k)) for k in ('act_dev', 'alias_dev', 'capture', 'parser', 'rankers', 'residual', 'previous', 'catalog')}
    act = json.loads(decompress(paths.act_dev.read_bytes()))
    signed, audit, previous, lexicon = (json.loads(p.read_bytes()) for p in (paths.alias_dev, paths.residual, paths.previous, paths.catalog))
    receipt = lexicon['receipt']
    if (receipt['frames'] != 1834 or receipt['source'] != sha(fit.__file__)
            or receipt['implementation'] != sha(fit.candidate.__file__) or receipt['parser'] != inputs['parser']
            or previous['source'] != sha(prior.__file__) or previous['inputs']['audit'] != inputs['residual']
            or tuple(previous['methods']) != prior.METHODS
            or any(previous['inputs'][k] != inputs[k] for k in ('act_dev', 'alias_dev', 'capture', 'parser', 'rankers'))):
        raise ValueError('Expected the unchanged training catalog and development observations')
    parser, rankings = map(joblib.load, (paths.parser, paths.rankers))
    if receipt['checkpoint'] != parser['weight_sha'] or rankings['receipt']['checkpoint'] != parser['weight_sha']:
        raise ValueError('The fixed MPNet checkpoint changed')
    model = parser['routes']
    extractor = trial.prior.VenueEvidence(model['places'], model['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    views = joblib.load(paths.capture)['frames']
    train = lexicon['catalog']
    groups = {}
    for group, rows in act['records'].items():
        items = zip(rows, signed['records'][group], previous['records'][group], audit['records'][group], strict=True)
        records = []
        for row, base, old, missing in items:
            if any(r['key'] != row['key'] or r['read'] != row['read'] for r in (base, old, missing)):
                raise ValueError('The original frame or read address changed')
            records.append(frame(views.pop(tuple(row['key'])), row, base, group == 'metadata', extractor,
                                 patterns, rankings['models'], train, prior_expected=old, residual=missing))
        groups[group] = records
    if views or {g: len(rows) for g, rows in groups.items()} != {'ordinary': 218, 'metadata': 138}:
        raise ValueError('The original development roster changed')
    family, results = summarize(groups)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(decoder.__file__),
                               'inputs': inputs, 'methods': METHODS, 'family': family, 'results': results, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('act_dev', 'alias_dev', 'capture', 'parser', 'rankers', 'residual', 'previous', 'catalog', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
