"""Reproduce the frozen route decoder and replay previously reported English cohorts."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_alias_bindings as aliases
from . import benchmark_edit_closure_binding_join as join
from . import benchmark_edit_closure_route_resilience as route
from . import benchmark_edit_closure_robust_five_slot as robust


old, prior = join.old, aliases.prior
METHOD = 'consensus_guarded'
ROBUST = ('replan', *robust.BASELINES)
COMPLETE = ('independent', 'ec2', 'mi', 'previous', 'analytic', 'same_read_fixed')
CONTROLS = ('joint_alias', *(f'robust_{m}' for m in ROBUST), *(f'complete_{m}' for m in COMPLETE))


def read_json(path):
    return json.loads(path.read_bytes())


def index(rows, key):
    indexed = {key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate evaluation frame')
    return indexed


def fit(paths, parser, venue):
    reference = joblib.load(paths.reference)
    signed = read_json(paths.training)
    joint = read_json(paths.joint)
    if (reference['identity']['base'] != old.freeze_identity(paths)
            or signed['reference'] != sha(paths.reference)
            or signed['implementation'] != sha(prior.cross.__file__)
            or signed['venue_model'] != sha(paths.venues)
            or joint['relation'] != sha(aliases.relations.__file__)
            or venue['receipt']['checkpoint'] != parser['weight_sha']
            or venue['receipt']['span_model'] != sha(paths.spans)):
        raise ValueError('The frozen reader, labels or training implementation changed')
    original = join.VenueEvidence(parser['routes']['places'], parser['routes']['vocab'])
    rankers = venue['models']
    train = {d['dialogue_id']: d for d in old.read_split(paths.data, 'train')[0]}
    saved = index(reference['rows']['train'], lambda row: row['key'])
    relation, counts = aliases.relations.fit(saved, train, original)
    if json.loads(json.dumps(counts)) != joint['counts']:
        raise ValueError('The original relative label coverage changed')
    fitting_rows = prior.support.repair.fitting.fitting_rows(paths)
    batch = list(prior.support.prepare(fitting_rows, train, saved, original, rankers))
    if {r.key for r, *_ in batch} != saved.keys() or len(batch) != signed['training_frames']:
        raise ValueError('The original training roster changed')
    fitted, extractor, heads, folds, upstream = prior.cross.upstream_frames(batch, train)
    models, names, positives = prior.support.fit(fitted)
    if (names, positives, folds, upstream) != (signed['training_names'], signed['training_positive'],
                                               signed['folds'], signed['upstream']):
        raise ValueError('The original name supervision changed')
    print('Rebuilt frozen venue and relation models on', len(batch), 'training frames', flush=True)
    return (original, rankers, extractor, heads, models['public_history'], relation), reference['rows']['val']


def closed_branches(frame, prefix, receipt, original, rankers, extractor, heads, model, relation_model):
    """Build the exact pre-route closed worlds without accessing evaluation labels."""
    _, turn = frame.key
    fields = receipt['fields']
    address = fields[receipt['controls']['frozen']]
    selected = aliases.names.candidates(prefix, original)[-1]
    prediction = aliases.relations.predict(prefix, original, relation_model)
    relative = aliases.relations.grounded_choices(
        prefix, original, aliases.relations.choices(prediction, turn, .65, True))[-1]
    witness = aliases.copy.history_evidence(prefix, fields, address, turn, original)
    for row, world in prior.branches(frame, prefix, receipt, original, rankers, extractor, heads, model):
        for proposal in (selected, relative):
            if any(proposal):
                world = prior.previous.patch(row, world, proposal, fields, prefix, turn)
                world = aliases.names.after_paid(row, world, proposal)
        bindings = prior.previous.post.bindings(row, world)
        proofs = aliases.copy.endpoint_proofs(bindings, row, witness)
        targets = [aliases.copy.selected_address(flags, atom, value, original, 'open_literal')
                   for flags, (atom, value) in zip(proofs, bindings[3:], strict=True)]
        options = tuple((h,) if h is not None else () for h in targets)
        control, _ = max(aliases.copy.compatible(row, bindings, options), key=lambda item: item[1])
        compact = replace(row, pools=(), features=(), correct=(), source=())
        yield compact, control, witness, proofs


def replay(frame, sources, prefix, receipts, models):
    fields = receipts['fields']
    paid = fields[receipts['controls']['frozen']]
    branches = tuple(closed_branches(frame, prefix, receipts, *models))
    scores = sum(route.experiment.public.values(row, route.baseline.replan(row, control, prefix, evidence, proofs), sources)
                 for row, control, evidence, proofs in branches)
    receipt = {'read': paid, 'section': frame.section, 'endpoints': frame.endpoints, 'scores': [scores]}
    return route.score(frame.key, (sources, prefix, fields, branches), receipt)


def verify_development(paths, models, saved):
    development = read_json(paths.development)
    if (tuple(development['arms']) != route.experiment.ARMS or development['implementation'] != sha(route.experiment.__file__)
            or development['source'] != sha(route.__file__)):
        raise ValueError('The route settings differ from the development archive')
    expected = index(development['records'], lambda row: tuple(row['key']))
    receipts = index(saved, lambda row: row['key'])
    raw = {d['dialogue_id']: d for d in (*old.read_split(paths.data, 'val')[0], *old.masked_development(paths.data)[0])}
    for frame, sources in join.compile_rows(paths):
        key, turn = frame.key
        prefix = join.visible_prefix(raw[key], turn)
        result = replay(frame, sources, prefix, receipts.pop(frame.key), models)
        if json.loads(json.dumps(result)) != expected.pop(frame.key):
            raise ValueError(f'Development replay did not reproduce the frozen decoder at {frame.key}')
    if expected or receipts:
        raise ValueError('The frozen development replay did not cover every frame')
    return len(development['records'])


def replay_historical(paths, parser, earlier, base, lexical, models):
    complete, strong = (read_json(p) for p in (paths.complete, paths.robust))
    if (strong['read_value'] != old.freeze_identity(paths) or complete['weight_sha'] != parser['weight_sha']
            or complete['reader_sha'] != sha(paths.reader) or complete['bundle_sha'] != sha(paths.artifact/'frozen.joblib')):
        raise ValueError('Historical controls have different frozen reader or base decoder')
    spans, correction, opened, guard = map(joblib.load, (paths.spans, paths.prior, paths.open_model, paths.guard))
    covered = {}
    for group, section, raw, frames in old.partitions(paths, 'test', parser, base, lexical):
        dialogues = {d['dialogue_id']: d for d in raw}
        previous = index(complete['records'][group], lambda row: (row['dialogue'], row['turn']))
        strongest = index(strong['records'][group], lambda row: (row['dialogue'], row['turn']))
        metadata = section == 'metadata'
        decoder = base['configuration'][section]['decoder']
        rows = []
        for frame in frames:
            case = frame.case
            key = case.dialogue, case.turn
            historical, matched = previous.pop(key), strongest.pop(key)
            fields = case.fields
            targets = [sorted(values) for values in case.reference]
            if (historical['candidates'] != [list(q) for q in fields] or targets != matched['reference']
                    or targets != historical['reference'] or list(case.sources) != matched['sources']
                    or list(case.sources) != historical['reference_sources'] or historical['source_labels'] != matched['endpoints']):
                raise ValueError(f'The original addresses or references changed for {key}')
            anchors = {m: fields.index(q) for m, q in join.other_queries(frame.rank).items()}
            features = [old.complete.features(frame, q, parser, earlier, decoder, metadata) for q in fields]
            selected = base['select'].choose(features, anchors)
            paid = fields[selected]
            for addr in [historical['selected'][m] for m in COMPLETE] + [matched['methods'][m]['clean']['field'] for m in ROBUST]:
                if tuple(addr) not in fields or addr[1] >= case.turn:
                    raise ValueError(f'A reviewed control used an illegal read at {key}')
            if list(paid) != matched['methods']['frozen']['clean']['field'] or paid[1] >= case.turn:
                raise ValueError(f'The original single read changed at {key}')
            prefix = join.visible_prefix(dialogues[case.dialogue], case.turn)
            predicted = join.predict_spans(spans, prefix)
            hints = join.field_text_hints(prefix, fields, predicted)
            typed = join.score(models[0], models[1], prefix)
            inputs = np.column_stack((join.query_features(frame, fields, predicted, hints, metadata),
                                      features, base['select'].scores(features)))
            update = join.OpenUpdate(join.StateCorrection(frame, paid, parser, earlier, decoder, join.SUPPORT, metadata),
                                     correction, predicted, hints)
            joined = join.record(frame, update, opened, guard, paid, inputs[selected], typed, predicted, section)
            initial = np.sum([join.values(s, (0,) * 5, case.sources) for s in joined.scenarios], axis=0)
            frozen = matched['methods']['frozen']
            np.testing.assert_allclose(initial, [frozen['exact'], frozen['source']], rtol=0., atol=1e-12, err_msg=str(key))
            result = replay(joined, case.sources, prefix, {'fields': fields, 'controls': {'frozen': selected}}, models)
            if result['endpoints'] != matched['endpoints']:
                raise ValueError(f'The endpoint count changed at {key}')
            candidate = result['scores'][route.experiment.ARMS.index(METHOD)]
            controls = {'joint_alias': result['baseline']}
            controls.update({f'robust_{m}': [matched['methods'][m]['exact'], matched['methods'][m]['source']] for m in ROBUST})
            controls.update({f'complete_{m}': [historical['expected'][m], historical['source'][m]] for m in COMPLETE})
            rows.append({'key': key, 'endpoints': result['endpoints'], 'read': paid, 'reference': targets,
                         'sources': case.sources, 'candidate': candidate, 'controls': controls, 'route': result})
        if previous or strongest:
            raise ValueError(f'Omitted historical frames from {group}')
        covered[group] = rows
        print('Matched raw frames and frozen controls:', group, len(rows), flush=True)
    if covered.keys() != complete['records'].keys() or covered.keys() != strong['records'].keys():
        raise ValueError('The historical cohort roster changed')
    return covered


def summarize(covered):
    family = 2 * len(covered) * len(CONTROLS)
    results = {}
    for group, rows in covered.items():
        candidate = np.asarray([r['candidate'] for r in rows])
        controls = np.asarray([[r['controls'][m] for m in CONTROLS] for r in rows])
        den = np.asarray([len(rows), sum(r['endpoints'] for r in rows)])
        intervals = route.intervals(rows, candidate[:, None, :] - controls, family)
        results[group] = {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'endpoints': int(den[1]),
                          'candidate_percent': (100. * candidate.sum(axis=0) / den).tolist(),
                          'controls': {m: {'percent': (100. * controls[:, i].sum(axis=0) / den).tolist(),
                                           'delta_lo_hi_pp': intervals[:, i].T.tolist()} for i, m in enumerate(CONTROLS)}}
    return family, results


def run(paths):
    paths.output.mkdir(parents=True)
    parser, earlier, _, base = join.expanded.models(paths.artifact)
    lexical = joblib.load(paths.reader)['vectorizer']
    models, receipts = fit(paths, parser, joblib.load(paths.venues))
    verified = verify_development(paths, models, receipts)
    identity = {k: sha(getattr(paths, k)) for k in ('reader', 'spans', 'prior', 'open_model', 'guard', 'venues', 'reference',
                                                   'training', 'joint', 'development', 'complete', 'robust')}
    atomic_json(paths.output/'freeze.json', {'method': METHOD, 'source': sha(__file__), 'route': sha(route.experiment.__file__),
                                            'verified_development_frames': verified, 'identity': identity})
    print('Exactly reproduced', verified, 'development frames before evaluating historical cohorts', flush=True)
    rows = replay_historical(paths, parser, earlier, base, lexical, models)
    family, results = summarize(rows)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'method': METHOD,
                'freeze': sha(paths.output/'freeze.json'), 'family_size': family, 'metrics': ['five_slots', 'copy_source'],
                'results': results, 'records': rows})
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'reader', 'artifact', 'prior', 'spans', 'open_model',
                 'guard', 'venues', 'reference', 'training', 'joint', 'development', 'complete', 'robust', 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
