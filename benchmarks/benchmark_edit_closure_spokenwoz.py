"""Evaluate frozen EditClosure and all matched controls on the full SpokenWOZ roster."""

from argparse import ArgumentParser
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_act_alias_replay as act_alias
from . import benchmark_edit_closure_act_route as act
from . import benchmark_edit_closure_address_grounding as address
from . import benchmark_edit_closure_paid_consensus as consensus
from . import benchmark_edit_closure_paid_spelling as spelling
from . import benchmark_edit_closure_postread_source as post
from . import benchmark_edit_closure_postread_source_replay as locked
from . import benchmark_edit_closure_read_value as read_value
from . import benchmark_edit_closure_robust_five_slot as robust
from . import benchmark_edit_closure_route_names as names
from . import benchmark_edit_closure_route_observation_guard as observation
from . import benchmark_edit_closure_route_public_choice as public_choice
from . import benchmark_edit_closure_transport_intent as transport
from . import benchmark_edit_closure_venue_alias_decode as venue_alias
from . import edit_closure_spokenwoz as spoken
from .results.edit_closure_directed_endpoints_20261124.verify import intervals


BASE = Path(__file__).parent / 'results'
ARTIFACTS = {
    'reader': 'edit_closure_calibrated_20261124/frozen.joblib',
    'prior': 'edit_closure_state_correction_20261124/frozen.joblib',
    'spans': 'edit_closure_open_update_20261124/spans.joblib',
    'open_model': 'edit_closure_open_update_20261124/frozen.joblib',
    'guard': 'edit_closure_acceptance_20261124/selective-frozen.joblib',
    'venues': 'edit_closure_venue_binding_20261124/rankers.joblib',
    'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
    'training': 'edit_closure_venue_crossfit_20261124/development.json',
    'joint': 'edit_closure_joint_venues_20261125/development.json',
    'development': 'edit_closure_route_resilience_20261125/route-development.json',
    'candidate': 'edit_closure_route_names_20261125/development.json',
    'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
    'robust': 'edit_closure_robust_20261124/five-frozen.joblib',
    'old_policy': 'edit_closure_read_value_20261124/frozen.joblib',
    'train': 'edit_closure_read_value_20261124/train.joblib',
}
PARENT = BASE / 'edit_closure_postread_source_20261125/history/freeze.json'
CONTROLS, PRIMARY = locked.CONTROLS, locked.PRIMARY
FAMILY = 150
join, raw_replay = locked.previous.rebuild.join, locked.previous.rebuild.raw_replay
upstream = locked.previous.rebuild.upstream


def field_receipts(frame, prefix_spans, hints, inputs, anchors, decoder, fitted):
    """Build the same public features and counterfactual scores as the robust control."""
    parser, earlier, _, _, correction, opened, guard = fitted
    case = frame.case
    updates = [read_value.OpenUpdate(read_value.StateCorrection(frame, q, parser, earlier, decoder,
                   read_value.SUPPORT, False), correction, prefix_spans, hints) for q in case.fields]
    extra = [read_value.public_simulation(update, case.priors[update.field], opened, guard, row)
             for update, row in zip(updates, inputs, strict=True)]
    outcomes = [list(read_value.expanded.outcomes(update)) for update in updates]
    trial = read_value.expanded.Trial((case.dialogue, case.turn), 'ordinary', case.fields, anchors, inputs, outcomes,
                                     case.reference, case.sources, 'spokenwoz')
    issued, = read_value.selective.envelope([trial], opened, opened['decoder'])
    estimates = (read_value.selective.gate_predictions([issued], guard['model'])[0]
                 if any(p is not None for q in issued for p in q) else issued)
    family, cost, threshold = guard['winner']['setting']
    if family == 'retain':
        estimates = [[None for _ in q] for q in estimates]
    reads = tuple(read_value.selective.measure(trial, i, issued, estimates, cost, threshold, True)
                  for i in range(len(updates)))
    receipt = read_value.FieldReceipts(trial.key, 'spokenwoz', 'ordinary', np.column_stack((inputs, extra)),
              anchors, reads, sum(i >= 0 for i in case.sources), case.reference, case.sources)
    return receipt, updates[anchors['frozen']]


def route_scores(view, shared, extractor, patterns, models, catalog):
    """Evaluate the exact frozen succession of one-read route decoders."""
    initial = upstream.route.score(shared['key'], view, {**shared, 'scores': [shared['initial']]})
    routed = names.score(view, initial)
    routed['clean'] = [list(v) for v in routed['clean']]
    guarded = observation.score(view, initial, routed)
    guarded['clean'] = [list(v) for v in guarded['clean']]
    choice = public_choice.score(view, guarded)
    agreed = consensus.score(view, choice, extractor.venue_counts, patterns)
    spelled = spelling.score(view, agreed, extractor.venue_counts, patterns)
    grounded = address.frame(view, spelled, extractor, patterns)
    grounded['read'] = list(grounded['read'])
    transported = transport.frame(view, grounded, extractor, patterns)
    enabled = transport.METHODS.index('offered_venue')
    protected = {**shared, 'marker': False, 'score': transported['scores'][enabled],
                 'clean': transported['clean'][enabled]}
    shared_write = act.frame(view, protected, (), False, extractor, patterns)
    scores = {
        'joint_alias': (initial['baseline'], initial['clean']['accuracy'][0]),
        'previous_route': (initial['scores'][-1], initial['clean']['accuracy'][-1]),
        'prior': (routed['scores'][-1], routed['clean'][-1][0]),
        'previous_protection': (guarded['scores'][-1], guarded['clean'][-1][0]),
        'source_preserving': (choice['scores'][-1], choice['clean'][-1][0]),
        'route_agreement': (agreed['scores'][1], agreed['clean'][1][0]),
        'spelling_guard': (spelled['scores'][-1], spelled['clean'][-1][0]),
        'address_grounded': (grounded['scores'][transport.OLD_COLUMN], grounded['clean'][transport.OLD_COLUMN][0]),
        'protected_baseline': (protected['score'], protected['clean'][0]),
        'text_shared_write': (shared_write['scores'][3], shared_write['clean'][3][0]),
        'act_shared_write': (shared_write['scores'][-1], shared_write['clean'][-1][0]),
    }
    shared_write['controls'] = {k: v[0] for k, v in scores.items()
                                if k in act_alias.previous.CONTROLS}
    shared_write['controls'].update(shared['upstream_controls'])
    shared_write = json.loads(json.dumps(shared_write))
    alias = act_alias.frame(view, shared_write, (), extractor, patterns)
    legal = venue_alias.frame(view, shared_write, alias, False, extractor, patterns, models, catalog)
    final = post.frame(view, shared_write, legal, False, extractor, patterns, models, catalog)
    scores.update({'alias_conservation': (alias['scores'][-1], alias['clean'][-1][0]),
                   'legal_with_aliases': (legal['scores'][-1], legal['clean'][-1][0]),
                   PRIMARY: (final['scores'][-1], final['clean'][-1][0])})
    return scores


def score_frame(frame, prefix, fitted, models, old_policy, robust_policy, catalog, patterns):
    parser, earlier, prior, base, _, opened, guard = fitted
    case = frame.case
    fields = case.fields
    decoder = base['configuration']['ordinary']['decoder']
    spans = join.predict_spans(models['spans'], prefix)
    hints = join.field_text_hints(prefix, fields, spans)
    old_features = [read_value.complete.features(frame, q, parser, earlier, decoder, False) for q in fields]
    anchors = {name: fields.index(q) for name, q in join.other_queries(frame.rank).items()}
    anchors['frozen'] = selected = base['select'].choose(old_features, anchors)
    inputs = np.column_stack((join.query_features(frame, fields, spans, hints, False), old_features,
                              base['select'].scores(old_features)))
    receipt, update = field_receipts(frame, spans, hints, inputs, anchors, decoder, fitted)
    frozen = robust.to_state(receipt, old_policy)
    estimates, = robust.forecasts([frozen], robust_policy['models'])
    choice = robust.selected(frozen, estimates, robust_policy['winner']['setting'])
    chosen = {'replan': choice, **frozen.controls}
    scores, reads = {}, {}
    for name, i in chosen.items():
        measured = receipt.reads[i]
        if tuple(measured['clean']['field']) != fields[i]:
            raise ValueError(f'Robust reader changed its address at {receipt.key}')
        scores[f'robust_{name}'] = (measured['exact'], int(measured['clean']['correct']))
        reads[f'robust_{name}'] = fields[i]
    controls = {f'robust_{k}': [receipt.reads[i]['exact'], receipt.reads[i]['source']] for k, i in chosen.items()}
    classic = read_value.complete.compare_records(frame, frame, parser, earlier, prior, base, 'ordinary')
    read_value.complete.certify([classic])
    for name in upstream.COMPLETE:
        scores[f'complete_{name}'] = (classic['expected'][name], int(classic['clean'][name]['correct']))
        controls[f'complete_{name}'] = [classic['expected'][name], classic['source'][name]]
        reads[f'complete_{name}'] = classic['selected'][name]
    paid = fields[selected]
    route_models = models['route']
    typed = join.score(*route_models[:2], prefix)
    joined = join.record(frame, update, opened, guard, paid, inputs[selected], typed, spans, 'ordinary')
    start = np.sum([join.values(s, (0,) * 5, case.sources) for s in joined.scenarios], axis=0)
    np.testing.assert_allclose(start, controls['robust_frozen'], rtol=0., atol=1e-12)
    view = raw_replay.bundle(joined, case.sources, prefix, {'fields': fields, 'controls': {'frozen': selected}}, route_models)
    shared = {'key': receipt.key, 'read': list(paid), 'endpoints': receipt.endpoints, 'section': 'ordinary',
              'initial': start, 'upstream_controls': controls}
    routed = route_scores(view, shared, route_models[0], patterns, route_models[1], catalog)
    scores.update({name: (noisy[0], clean) for name, (noisy, clean) in routed.items()})
    reads.update(dict.fromkeys(routed, paid))
    if set(scores) != {PRIMARY, *CONTROLS} or scores.keys() != reads.keys():
        raise ValueError('The matched control roster changed')
    if any(q not in fields or q[1] >= case.turn for q in reads.values()):
        raise ValueError(f'A method used an unapproved read at {receipt.key}')
    values = np.asarray(list(scores.values()))
    if not np.isfinite(values).all() or np.any(values < -1e-12) or np.any(values > 1 + 1e-12):
        raise ValueError(f'Invalid accuracy at {receipt.key}')
    return {'key': receipt.key, 'fields': fields, 'reads': reads, 'scores': scores,
            'reference': [sorted(v) for v in case.reference]}


def summary(rows):
    methods = (PRIMARY, *CONTROLS)
    values = np.array([[r['scores'][method] for method in methods] for r in rows])
    difference = values[:, :1] - values[:, 1:]
    difference[np.abs(difference) < 1e-12] = 0.
    # Both metrics are five-slot exact match. Each therefore has one denominator unit per frame.
    bounds = intervals([{**r, 'endpoints': 1} for r in rows], difference, FAMILY)
    return {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}),
            'percent': dict(zip(methods, (100 * values.mean(axis=0)).tolist(), strict=True)),
            'primary_minus_control_pp': dict(zip(CONTROLS, bounds.transpose(1, 2, 0).tolist(), strict=True))}


def run(paths):
    paths.artifact = BASE / 'edit_closure_complete_20261124'
    for name, path in ARTIFACTS.items():
        setattr(paths, name, BASE / path)
    parent = upstream.read_json(PARENT)
    digests = {name: sha(getattr(paths, name)) for name in ARTIFACTS}
    if (parent['primary'] != PRIMARY or tuple(parent['controls']) != CONTROLS or parent['source'] != sha(locked.__file__)
            or sha(paths.artifact/'parser.joblib') != parent['parser']
            or any(digests[k] != parent['inputs'][k] for k in digests.keys() & parent['inputs'].keys())):
        raise ValueError('The original candidate or frozen pipeline has changed')
    fitted = (*join.expanded.models(paths.artifact), *map(joblib.load, (paths.prior, paths.open_model, paths.guard)))
    parser, earlier, prior, base, _, opened, guard = fitted
    old_policy, robust_policy = map(joblib.load, (paths.old_policy, paths.robust))
    if (robust_policy['provenance'] != robust.provenance(paths)
            or old_policy['integrity'] != read_value.freeze_identity(paths)
            or old_policy['train'] != digests['train'] or opened['integrity'] != read_value.expanded.integrity(paths)
            or guard['integrity']['inputs'] != read_value.acceptance.identity(paths)):
        raise ValueError('The frozen strong and open decoder controls have changed')
    paths.output.mkdir()
    freeze = paths.output / 'freeze.json'
    atomic_json(freeze, {'runner_sha': sha(__file__), 'adapter_sha': sha(spoken.__file__), 'parent_sha': sha(PARENT),
                         'artifacts': digests, 'primary': PRIMARY, 'controls': CONTROLS, 'read_budget': 1,
                         'family': FAMILY, 'rate': join.RATE, 'metrics': ['five_slot_25_percent', 'five_slot_clean'],
                         'cohorts': ['distinct_multiwoz_ids', 'all_eligible'], 'roster': sha(paths.roster)})
    models, receipts = upstream.fit(paths, parser, joblib.load(paths.venues))
    verified = raw_replay.verify_development(paths, models, receipts)
    if verified != 356:
        raise ValueError('The historical raw pipeline no longer reproduces the complete development ledger')
    catalog = upstream.read_json(paths.catalog)['catalog']
    patterns = consensus.consensus.patterns(models[0].venue_counts)
    models = {'route': models, 'spans': joblib.load(paths.spans)}
    lexical = joblib.load(paths.reader)['vectorizer']
    print(f'Reproduced {verified} original development frames before scoring', flush=True)

    def evaluate(frame, dialogue):
        prefix = join.visible_prefix(dialogue, frame.case.turn)
        return score_frame(frame, prefix, fitted, models, old_policy, robust_policy, catalog, patterns)

    raw, acts, roster = spoken.release(paths.release, paths.data, paths.past, paths.sgd)
    signed = upstream.read_json(paths.roster)
    if any(signed[k] != v for k, v in roster.items()) or signed['adapter_sha'] != sha(spoken.__file__):
        raise ValueError('The raw release differs from its frozen roster')
    dialogue, matrix, digest = read_value.complete.projection(raw, acts, lexical, paths.weights, paths.cache/'spokenwoz', parser)
    if digest != signed['input_text_sha'] or sha(paths.cache/'spokenwoz'/'dstc9-250.npz') != signed['embedding_sha']:
        raise ValueError('The new text embeddings do not match the roster')
    frames = read_value.make_frames(dialogue, matrix, parser)
    expected = {(r['dialogue'], t) for r in roster['dialogues'] for t in r['turns']}
    actual = [(f.case.dialogue, f.case.turn) for f in frames]
    if len(actual) != len(expected) or set(actual) != expected or any(f.case.sources != (-1, -1) for f in frames):
        raise ValueError('The scored roster differs from the complete label-safe release roster')
    dialogues = {r['dialogue_id']: r for r in raw}
    distinct = {r['dialogue'] for r in roster['dialogues'] if not r['multiwoz_id_match']}
    rows = []
    for i, frame in enumerate(frames, 1):
        rows.append(evaluate(frame, dialogues[frame.case.dialogue]))
        if i % 25 == 0 or i == len(frames):
            print(f'Scored {i}/{len(frames)} SpokenWOZ frames against all {len(CONTROLS)} controls', flush=True)
    groups = {'distinct_multiwoz_ids': summary([r for r in rows if r['key'][0] in distinct]),
              'all_eligible': summary(rows)}
    atomic_json(paths.output/'results.json', {'stage': 'external_five_slot_evaluation', 'freeze': sha(freeze),
                                             'development_reproduced': verified, 'summary': groups, 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    spoken.parse_inputs(cli)
    for name in ('features', 'roster'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
