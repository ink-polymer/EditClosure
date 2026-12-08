"""Replay named directional evidence on the three original English cohorts."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_postread_source_replay as prior
from . import edit_closure_native_directional as new
from .edit_closure_open_replan import materialize, opening


screen, parent = prior.development, prior.previous
trial, route = screen.trial, screen.route
MODES = ('typed_peer_route', 'named_copy', 'named_fill')
CONTROLS = (MODES[0], *prior.CONTROLS)


def artifacts(args):
    root = Path(__file__).resolve().parent/'results'
    postread = root/'edit_closure_postread_source_20261125'
    files = {'artifact': 'edit_closure_complete_20261124',
             'reader': 'edit_closure_calibrated_20261124/frozen.joblib',
             'spans': 'edit_closure_open_update_20261124/spans.joblib',
             'open_model': 'edit_closure_open_update_20261124/frozen.joblib',
             'prior': 'edit_closure_state_correction_20261124/frozen.joblib',
             'guard': 'edit_closure_acceptance_20261124/selective-frozen.joblib',
             'venues': 'edit_closure_venue_binding_20261124/rankers.joblib',
             'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
             'training': 'edit_closure_venue_crossfit_20261124/development.json',
             'joint': 'edit_closure_joint_venues_20261125/development.json',
             'development': 'edit_closure_route_resilience_20261125/route-development.json',
             'capture': 'edit_closure_route_resilience_20261125/branches.joblib',
             'candidate': 'edit_closure_route_names_20261125/development.json',
             'archive': 'edit_closure_route_names_replay_20261125/historical.json',
             'prior_history': 'edit_closure_paid_consensus_20261125/historical.json',
             'spelling_history': 'edit_closure_paid_spelling_20261125/historical.json',
             'address_history': 'edit_closure_address_grounding_20261125/historical.json',
             'transport_history': 'edit_closure_transport_intent_20261125/historical.json',
             'guarded_dev': 'edit_closure_transport_intent_20261125/public-guard.json',
             'act_dev': 'edit_closure_act_route_20261125/development.json.gz',
             'act_history': 'edit_closure_act_route_20261125/historical.json.gz',
             'ready': 'edit_closure_act_route_20261125/alias-development.json',
             'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
             'screen': 'edit_closure_venue_alias_catalog_20261125/frozen-development.json',
             'alias_history': 'edit_closure_act_alias_replay_20261125/historical.json.gz',
             'candidate_dev': 'edit_closure_postread_source_20261125/route-development.json',
             'venue_history': 'edit_closure_venue_alias_catalog_20261125/historical.json.gz'}
    for key, path in files.items():
        setattr(args, key, root/path)
    return postread/'history/freeze.json'


def frame(view, receipt, old, metadata, extractor, config, patterns, models, catalog):
    sources, prefix, fields, _ = view
    key, paid = tuple(receipt['key']), tuple(receipt['read'])
    assert key == tuple(old['key']) and paid == tuple(old['read']) and paid in fields and paid[1] < key[1]
    lines = {t: trial.old.canonical(line) for t, _, line in prefix}
    request = receipt['selected']
    anchors = tuple(tuple(tuple(q) for q in slot) for slot in receipt['exact_anchors'])
    (_, options), _ = screen.previous.decoder.addressed(prefix, fields, lines, extractor, models, catalog)
    lookup = screen.candidate.witnesses(prefix, fields, lines, extractor)
    events = trial.events(view, key, extractor, patterns)
    sequence = screen.previous.prior.diagnostic.frozen.prior.prior.guarded_plans(
        events, metadata, trial.METHODS.index('offered_venue'))
    score = trial.old.prior.current.upstream.previous.observed_score
    evidence = new.commitment(prefix, config['places'])
    totals = np.zeros((3, 2))
    fixes, losses, clean, mass, trace = np.zeros((2, 2)), np.zeros((2, 2)), None, 0., []
    for event, base in sequence:
        assert event.field == paid
        joint = route.replan(event, base, request, anchors, lines, shared_write=True)
        protected = screen.guard.conserve(event, base, joint)
        aliased = screen.previous.prior.completion.apply(event, protected, options, lines, extractor.venue_counts,
                                                         allow_unwitnessed=True)
        initial = screen.previous.decoder.normalize(event, aliased, lines, catalog)
        control = screen.candidate.restore(event, initial, request, fields, lines, lookup, catalog,
                                           extractor.venue_counts, typed_peer=True)
        plans = (control, *(new.apply(event, control, evidence, fields, lines, extractor.venue_counts, fill=fill)
                            for fill in (False, True)))
        assert all(opening(p.world) in (None, paid) for p in plans)
        assert all(a in fields for p in plans for a in p.world.plan if isinstance(a, tuple) and a not in control.world.plan)
        points = np.asarray([score(p, event, event.response, sources) for p in plans])
        values = [p.render(materialize(p.world, paid, event.response)) for p in plans]
        signs = [route.public.source_signature(p.world) for p in plans]
        assert values[0] == values[1] and all(v[:3] == values[0][:3] for v in values)
        change = points[1:]-points[0]
        totals += event.weight*points
        fixes += event.weight*np.maximum(change, 0.)
        losses += event.weight*np.maximum(-change, 0.)
        mass += event.weight
        factual = event.clean is not None
        if factual:
            assert clean is None
            clean = points.tolist()
        if event.weight > 0 and (len(set(values)) > 1 or len(set(signs)) > 1):
            trace.append({'weight': event.weight, 'clean': factual, 'response': event.response, 'scores': points.tolist(),
                          'values': values, 'types': signs, 'plans': [p.world.plan for p in plans], 'gold_types': sources})
    assert clean is not None and clean[0] == old['clean'][-1] and abs(mass-1.) < 1e-12
    np.testing.assert_allclose(totals[0], old['scores'][-1], rtol=0., atol=1e-12)
    np.testing.assert_allclose(totals[1:]-totals[0], fixes-losses, rtol=0., atol=1e-12)
    return {'key': key, 'read': paid, 'endpoints': old['endpoints'], 'scores': totals.tolist(), 'clean': clean,
            'fix': fixes.tolist(), 'loss': losses.tolist(), 'trace': trace, 'names': [v.token if v else None for v in evidence[1]]}


def compare(groups, historical):
    controls = CONTROLS if historical else (MODES[0],)
    family = 2*len(groups)*len(controls)*2
    output = {}
    for name, rows in groups.items():
        counts = len(rows), sum(r['endpoints'] for r in rows)
        scores = np.asarray([r['scores'] for r in rows])
        baseline = np.stack((scores[:, 0], *(np.asarray([r['controls'][k] for r in rows]) for k in controls[1:])), axis=1)
        delta = (scores[:, 1:, None, :]-baseline[:, None, :, :]).reshape(len(rows), -1, 2)
        delta[np.abs(delta) < 1e-12] = 0.
        limits = parent.screen.prior.intervals(rows, delta, family).transpose(1, 2, 0).reshape(2, len(controls), 2, 3)
        summary = {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'endpoints': counts[1],
                   'accuracy': dict(zip(MODES, (100.*scores.sum(axis=0)/counts).tolist(), strict=True)),
                   'controls': dict(zip(controls, (100.*baseline.sum(axis=0)/counts).tolist(), strict=True)),
                   'paired_pp': {m: dict(zip(controls, v.tolist(), strict=True)) for m, v in zip(MODES[1:], limits, strict=True)},
                   'fix': np.asarray([r['fix'] for r in rows]).sum(axis=0).tolist(),
                   'loss': np.asarray([r['loss'] for r in rows]).sum(axis=0).tolist()}
        print(name, summary['accuracy'], 'fix/loss', summary['fix'], summary['loss'], flush=True)
        output[name] = summary
    return family, output


def run(paths):
    lock_path = artifacts(paths)
    read = parent.rebuild.upstream.read_json
    old = read(lock_path)
    inputs = {k: sha(getattr(paths, k)) for k in prior.ARTIFACTS}
    assert old['inputs'] == inputs and old['source'] == sha(prior.__file__)
    assert old['parser'] == sha(paths.artifact/'parser.joblib') and old['implementation'] == sha(screen.candidate.__file__)
    parser = joblib.load(paths.artifact/'parser.joblib')
    config = parser['routes']
    extractor = trial.prior.VenueEvidence(config['places'], config['vocab'])
    patterns = trial.old.prior.consensus.patterns(extractor.venue_counts)
    models = joblib.load(paths.venues)['models']
    catalog = read(paths.catalog)['catalog']

    def evaluate(view, act, reference, metadata):
        return frame(view, act, reference, metadata, extractor, config, patterns, models, catalog)

    fit = read(paths.candidate_dev)
    assert fit['inputs']['capture'] == sha(paths.capture) and fit['source'] == sha(screen.__file__)
    views = joblib.load(paths.capture)['frames']
    acts = json.loads(decompress(paths.act_dev.read_bytes()))['records']
    groups = {}
    for group, rows in acts.items():
        groups[group] = [evaluate(views.pop(tuple(a['key'])), a, b, group == 'metadata')
                         for a, b in zip(rows, fit['records'][group], strict=True)]
    assert not views and {k: len(v) for k, v in groups.items()} == {'ordinary': 218, 'metadata': 138}
    ci, summary = compare(groups, False)
    choice = MODES[0]
    for j, m in enumerate(MODES[1:]):
        if all(not any(s['loss'][j]) and any(s['fix'][j]) and
               any(a[1] > 0 for a in s['paired_pp'][m][MODES[0]]) for s in summary.values()):
            choice = m
    paths.output.mkdir()
    atomic_json(paths.output/'development.json', {'source': sha(__file__), 'family': ci, 'summary': summary, 'records': groups})
    seal = paths.output/'freeze.json'
    atomic_json(seal, {'source': sha(__file__), 'witness': sha(new.__file__), 'names': sha(new.names_only.__code__.co_filename),
                      'prior': sha(lock_path), 'inputs': inputs, 'parser': old['parser'], 'read_budget': 1, 'noise': .25,
                      'mode': choice, 'stage': 'historical_diagnostic', 'development': sha(paths.output/'development.json')})
    print('Locked', choice, 'before historical replay', flush=True)
    references = read(lock_path.with_name('historical.json'))
    assert references['freeze'] == sha(lock_path)
    labels = read(paths.archive)
    named = json.loads(decompress(paths.act_history.read_bytes()))['records']
    acts = {tuple(r['key']): (k == 'metadata_taxi', r) for k, rows in named.items() for r in rows}

    def score(view, reference):
        metadata, row = acts.pop(tuple(reference['key']))
        measured = evaluate(view, row, reference, metadata)
        measured['controls'] = reference['controls']
        assert set(measured['controls']) == set(prior.CONTROLS)
        return measured

    result = parent.rebuild.scored_cohorts(paths, references, labels, score)
    assert not acts
    ci, summary = compare(result, True)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(seal), 'family': ci,
                'summary': summary, 'records': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
