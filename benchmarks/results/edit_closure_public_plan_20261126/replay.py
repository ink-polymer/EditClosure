"""Build a public-text counterfactual with the label-masked frozen decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import benchmark_edit_closure_route_replay as archive
from benchmarks import edit_closure_public_plan as policy
from benchmarks.edit_closure_crosswoz import ARCHIVES, read_split
from benchmarks.edit_closure_entities import log_fields
from benchmarks.edit_closure_open_replan import materialize
from benchmarks.edit_closure_open_spans import visible_prefix
from benchmarks.results.edit_closure_directed_endpoints_20261124.verify import intervals
from benchmarks.results.edit_closure_endpoint_feedback_20261126 import replay as previous
from benchmarks.results.edit_closure_frozen_noise_20261125 import audit, replay as lexical
from experiments.io import atomic_json, sha


JOIN = archive.join
PRIOR = Path(previous.__file__).parent/'run'
ARTIFACTS = ('reference', 'training', 'joint', 'venues', 'spans')
SCOPES = ('whole', 'all_supported', 'read', 'read_or_route')
METHODS = ('endpoint_feedback', 'whole_plan', 'supported_components', 'read_components', 'read_or_route_components')
FAMILY = 2 * (len(METHODS)-1) * 2


def train_claims(paths, models):
    extractor = models[0]
    dialogues, acts, _ = read_split(paths.data, 'train')
    raw = {d['dialogue_id']: d for d in dialogues}
    records = []
    source = joblib.load(paths.reference)['rows']['train']
    for row in source:
        k, t = row['key']
        fields = row['fields']
        paid = fields[row['controls']['frozen']]
        prefix = visible_prefix(raw[k], t)
        request = audit.TRANSPORT.choice.names.route.normalized_route(prefix, t)
        transport = audit.TRANSPORT.intent.analyze(prefix, station_queries=True, require_reply=True)
        if transport.transit is not None and not transport.explicit_taxi:
            request = None
        lines, options, _, normalized = lexical.claim(prefix, fields, paid, extractor)
        venue, role, name = policy.nominate(paid, request, fields, prefix, lines, options, normalized,
                                           extractor.venue_counts[paid[0]])
        turn, = (step for step in raw[k]['turns'] if int(step['turn_id']) == paid[1])
        truth = dict(log_fields(turn, acts[k][turn['turn_id']]))[paid[0]]
        records.append({'key': row['key'], 'read': paid, 'venue': venue, 'direction': role, 'hypothesis': name,
                        'training_label': truth})
    assert len(records) == 1834
    claimed = [r for r in records if r['hypothesis'] is not None]
    counts = {'frames': len(records), 'certified': len(claimed),
              'exact': sum(r['hypothesis'] == r['training_label'] for r in claimed),
              'disagreements': sum(r['hypothesis'] is None and r['venue'] is not None for r in records)}
    print('Training text-only hypothesis audit', counts, flush=True)
    return {'records': records, 'summary': counts, 'release': ARCHIVES['train']}


def public_frame(frame):
    """Discard held-out response, state and source labels before predicting."""
    empty = (frozenset(),)*5
    case = replace(frame.case, hidden={}, reference=empty, sources=(-1, -1))
    prefix = replace(frame.rank.turn, reference=empty, explicit=(None,)*5)
    return replace(frame, rank=replace(frame.rank, case=case, turn=prefix))


def single_scenario(frame, update, name, features, typed, spans, section, opened, verifier):
    """Apply the existing decoder for one proposed string outside the replacement alphabet."""
    case = frame.case
    field = update.field
    candidate = update.alternatives(name)
    choices = (candidate.base, *candidate.alternatives)
    worlds = tuple(JOIN.expanded.with_response(w, field, name) for w in choices)
    row = JOIN.expanded.Outcome(audit.RATE, np.empty(0), np.empty(0), candidate.features, field, None, worlds)
    trial = JOIN.expanded.Trial((case.dialogue, case.turn), section, (field,), {}, features[None, :], [[row]], (), (), section)
    options, estimates = JOIN.route.frozen_forecast(trial, opened, verifier)
    option, estimate = options[0][0], estimates[0][0]
    _, risk, threshold = verifier['winner']['setting']
    best = option[0] if estimate is not None and estimate[0]-risk*estimate[1] > threshold else 0
    pools, covariates = JOIN.binding_pools(frame, update, choices[best], choices, field, name, typed, spans)
    event = JOIN.scenario(pools, covariates, case, field, name, (name,), None, audit.RATE, 1, worlds)
    return JOIN.Frame(trial.key, section, (event,), 0)


def snapshot(event, earlier, original, estimate, direction, lines):
    single = policy.shared.apply(event, original, estimate, lines)
    best = policy.endpoint.apply(event, single, direction, lines, bind=True)
    underlying = materialize(best.world, event.field, event.response)
    return policy.Plan(best.world.plan, underlying, audit.project(best, event, earlier))


def evaluate(view, act, expected, context, events, hyp):
    sources, lines, estimate, direction = context
    paid = tuple(act['read'])
    scores = np.zeros((len(METHODS), 2))
    gains = np.zeros((len(METHODS)-1, 2, 2))
    traces = Counter()
    clean, mass = None, 0.
    for event, original, earlier in events:
        active = hyp is not None or (estimate is not None and paid in original.world.plan) or (
            direction is not None and original.world.plan[paid[0]] == paid)
        observations = {event.response: event.weight}
        if active:
            observations = {value: audit.RATE/event.alphabet for value in event.alternatives}
            if event.clean is not None:
                observations[event.clean] = observations.get(event.clean, 0.) + 1.-audit.RATE
        assert abs(sum(observations.values())-event.weight) < 1e-12
        for value, weight in observations.items():
            row = replace(event, response=value)
            base = snapshot(row, earlier, original, estimate, direction, lines)
            alternatives = (base, *(policy.apply(row, base, hyp, view[2], lines, act['selected'], scope=scope) for scope in SCOPES))
            result = np.asarray([(int(all(v in t for v, t in zip(plan.shown, event.reference, strict=True))),
                                  sum(a == b and b >= 0 for a, b in zip(plan.sources, sources, strict=True)))
                                 for plan in alternatives])
            scores += weight*result
            mass += weight
            gains[:, 0] += weight*np.maximum(result[1:]-result[0], 0.)
            gains[:, 1] += weight*np.maximum(result[0]-result[1:], 0.)
            if value == event.clean:
                assert clean is None
                clean = result.tolist()
            if any(p != base for p in alternatives[1:]):
                key = (tuple(p.shown for p in alternatives), tuple(p.sources for p in alternatives),
                       tuple(tuple(int(v) for v in row) for row in result), value == event.clean)
                traces[key] += weight
    assert clean is not None and abs(mass-1.) < 1e-12 and clean[0] == expected['clean'][3]
    np.testing.assert_allclose(scores[0], expected['scores'][3], atol=1e-12, rtol=0.)
    np.testing.assert_allclose(scores[1:]-scores[0], gains[:, 0]-gains[:, 1], atol=1e-12, rtol=0.)
    return {'key': act['key'], 'read': paid, 'endpoints': expected['endpoints'], 'scores': scores.tolist(),
            'clean': clean, 'fix_loss': gains.tolist(),
            'trace': [{'display': d, 'sources': s, 'scores': p, 'factual': f, 'weight': m}
                      for (d, s, p, f), m in traces.items()]}


def run(paths):
    acts, views, _, reveal = audit.load(paths)
    parent = audit.parent.read(PRIOR/'development.json')
    seal = audit.parent.read(PRIOR/'freeze.json')
    assert seal['rule'] == sha(policy.endpoint.__file__) and seal['source'] == sha(previous.__file__)
    assert parent['freeze'] == sha(PRIOR/'freeze.json') and seal['read_budget'] == 1
    identity, frozen_models = joblib.load(paths.models)
    assert identity == {name: sha(getattr(paths, name)) for name in ARTIFACTS}
    parser, old, _, frozen = JOIN.expanded.models(paths.artifact)
    vectorizer = joblib.load(paths.reader)['vectorizer']
    spans_model, correction, opened, verifier = (joblib.load(getattr(paths, name)) for name in ('spans', 'prior', 'open_model', 'guard'))
    references = {row['key']: row for row in joblib.load(paths.reference)['rows']['val']}
    expected = {tuple(a['key']): (g, a, r) for g, actions in acts.items()
                for a, r in zip(actions, parent['records'][g], strict=True)}
    paths.output.mkdir()
    pre = paths.output/'training.json'
    atomic_json(pre, train_claims(paths, reveal))
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'prior': sha(PRIOR/'development.json'), 'models': sha(paths.models), 'training': sha(pre),
                       'source': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
                       'noise': audit.RATE, 'family': FAMILY, 'methods': METHODS})
    records = {g: [] for g in acts}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, frozen, vectorizer):
        decoder = frozen['configuration'][section]['decoder']
        meta = section == 'metadata'
        prompts = {d['dialogue_id']: d for d in raw}
        for item in frames:
            k, t = item.case.dialogue, item.case.turn
            key = k, t
            g, act, received = expected.pop(key)
            receipt = references.pop(key)
            view = views.pop(key)
            fields = item.case.fields
            q = fields[receipt['controls']['frozen']]
            assert fields == view[2] == receipt['fields'] and list(q) == act['read']
            assert visible_prefix(prompts[k], t) == view[1]
            (labels, lines, _, normalized, options), contexts = audit.frame_context(view, act, meta, reveal)
            public, direction, name = policy.nominate(q, act['selected'], fields, view[1], lines, options, normalized,
                                                      reveal[0].venue_counts[q[0]])
            guess = None
            if name is not None:
                frame = public_frame(item)
                spans = JOIN.predict_spans(spans_model, view[1])
                typed = JOIN.score(reveal[0], reveal[2], view[1])
                hints = JOIN.field_text_hints(view[1], fields, spans)
                public_features = [JOIN.old.complete.features(frame, h, parser, old, decoder, meta) for h in fields]
                index = receipt['controls']['frozen']
                covariates = np.column_stack((JOIN.query_features(frame, fields, spans, hints, meta), public_features,
                                             frozen['select'].scores(public_features)))[index]
                update = JOIN.OpenUpdate(JOIN.StateCorrection(frame, q, parser, old, decoder, JOIN.SUPPORT, meta), correction, spans, hints)
                synthetic = single_scenario(frame, update, name, covariates, typed, spans, section, opened, verifier)
                branches = tuple(archive.closed_branches(synthetic, view[1], receipt, *frozen_models))
                _, hypothetical = audit.frame_context(((-1, -1), view[1], fields, branches), act, meta, reveal)
                (scenario, baseline, early), = hypothetical
                assert scenario.field == q and scenario.response == name and not scenario.clean
                alternate = snapshot(scenario, early, baseline, public, direction, lines)
                if any(atom == q and value == name for atom, value in zip(alternate.atoms, alternate.raw, strict=True)):
                    guess = name, alternate
            result = evaluate(view, act, received, (labels, lines, public, direction), contexts, guess)
            result.update(hypothesis=name, usable=guess is not None, hypothetical_state=guess[1].shown if guess else None)
            records[g].append(result)
        print(section, 'matched frames', len(records[g]), flush=True)
    assert not expected and not views and not references
    report = summarize(records)
    passed = {method: all(all(ci[1] > 0. for ci in row['paired_pp'][method]) for row in report.values())
              and all(r['clean'][i][0] >= r['clean'][0][0] for rows in records.values() for r in rows)
              for i, method in enumerate(METHODS[1:], 1)}
    atomic_json(paths.output/'development.json', {'records': records, 'report': report, 'freeze': sha(lock), 'gate_pass': passed})
    print('Development gate', passed, flush=True)


def summarize(groups):
    report = {}
    for group, rows in groups.items():
        scores = np.asarray([r['scores'] for r in rows])
        delta = scores[:, 1:]-scores[:, :1]
        delta[np.abs(delta) < 1e-12] = 0.
        bands = intervals(rows, delta, FAMILY).transpose(1, 2, 0)
        n, endpoints = len(rows), sum(r['endpoints'] for r in rows)
        stat = {'point': dict(zip(METHODS, (100.*scores.sum(axis=0)/[n, endpoints]).tolist(), strict=True)),
                'paired_pp': dict(zip(METHODS[1:], bands.tolist(), strict=True)),
                'clean': np.asarray([r['clean'] for r in rows]).sum(axis=0).tolist(),
                'named': sum(r['hypothesis'] is not None for r in rows), 'usable': sum(r['usable'] for r in rows),
                'fixes_losses': np.asarray([r['fix_loss'] for r in rows]).sum(axis=0).tolist()}
        report[group] = stat
        print(group, stat, flush=True)
    return report


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'features', 'weights', 'cache', 'models', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
