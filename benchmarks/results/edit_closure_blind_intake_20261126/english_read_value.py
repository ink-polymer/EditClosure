"""Evaluate current frozen English address selection on the original development frames."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_candidate_read_value as acquisition
from benchmarks import edit_closure_fresh_english_replay as previous
from benchmarks.edit_closure_open_replan import materialize
from benchmarks.results.edit_closure_directed_endpoints_20261124.verify import intervals
from benchmarks.results.edit_closure_public_plan_20261126 import replay as public_plan
from experiments.io import atomic_json, sha


JOIN, RAW = previous.JOIN, previous.RAW
ROOT = previous.BASE/'edit_closure_postread_source_20261125'
MODELS = previous.BASE/'edit_closure_public_plan_20261126/frozen-venue.joblib'
METHODS = ('frozen', 'ec2', 'mi', 'analytic', 'posterior_value', 'preserve_source_value', 'oracle_state')
FAMILY = 2*2*(len(METHODS)-1)


def load(paths):
    fitted, heads = previous.shared.models(paths)
    identity, route = joblib.load(MODELS)
    if identity != {k: sha(getattr(paths, k)) for k in public_plan.ARTIFACTS}:
        raise ValueError('Counterfactual venue fit differs from the frozen training data')
    if sha(paths.weights/'model.safetensors') != fitted[0]['weight_sha']:
        raise ValueError('This diagnostic requires the original MPNet')
    from types import SimpleNamespace
    return SimpleNamespace(fitted=fitted, route=route, heads=heads, catalog=previous.intake.read(paths.catalog)['catalog'],
                           patterns=previous.TRANSPORT.old.prior.consensus.patterns(route[0].venue_counts))


def table(frame, key, prefix, messages, chosen, inputs, spans, hints, typed, section, models):
    parser, old, _, base, _, _, correction, opened, guard, _ = models.fitted
    fields = frame.case.fields
    paid = fields[chosen]
    decoder = base['configuration'][section]['decoder']
    change = JOIN.StateCorrection(frame, paid, parser, old, decoder, JOIN.SUPPORT, section == 'metadata')
    update = JOIN.OpenUpdate(change, correction, spans, hints)
    joined = JOIN.record(frame, update, opened, guard, paid, inputs[chosen], typed, spans, section)
    view = RAW.bundle(joined, frame.case.sources, prefix, {'fields': fields, 'controls': {'frozen': chosen}}, models.route)
    predictions = {}
    for event, plans in previous.route_worlds(view, key, paid, messages, models):
        plan = plans['candidate']
        picked = previous.ROUTE.public.source_signature(plan.world)
        for value in previous.response_values(event):
            if value in predictions:
                raise ValueError(f'The closed response table repeated a read value at {key}/{paid}')
            predictions[value] = plan.render(materialize(plan.world, paid, value)), picked
    return change.read, predictions


def add_label(frame, paid, placeholder):
    masked = replace(frame.case, hidden={paid: placeholder})
    return replace(frame, rank=replace(frame.rank, case=masked))


def score(frame, paid, names, predictions):
    actual = frame.case.hidden[paid]
    if predictions.keys() != set(names) | {actual}:
        raise ValueError('The one-read decoder did not cover the full factual response law')
    points = {}
    for value, (answer, picked) in predictions.items():
        points[value] = (int(all(v in ref for v, ref in zip(answer, frame.case.reference, strict=True))),
                         sum(i >= 0 and i == j for i, j in zip(frame.case.sources, picked, strict=True)))
    expected = .75*np.asarray(points[actual]) + .25*np.mean([points[n] for n in names], axis=0)
    return expected, points[actual]


def inspect(frame, prefix, section, messages, reference, models):
    case = frame.case
    key = case.dialogue, case.turn
    public = public_plan.public_frame(frame)
    parser, old, _, base, _, span_model, *_ = models.fitted
    fields = case.fields
    decoder = base['configuration'][section]['decoder']
    meta = section == 'metadata'
    spans = JOIN.predict_spans(span_model, prefix)
    hints = JOIN.field_text_hints(prefix, fields, spans)
    typed = JOIN.score(*models.route[:2], prefix)
    original = [previous.trippy.complete.features(public, q, parser, old, decoder, meta) for q in fields]
    chosen = {m: fields.index(q) for m, q in JOIN.other_queries(public.rank).items()}
    base_index = base['select'].choose(original, chosen)
    if list(fields[base_index]) != reference['read']:
        raise ValueError(f'Public masking changed the frozen read choice at {key}')
    inputs = np.column_stack((JOIN.query_features(public, fields, spans, hints, meta), original, base['select'].scores(original)))

    # Build all pre-read utilities from an in-vocabulary placeholder. Neither
    # the true routed response nor any terminal label is in this pass.
    simulated, proxies = [], []
    for i, q in enumerate(fields):
        names, lexical = public.case.priors[q]
        before = add_label(public, q, names[int(lexical.argmax())])
        read, pred = table(before, key, prefix, messages, i, inputs, spans, hints, typed, section, models)
        simulated.append((read.names, pred))
        proxies.append(acquisition.forecast(public.rank, read, lexical, pred))
    choices = {k: chosen[k] for k in ('ec2', 'mi', 'analytic')}
    choices.update(frozen=base_index, posterior_value=acquisition.select(proxies, base_index, protect_source=False),
                   preserve_source_value=acquisition.select(proxies, base_index, protect_source=True))

    expected, clean = [], []
    # The factual log and labels first enter here. Each counterfactual arm uses
    # one address, and the oracle is computed separately from the selectors.
    for i, q in enumerate(fields):
        names, pred = simulated[i]
        factual = case.hidden[q]
        if factual not in pred:
            scored = add_label(public, q, factual)
            _, pred = table(scored, key, prefix, messages, i, inputs, spans, hints, typed, section, models)
        noisy, one = score(frame, q, names, pred)
        expected.append(noisy)
        clean.append(one)
    best = max(range(len(fields)), key=lambda i: (expected[i][0], expected[i][1], i == base_index))
    choices['oracle_state'] = best
    np.testing.assert_allclose(expected[base_index], reference['scores'][-1], atol=1e-12, rtol=0., err_msg=str(key))
    if list(clean[base_index]) != reference['clean'][-1]:
        raise ValueError(f'Factual replay changed at {key}')
    return {'key': key, 'endpoints': reference['endpoints'], 'fields': fields, 'selected': choices,
            'public_value': np.asarray(proxies).tolist(), 'expected': np.asarray(expected).tolist(), 'clean': clean}


def summarize(rows):
    values = np.asarray([[r['expected'][r['selected'][m]] for m in METHODS] for r in rows])
    diff = values[:, 1:] - values[:, :1]
    diff[np.abs(diff) < 1e-12] = 0.
    bands = intervals(rows, diff, FAMILY).transpose(1, 2, 0)
    counts = [len(rows), sum(r['endpoints'] for r in rows)]
    return {'frames': counts[0], 'copy_labels': counts[1],
            'accuracy': dict(zip(METHODS, (100.*values.sum(axis=0)/counts).tolist(), strict=True)),
            'compared_to_frozen_pp': dict(zip(METHODS[1:], bands.tolist(), strict=True)),
            'switched': {m: sum(r['selected'][m] != r['selected']['frozen'] for r in rows) for m in METHODS[1:]},
            'repairs': {m: np.sum(diff[:, i] > 1e-12, axis=0).tolist() for i, m in enumerate(METHODS[1:])},
            'regressions': {m: np.sum(diff[:, i] < -1e-12, axis=0).tolist() for i, m in enumerate(METHODS[1:])}}


def run(paths):
    models = load(paths)
    source = previous.intake.read_english(paths.data/'val.json.zip', 'val.json')
    archive = previous.intake.read(ROOT/'route-development.json')['records']
    expected = {tuple(r['key']): r for rows in archive.values() for r in rows}
    parser, _, _, selector, reader = models.fitted[:5]
    groups = {}
    for _, section, raw, frames in JOIN.old.partitions(paths, 'val', parser, selector, reader['vectorizer']):
        public = {d['dialogue_id']: d for d in raw}
        rows = []
        for i, frame in enumerate(frames, 1):
            case = frame.case
            key = case.dialogue, case.turn
            prefix = JOIN.visible_prefix(public[key[0]], key[1])
            log = source[key[0].split(':', 1)[1]]['messages'][:key[1]] if section == 'metadata' else ()
            rows.append(inspect(frame, prefix, section, log, expected.pop(key), models))
            if i % 40 == 0 or i == len(frames):
                print(section, i, '/', len(frames), 'fixed legal-address menus', flush=True)
        groups[section] = {'summary': summarize(rows), 'records': rows}
        print(section, groups[section]['summary'], flush=True)
    if expected:
        raise ValueError('Not all original development frames were replayed')
    atomic_json(paths.output, {'stage': 'development_diagnostic', 'source': sha(__file__), 'policy': sha(acquisition.__file__),
                               'venue_fit': sha(MODELS), 'archive': sha(ROOT/'route-development.json'), 'read_budget': 1,
                               'family': FAMILY, 'groups': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'past', 'weights', 'features', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
