"""Measure the information in one read on both frozen public DMR panels."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_dmr as bench
from . import replay_edit_closure_dmr_test as replica


METRICS = bench.METRICS[:3]
CONTROLS = ('no_read', 'uniform_eligible_address', 'uniform_response_at_terminal_address')
FAMILY = 1158 + 2*len(bench.CHANNELS)*len(METRICS)*len(CONTROLS)
SCOPE = 'frozen_post_hoc_read_signal_on_public_dmr'


def panel(args, test):
    names = ('train', 'test', 'dev') if test else ('train', 'dev', 'test')
    paths = SimpleNamespace(**{**vars(args), **dict(zip(('train', 'dev', 'test'), (getattr(args, n) for n in names), strict=True)),
                               'cache': args.test_cache if test else args.dev_cache,
                               'primary': args.archive})
    folder = args.archive/'test-replication' if test else args.archive
    lock_path, prediction_path = (folder/name for name in ('lock.json', 'prediction-scores.json'))
    with patch.object(bench, 'FAMILY', replica.FAMILY if test else bench.FAMILY):
        frozen, train, source, retained = (replica.test_lock if test else bench.lock)(paths)
    if json.loads(json.dumps(frozen)) != bench.read(lock_path):
        raise ValueError('The original training, source roster or scoring guard changed')
    original = bench.read(prediction_path)
    evidence = bench.read(folder/'scores.json')
    if (original['lock'] != sha(lock_path) or evidence['lock'] != original['lock']
            or evidence['prediction_scores'] != sha(prediction_path)):
        raise ValueError('The archived prediction rows changed')
    return paths, train, source, retained, original['rows'], {'lock': original['lock'], 'predictions': sha(prediction_path)}


def one_frame(case, values, gold, embeddings, heads, archived):
    policy = bench.policy
    ctx = policy.Context(case, embeddings, heads)
    selected = ctx.select()
    eligible = np.flatnonzero(ctx.prior[True].max(axis=0) >= policy.ROUTE_SUPPORT)
    if ctx.fallback not in eligible:
        eligible = np.asarray([ctx.fallback])
    addresses = {k: [case.fields[q].turn, case.fields[q].node] for k, q in selected.items()}
    if archived['reads'] != addresses or not set(selected.values()) <= set(eligible):
        raise ValueError('A frozen one-read address or its public eligibility changed')
    paid = selected['terminal']
    address_scores = {q: np.asarray(bench.rescore(case, values, gold, ctx, q, False)['candidate'])
                      for q in eligible}
    scores = address_scores[paid]
    for method, q in selected.items():
        original_name = 'candidate' if method == 'terminal' else method
        np.testing.assert_allclose(archived['scores'][original_name], address_scores[q], rtol=0., atol=1e-12)
    start = ctx.materialize(ctx.start[True], None, None)
    no_read = bench.plan_hits(case, values, gold, start)[:len(METRICS)]
    # IID-25 = .75 * factual + .25 * uniform under the fixed response decoder.
    noise_only = (scores[1]-(1.-policy.NOISE)*scores[0])/policy.NOISE
    possible = np.asarray(list(address_scores.values()))
    state_oracle = possible[:, :, 0].max(axis=0)
    exact_oracle = possible[:, :, 2].max(axis=0)
    if np.any(noise_only < -1e-12) or np.any(noise_only > np.array([1, len(gold), len(gold), 1])+1e-12):
        raise ValueError('The original response branches lost score mass')
    return {'key': [case.dialogue, case.turn], 'endpoints': len(gold), 'eligible': len(eligible),
            'factual_inside_report_alphabet': (case.fields[paid].kind, values[paid]) in ctx.value_index,
            'terminal': scores[:, :len(METRICS)].tolist(), 'no_read': [no_read.tolist()]*2,
            'uniform_eligible_address': possible.mean(axis=0)[:, :len(METRICS)].tolist(),
            'uniform_response_at_terminal_address': [noise_only[:len(METRICS)].tolist()]*2,
            'state_oracle': state_oracle.tolist(), 'exact_address_oracle': exact_oracle.tolist()}


def summary(rows):
    gate = bench.gate
    clusters = [{'key': [r['key'][0]], 'endpoints': r['endpoints']} for r in rows]
    raw = np.asarray([[r[k] for k in ('terminal', *CONTROLS)] for r in rows])
    if not np.isfinite(raw).all():
        raise ValueError('A paired response table is invalid')
    rule = {'metrics': ['state', 'copy_source'], 'controls': list(CONTROLS)}
    ci = {}
    for i, channel in enumerate(bench.CHANNELS):
        values = raw[:, :, i, :]
        type_panel = gate.comparisons(clusters, values[:, :, :2], rule, FAMILY)
        exact_panel = gate.comparisons(clusters, values[:, :, [0, 2]], rule, FAMILY)
        ci[channel] = dict(zip(METRICS, (type_panel['state'], type_panel['copy_source'], exact_panel['copy_source']),
                               strict=True))
    links = sum(r['endpoints'] for r in rows)
    return {'frames': len(rows), 'dialogues': len({r['key'][0] for r in rows}), 'links': links,
            'multiple_eligible_addresses': sum(r['eligible'] > 1 for r in rows),
            'terminal_factual_in_report_alphabet': sum(r['factual_inside_report_alphabet'] for r in rows),
            'metrics': ci, 'clairvoyant_ceiling_pct': {
                key: dict(zip(bench.CHANNELS, (100.*np.asarray([r[key] for r in rows]).sum(axis=0)/d).tolist(), strict=True))
                for key, d in (('state_oracle', len(rows)), ('exact_address_oracle', links))}}


def run(args):
    panels = {p: panel(args, p == 'test') for p in ('dev', 'test')}
    frozen = {'stage': SCOPE, 'source': sha(__file__), 'family': FAMILY, 'controls': list(CONTROLS),
              'draws': bench.DRAWS, 'weights': bench.task.snapshot.FILES, 'read_budget': 1,
              'replacement_rate': bench.policy.NOISE, 'models': sha(args.heads),
              'panels': {p: v[-1] for p, v in panels.items()}}
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output/'lock.json'
    atomic_json(lock_path, frozen, replace=False)
    heads = joblib.load(args.heads)
    result, receipts = {}, {}
    for name, (paths, train, source, retained, original, _) in panels.items():
        indexed = {tuple(r['key']): r for r in original}
        embeddings = bench.task.features(paths.cache, train, source, args.weights)
        rows = []
        for case, values, gold in bench.task.examples(retained):
            rows.append(one_frame(case, values, gold, embeddings, heads, indexed.pop((case.dialogue, case.turn))))
        if indexed or len(rows) != len(original):
            raise ValueError('The read-signal diagnostic omitted previously locked frames')
        print(f'{name}: {len(rows)} frames reproduce the four archived read arms', flush=True)
        receipts[name] = rows
        result[name] = summary(rows)
    rows_path = args.output/'paired-rows.json'
    atomic_json(rows_path, {'lock': sha(lock_path), 'panels': receipts}, replace=False)
    atomic_json(args.output/'scores.json', {'stage': SCOPE, 'lock': sha(lock_path), 'paired_rows': sha(rows_path),
                                            'family': FAMILY, 'panels': result}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('train', 'dev', 'test', 'heads', 'fit', 'dev-cache', 'test-cache', 'weights', 'archive', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
