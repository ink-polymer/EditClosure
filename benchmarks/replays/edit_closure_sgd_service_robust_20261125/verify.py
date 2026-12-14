"""Compute paired development intervals and audit model-agreement switches."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks import benchmark_edit_closure_sgd_service_robust as experiment
from experiments.io import atomic_json, sha


def intervals(rows, deltas, family):
    clusters = defaultdict(lambda: np.zeros(deltas.shape[1] + 1))
    for r, diff in zip(rows, deltas, strict=True):
        clusters[r['key'][0]] += np.r_[1., diff]
    units = np.array(list(clusters.values()))
    rng = np.random.default_rng(90217)
    draws = []
    for _ in range(200):
        x = units[rng.integers(len(units), size=(1000, len(units)))].sum(axis=1)
        draws.append(x[:, 1:] / x[:, :1])
    lo, hi = np.quantile(np.concatenate(draws), (.025/family, 1.-.025/family), axis=0)
    return 100. * np.column_stack((deltas.mean(axis=0), lo, hi)), len(clusters)


def validate(result, ranking):
    rows = result['records']
    prior = {tuple(r['key']): r for r in ranking['records']}
    assert len(rows) == len(prior) == 758
    for row in rows:
        old = prior.pop(tuple(row['key']))
        assert row['fixed'] == old['choices']['fixed'] and row['history'] == old['history']
        assert row['selected']['pooled'] == old['choices']['without_mentions_terminal']
        assert all(t <= row['key'][-1] for _, t in row['history'])
        assert all(0 <= q < len(row['history']) for q in row['selected'].values())
        scores, clean = np.asarray(row['scores']), np.asarray(row['clean'])
        assert scores.shape == (len(row['history']), len(experiment.MODES))
        assert ((scores >= 0.) & (scores <= 1. + 1e-12)).all() and ((clean == 0) | (clean == 1)).all()
        np.testing.assert_allclose(scores[:, 0], np.asarray(old['returns'])[:, -1], rtol=0., atol=1e-12)
        np.testing.assert_allclose(row['forecasts']['pooled'], old['forecast']['without_mentions_terminal'], rtol=0., atol=1e-12)
        np.testing.assert_array_equal(clean[:, 0], np.asarray(old['clean'])[:, -1])
        q = row['selected']['agreement']
        fixed = row['fixed']
        forecasts = np.asarray([row['forecasts'][m] for m in experiment.AGREEMENT])
        if q != fixed:
            assert (forecasts[:, q] - forecasts[:, fixed] > 1e-12).all()
        assert q == experiment.agree(row['forecasts'], fixed)
        if not row['backoff_pairs']:
            np.testing.assert_array_equal(scores[:, ::2], scores[:, 1::2])
    assert not prior
    return rows


def candidates(rows, extended=False):
    mode_index = experiment.MODES.index
    def score(row, name, selection):
        return row['scores'][selection][mode_index(name)]

    system = np.array([score(r, 'robust_schema', r['selected']['agreement']) for r in rows])
    baseline = np.array([r['archive_scores']['refit_pair_hurdle'] for r in rows])
    pooled = np.array([score(r, 'pooled', r['selected']['pooled']) for r in rows])
    comparators = {'old_strongest': baseline, 'previous_pooled': pooled}
    comparators.update({f'same_decoder_{p}': np.array([score(r, 'robust_schema', r['shared_choices'][p]) for r in rows])
                        for p in experiment.rank.SHARED})
    if extended:
        comparators.update({f'old_{name}': np.array([r['archive_scores'][name] for r in rows])
                            for name in rows[0]['archive_scores'] if name != 'refit_pair_hurdle'})
        comparators.update({f'{m}_terminal': np.array([score(r, m, r['selected'][m]) for r in rows])
                            for m in experiment.MODES if m != 'pooled'})
    return system, comparators


def verify(paths):
    result, previous = map(experiment.rank.load, (paths.development, paths.ranking))
    assert result['ranking'] == sha(paths.ranking) and result['source'] == sha(experiment.__file__)
    assert result['stage'] == 'development' and tuple(result['modes']) == experiment.MODES
    assert result['rate'] == experiment.rank.RATE and sum(v['frames'] for v in result['training'].values()) == 5629
    rows = validate(result, previous)
    omitted = {'Homes_1', 'Hotels_1'}
    seen = set(result['reader_training_services'])
    assert set(result['training']) <= seen
    panels = {'all': rows, 'without_homes_and_hotels': [r for r in rows if r['key'][1] not in omitted],
              'unseen_services': [r for r in rows if r['key'][1] not in seen]}
    comparisons = {key: candidates(value, extended=(key == 'all')) for key, value in panels.items()}
    family = sum(len(others) for _, others in comparisons.values())
    summaries = {}
    for key, (sys, others) in comparisons.items():
        data = panels[key]
        delta = np.column_stack([sys - v for v in others.values()])
        band, n = intervals(data, delta, family)
        oracle = np.array([max(v[-1] for v in r['scores']) for r in data])
        contrasts = {m: {'baseline_percent': 100. * float(y.mean()), 'delta_lo_hi_pp': b.tolist()}
                     for (m,y), b in zip(others.items(), band, strict=True)}
        summaries[key] = {'frames': len(data), 'dialogues': n, 'candidate_percent': 100. * float(sys.mean()),
                          'decoder_oracle_percent': 100. * float(oracle.mean()),
                          'dialogues_with_read_headroom': len({r['key'][0] for r, gap in zip(data, oracle - sys, strict=True) if gap > 1e-12}),
                          'zero_oracle_frames': int(np.sum(oracle == 0.)), 'contrasts': contrasts}
        print(key, summaries[key], flush=True)

    by = defaultdict(list)
    for r in rows:
        by[r['key'][1]].append(r)
    per_service = {}
    for name, records in sorted(by.items()):
        sys, others = candidates(records)
        per_service[name] = {'frames': len(records), 'schema_support': sum(bool(r['backoff_pairs']) for r in records),
                             'candidate': 100. * float(sys.mean()), 'previous': 100. * float(others['previous_pooled'].mean()),
                             'strongest_old': 100. * float(others['old_strongest'].mean())}
    s, others = comparisons['all']
    fixed = others['same_decoder_fixed']
    train_max = {name: max(v['group_excess_nll']) for name, v in result['fit'].items()}
    print('Service-level results', per_service, flush=True)
    print('Largest training-group excess NLL', train_max, flush=True)
    atomic_json(paths.output, {'development': sha(paths.development), 'ranking': sha(paths.ranking), 'source': sha(__file__),
                               'family': family, 'panels': summaries, 'per_service': per_service, 'train_max_excess_nll': train_max,
                               'switches': sum(r['selected']['agreement'] != r['fixed'] for r in rows),
                               'switched_gains': int(np.sum(s > fixed + 1e-12)), 'switched_losses': int(np.sum(s < fixed - 1e-12))})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('development', 'ranking', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    verify(cli.parse_args())
