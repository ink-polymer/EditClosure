"""Estimate error-bucket frequencies without extrapolating the banking collision."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benchmarks.results.edit_closure_sgd_complement_risk_20261125 import replay as scan
from experiments.io import atomic_json, sha


audit, rule, train = scan.audit, scan.rule, scan.train
BASE, LITERAL, EPS = scan.BASE, scan.LITERAL, scan.EPS
MODES = ('empirical_expected', 'empirical_public_bound', 'empirical_legal_bound')
CONTROLS = (*scan.DEV_CONTROLS, *rule.MODES)


def signature(service, features, available):
    return service.rsplit('_', 1)[0] == 'Banks', tuple(bool(v) for v in features[1:]), tuple(bool(v) for v in available)


def levels(key):
    banking, evidence, available = key
    return (key, (banking, None, available), (None, None, available))


def fit(records):
    buckets = []
    for row in records:
        key = signature(row['key'][1], row['design'], np.asarray(row['prior'][0]) > 0.)
        buckets.extend((level, row['key'][0], row['target']) for level in levels(key))
    count = Counter((key, dialogue) for key, dialogue, _ in buckets)
    support = Counter(key for key, _ in count)
    laws = defaultdict(lambda: np.zeros(3))
    for key, dialogue, target in buckets:
        laws[key][target] += 1./count[key, dialogue]
    return laws, support


def predict(model, key):
    laws, support = model
    available = np.asarray(key[-1])
    # Ignore tiny dialogue groups rather than giving one repeated correction its own rate.
    base = next((laws[k] for k in levels(key) if support[k] >= 10), np.zeros(3))
    posterior = np.where(available, base+.5, 0.)
    return posterior/posterior.sum()


def crossfit(rows, partitions):
    services = np.asarray([r['key'][1] for r in rows])
    active = [signature(r['key'][1], r['design'], np.asarray(r['prior'][0]) > 0.) for r in rows]
    estimate = np.empty((len(rows), 3))
    for split in partitions:
        fitting = np.flatnonzero(np.isin(services, split['fit']))
        testing = np.flatnonzero(np.isin(services, split['held']))
        model = fit([rows[i] for i in fitting])
        for j in testing:
            estimate[j] = predict(model, active[j])
    target = np.asarray([r['target'] for r in rows])
    starting = np.asarray([r['prior'][0] for r in rows])
    bank = np.asarray([k[0] for k in active])
    return {m: train.old.scoring(starting[select], estimate[select], target[select])
            for m, select in (('all', np.ones(len(rows), dtype=bool)), ('nonbank', ~bank), ('bank', bank))}


def choice(visible, prefix, original, newer, fixed, model):
    before = original['addresses'][BASE]
    states, scope, supports, tables, _, _, _ = scan.prior.decisions(visible, prefix, fixed, original['addresses'])
    group, design = train.bucket_inputs(visible, prefix, states, scope)
    compatible = group == 0
    assert compatible.sum() == newer['measurements'][LITERAL]['public_state_count']
    protected = scan.prior.rule.supported_states(tables[before], supports[before], compatible)
    guard = [protected <= scan.prior.rule.supported_states(t, s, compatible) for t, s in zip(tables, supports, strict=True)]
    assert guard == newer['measurements'][LITERAL]['guard']
    menus = list(audit.budget.decode.branches(visible, prefix, *fixed[:2]))
    for menu in menus:
        np.testing.assert_array_equal(states, menu.states)
    joint = menus[0].prior
    product = audit.CAL.energy.independent(joint, states, tuple(map(len, visible.domains)))
    masses = predict(model, signature(visible.service, design, np.bincount(group, minlength=3) > 0))
    corrected = [p*(np.divide(masses, sums, out=np.zeros_like(masses), where=sums > 0.))[group]
                 for p in (joint, product) for sums in (rule.mass(p, group),)]
    channels = [m.noisy_joint/m.prior for m in menus]
    _, forecasts, _, _ = rule.selection(group, np.ones(1), corrected, [np.zeros((1, 2))]*2, channels,
                                         tables, supports, guard, before, scan.RATE, scan.MARGIN)
    forecasts = forecasts[1:]
    methods = {}
    for mode, gains in zip(MODES, forecasts, strict=True):
        q = max((i for i, legal in enumerate(guard) if legal), key=gains.__getitem__)
        methods[mode] = q if gains[q] > scan.MARGIN else before
    return states, tables, group, masses, forecasts, methods


def dev_rows(stream, fixed, model, original, count, calibrated):
    book = {tuple(r['key']): (r, c, s) for r, c, s in zip(original, count, calibrated, strict=True)}
    assert all(r['key'] == c['key'] == s['key'] for r, c, s in book.values())
    rows = []
    for d, p in stream:
        old, count_row, saved = book.pop((p.cluster, p.service, p.turn))
        assert old['history'] == [[q, stamp] for q, (stamp, *_) in p.anchors]
        states, tables, group, masses, panel, chosen = choice(scan.shared.masked(d, p.turn), p, old, count_row, fixed, model)
        truth, responses = audit.RANK.factual(d, p)
        target, = np.flatnonzero((states == truth).all(axis=1))
        assert int(group[target]) == saved['group'] and int(target) == old['target'] and [v-2 for v in responses] == old['observed']
        rewards = [scan.prior.effective_score(table, target, response-2) for table, response in zip(tables, responses, strict=True)]
        np.testing.assert_allclose(rewards, old['returns'], atol=EPS, rtol=0.)
        new = {k: saved[k].copy() for k in ('scores', 'clean', 'noise', 'addresses')}
        for m, q in chosen.items():
            new['addresses'][m] = q
            new['scores'][m], new['clean'][m], new['noise'][m] = rewards[q]
        rows.append({**new, 'key': old['key'], 'group': int(group[target]), 'empirical': masses.tolist(),
                     'forecasts': panel.tolist(), 'guard': saved['guard']})
    assert not book and len(rows) == 758
    return rows


def summarize(groups, inherited):
    comparisons = [(m, c) for m in MODES for c in CONTROLS]
    family = inherited+len(groups)*len(comparisons)
    summary = {}
    for group, rows in groups.items():
        scores = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*MODES, *CONTROLS)}
        delta = np.column_stack([scores[m]-scores[c] for m, c in comparisons])
        delta[np.abs(delta) < EPS] = 0.
        bands, dialogues = audit.REPLAY.archive.intervals(rows, delta, family)
        effects = {m: {'switches': sum(r['addresses'][m] != r['addresses'][BASE] for r in rows),
                       'clean_losses': sum(r['clean'][m] < r['clean'][BASE] for r in rows),
                       'clean_repairs': sum(r['clean'][m] > r['clean'][BASE] for r in rows)} for m in MODES}
        percent = {m: float(100.*s.mean()) for m, s in scores.items()}
        summary[group] = {'frames': len(rows), 'dialogues': dialogues, 'percent': percent, 'events': effects,
                          'paired_pp': {f'{m}/{c}': v.tolist() for (m, c), v in zip(comparisons, bands, strict=True)}}
        print(group, {m: percent[m] for m in (*MODES, LITERAL)}, effects, flush=True)
    return family, summary


def run(paths):
    records = audit.read(paths.training.resolve())
    assert records['source'] == sha(train.__file__) and records['rule'] == sha(rule.__file__)
    audit_only = crossfit(records['records'], records['partitions'])
    model = fit(records['records'])
    stream, fixed, split, _, inputs, digest = audit.load_run(paths.data)
    assert records['input_models'] == inputs
    root = paths.previous.resolve()
    seal = audit.read(root/'freeze.json')
    assert seal['development'] == sha(root/'development.json') and seal['training'] == sha(paths.training)
    assert seal['one_read'] == 1 and seal['rate'] == scan.RATE and seal['margin'] == scan.MARGIN
    assert seal['inputs'] == inputs and seal['dataset'] == digest
    old, count, saved = (audit.read(p/'development.json') for p in (scan.ORIGINAL, scan.COUNT/'run', root))
    seq = dev_rows(stream, fixed, model, old['records'], count['records'], saved['records'])
    seen = set(split['seen_services'])
    groups = {'all': seq, 'seen': [r for r in seq if r['key'][1] in seen], 'unseen': [r for r in seq if r['key'][1] not in seen]}
    family, results = summarize(groups, saved['family'])
    atomic_json(paths.output, {'records': seq, 'summary': results, 'training_crossfit': audit_only, 'family': family,
                              'source': sha(__file__), 'training': sha(paths.training), 'previous': sha(root/'freeze.json'),
                              'stage': 'development_only'})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'training', 'previous', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    run(cli.parse_args())
