"""Evaluate conditioned value forecasts with the same adjusted SGD decoder at each address."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_conditioned_selection as rule
from benchmarks.results.edit_closure_sgd_noise_allocation_20261125 import confirmed
from experiments.io import atomic_json, sha


audit, prior = confirmed.audit, confirmed.prior
RATE, MARGIN, EPS = prior.RATE, prior.MARGIN, prior.EPS
BASE = 'confirmed_same_address'
MATCHED = (BASE, *confirmed.CONTROLS)
BASELINES = ('allocated_ec2', 'allocated_independent', 'allocated_mi')


def decisions(visible, prefix, fixed, original):
    states, _, scope, picks, supports, controls, _ = confirmed.public_policy(visible, prefix, fixed, original)
    incumbent = controls[BASE][0]
    tables = []
    for q in range(len(picks)):
        address, table, _, _ = confirmed.rule.select(picks, supports, scope, q, RATE, MARGIN, allow_switch=False)
        assert q == address
        tables.append(table)
    for m in (BASE, *BASELINES):
        q, ref, _, _ = controls[m]
        np.testing.assert_array_equal(tables[q], ref)
    frozen, shape, _, _ = fixed
    utility = []
    for menu, table, support in zip(audit.budget.decode.branches(visible, prefix, frozen, shape), tables, supports, strict=True):
        np.testing.assert_array_equal(menu.states, states)
        product = audit.CAL.energy.independent(menu.prior, states, tuple(map(len, visible.domains)))
        utility.append(rule.expected(menu.noisy_joint/menu.prior, table, support, menu.prior, product, scope, RATE))
    panel = np.asarray(utility)
    choices, guard = rule.select(panel, tables, supports, scope, incumbent, MARGIN)
    return states, scope, supports, tables, panel, choices, guard


def effective_score(table, target, actual):
    hits = table == target
    clean, noise = int(hits[actual]), float(hits.mean())
    return (1.-RATE)*clean+RATE*noise, clean, noise


def frame(dialogue, prefix, old, fixed, probe):
    mask = audit.CAL.shared.previous.masked
    fields = [[slot, stamp] for slot, (stamp, *_) in prefix.anchors]
    assert fields == old['history'] and all(t <= prefix.turn for _, t in fields)
    states, scope, supports, tables, forecast, choices, permitted = decisions(mask(dialogue, prefix.turn), prefix, fixed, old['addresses'])
    if probe:
        hidden = replace(dialogue, turns=tuple(replace(t, earlier_call=dict.fromkeys(t.earlier_call, '<hidden>'), reference=())
                                               for t in dialogue.turns))
        s, c, p, t, f, d, g = decisions(mask(hidden, prefix.turn), prefix, fixed, old['addresses'])
        for left, right in zip((states, scope, *supports, *tables, forecast), (s, c, *p, *t, f), strict=True):
            np.testing.assert_array_equal(left, right)
        assert choices == d and permitted == g
    reference, response = audit.RANK.factual(dialogue, prefix)
    target, = np.flatnonzero(np.all(states == reference, axis=1))
    response = [y-2 for y in response]
    assert response == old['observed'] and int(target) == old['target'] and bool(scope[target]) == old['target_confirmed']
    measures = [effective_score(table, target, y) for table, y in zip(tables, response, strict=True)]
    results = {k: v.copy() for k, v in old.items() if k in ('scores', 'clean', 'noise', 'addresses')}
    for m in (BASE, *BASELINES):
        np.testing.assert_allclose(measures[old['addresses'][m]], [old[k][m] for k in ('scores', 'clean', 'noise')],
                                   atol=EPS, rtol=0.)
    for m, q in choices.items():
        results['addresses'][m] = q
        for k, value in zip(('scores', 'clean', 'noise'), measures[q], strict=True):
            results[k][m] = value
    return {'key': old['key'], 'history': fields, 'forecast': forecast.tolist(), 'allowed_by_guard': permitted,
            'target_in_scope': bool(scope[target]), 'support_realized': old['support_realized'], 'returns': measures,
            'observed': response, 'target': int(target), 'tables': [v.tolist() for v in tables],
            'controls': old['controls'], 'probe': probe, **results}


def replay(stream, old, fixed):
    ledger = {tuple(r['key']): r for r in old}
    rows, probes = [], 0
    for dialogue, prefix in stream:
        prior_row = ledger.pop((prefix.cluster, prefix.service, prefix.turn))
        probe = probes < 6 and prior_row['num_confirmed'] < prior_row['num_explicit']
        rows.append(frame(dialogue, prefix, prior_row, fixed, probe))
        probes += probe
    assert not ledger and probes == 6
    return rows


def summarize(groups, *, history):
    controls = (*MATCHED, *confirmed.historical.CONTROLS) if history else MATCHED
    comparisons = [(m, c) for m in rule.MODES for c in controls]+[('oracle', BASE)]
    family = len(groups)*len(comparisons)
    output = {}
    for label, rows in groups.items():
        result = {m: np.asarray([r['scores'][m] if m in r['scores'] else r['controls'][m] for r in rows])
                  for m in (*rule.MODES, *controls)}
        result['oracle'] = np.asarray([max(t[0] for t in r['returns']) for r in rows])
        differences = np.column_stack([result[m]-result[c] for m, c in comparisons])
        differences[np.abs(differences) < EPS] = 0.
        intervals, sources = audit.REPLAY.archive.intervals(rows, differences, family)
        statuses = {}
        for mode in rule.MODES:
            edited = [r for r in rows if r['addresses'][mode] != r['addresses'][BASE]]
            wins = [r for r in edited if r['scores'][mode] > r['scores'][BASE]+EPS]
            losses = [r for r in edited if r['scores'][mode]+EPS < r['scores'][BASE]]
            statuses[mode] = {'switched': len(edited), 'wins': len(wins), 'losses': len(losses),
                              'win_dialogues': len({r['key'][0] for r in wins}), 'loss_dialogues': len({r['key'][0] for r in losses}),
                              'clean_repairs': sum(r['clean'][mode] > r['clean'][BASE] for r in edited),
                              'clean_losses': sum(r['clean'][mode] < r['clean'][BASE] for r in edited),
                              'target_outside_scope': sum(not r['target_in_scope'] for r in edited),
                              'clean_support_counterexample': sum(any(not r['support_realized'][r['addresses'][m]]
                                                                     for m in (mode, BASE)) for r in edited)}
        percent = {m: float(100*a.mean()) for m, a in result.items()}
        output[label] = {'frames': len(rows), 'dialogues': sources, 'percent': percent, 'events': statuses,
                         'oracle_gain_dialogues': len({r['key'][0] for r, delta in zip(rows, differences[:, -1], strict=True) if delta > EPS}),
                         'paired_pp': {f'{m}/{c}': z.tolist() for (m, c), z in zip(comparisons, intervals, strict=True)}}
        print(label, {m: percent[m] for m in (*rule.MODES, BASE, *BASELINES, 'oracle')}, statuses, flush=True)
    return family, output


def run(paths):
    stream, fixed, cut, _, _, _ = audit.load_run(paths.data)
    read = audit.RANK.load
    old_frozen = paths.previous/'freeze.json'
    old_development = paths.previous/'development.json'
    parent = read(old_frozen)
    assert parent['source'] == sha(confirmed.__file__) and parent['rule'] == sha(confirmed.rule.__file__)
    assert parent['mode'] == BASE and parent['development'] == sha(old_development)
    assert parent['one_read'] == 1 and parent['rate'] == RATE and parent['margin'] == MARGIN
    development = replay(stream, read(old_development)['records'], fixed)
    seen = set(cut['seen_services'])
    groups = {'all': development, 'seen': [r for r in development if r['key'][1] in seen],
              'unseen': [r for r in development if r['key'][1] not in seen]}
    family, summary = summarize(groups, history=False)
    paths.output.mkdir()
    scored = paths.output/'development.json'
    atomic_json(scored, {'records': development, 'family': family, 'summary': summary})
    frame = summary['all']
    passed = [m for m in rule.MODES if frame['paired_pp'][f'{m}/{BASE}'][1] > 0.
              and not frame['events'][m]['clean_losses']]
    selected = max(passed, key=lambda m: frame['percent'][m]) if passed else BASE
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(rule.__file__), 'previous': sha(old_frozen),
                         'development': sha(scored), 'forecasts': rule.FORECASTS, 'mode': selected,
                         'one_read': 1, 'rate': RATE, 'margin': MARGIN, 'stage': 'historical_diagnostic'})
    print('Locked over original development', selected, flush=True)
    old_historical = read(paths.previous/'historical.json')
    assert old_historical['freeze'] == sha(old_frozen)
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    calibrator = audit.read(audit.INPUTS['calibration'])
    roster, source = audit.read(confirmed.historical.ROSTER), audit.read(confirmed.historical.SOURCE)
    history = {}
    for (group, split), digest in zip(audit.budget.previous.screen.legacy.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, identity = audit.RANK.read_split(paths.data/split, multi=True)
        assert identity == digest
        keep = set(roster['roster'][group])
        truth = {(r['dialogue'], r['service'], r['turn']): r for r in source['records'][group] if r['dialogue'] in keep}
        stream = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], truth, reader, calibrator)
        history[group] = replay(((dialogue, prefix) for _, _, _, prefix, _, _, dialogue, _ in stream),
                                old_historical['records'][group], fixed)
        assert not truth
    family, summary = summarize(history, history=True)
    atomic_json(paths.output/'historical.json', {'records': history, 'family': family, 'summary': summary, 'freeze': sha(freeze)})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for argument in ('data', 'previous', 'output'):
        cli.add_argument('--'+argument, required=True, type=Path)
    run(cli.parse_args())
