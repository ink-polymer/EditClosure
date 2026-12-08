"""Compare complement-risk policies on identical closed one-read SGD decoders."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_complement_risk as rule
from benchmarks.results.edit_closure_sgd_complement_risk_20261125 import train
from benchmarks.results.edit_closure_sgd_count_commitment_20261125 import historical as count_history
from benchmarks.results.edit_closure_sgd_count_commitment_20261125 import replay as count
from experiments.io import atomic_json, sha


prior, audit, shared = count.prior, count.audit, count.shared
BASE, RATE, MARGIN, EPS = count.BASE, count.RATE, count.MARGIN, count.EPS
LITERAL = 'literal_terminal'
COUNT = audit.RESULTS/'edit_closure_sgd_count_commitment_20261125'
ORIGINAL = audit.RESULTS/count.parent.PARENT
DEV_CONTROLS = (*count.CONTROLS, *count.rule.MODES)
HISTORY_CONTROLS = (*count_history.CONTROLS, *count_history.ARCHIVED, *count.rule.MODES)


def public(visible, prefix, old, count_row, fixed, weights):
    states, scope, supports, tables, original, picked, guard = prior.decisions(visible, prefix, fixed, old['addresses'])
    assert guard == old['allowed_by_guard']
    np.testing.assert_array_equal(original, old['forecast'])
    group, design = train.bucket_inputs(visible, prefix, states, scope)
    stronger = group == 0
    selected_q = count_row['measurements'][LITERAL]
    assert stronger.sum() == selected_q['public_state_count']
    base = old['addresses'][BASE]
    possibilities = [prior.rule.supported_states(t, s, stronger) for t, s in zip(tables, supports, strict=True)]
    allowed = [possibilities[base] <= local for local in possibilities]
    assert allowed == selected_q['guard']
    frozen, shape, _, _ = fixed
    channels = []
    priors = None
    for menu in audit.budget.decode.branches(visible, prefix, frozen, shape):
        np.testing.assert_array_equal(menu.states, states)
        if priors is None:
            product = audit.CAL.energy.independent(menu.prior, states, tuple(map(len, visible.domains)))
            priors = (menu.prior, product)
        else:
            np.testing.assert_array_equal(priors[0], menu.prior)
        channels.append(menu.noisy_joint/menu.prior)
    choice, forecasts, mass, calibrated = rule.selection(group, design, priors, weights, channels, tables, supports,
                                                          allowed, base, RATE, MARGIN)
    return states, tables, group, allowed, choice, forecasts, mass, calibrated


def evaluate(d, p, original, count_row, fixed, weights, probe=False):
    key = [p.cluster, p.service, p.turn]
    history = [[s, t] for s, (t, *_) in p.anchors]
    assert key == original['key'] == count_row['key'] and history == original['history'] == count_row['history']
    assert all(t <= p.turn for _, t in history)
    result = public(shared.masked(d, p.turn), p, original, count_row, fixed, weights)
    states, tables, group, guard, choice, forecasts, raw, adjusted = result
    if probe:
        hidden = replace(d, turns=tuple(replace(t, earlier_call=dict.fromkeys(t.earlier_call, '<masked>'), reference=())
                                        for t in d.turns))
        matched = public(shared.masked(hidden, p.turn), p, original, count_row, fixed, weights)
        assert matched[4] == choice
        for a, b in zip((states, *tables, group, guard, forecasts, raw, adjusted),
                        (matched[0], *matched[1], *matched[2:4], *matched[5:]), strict=True):
            np.testing.assert_array_equal(a, b)
    assert [t.tolist() for t in tables] == original['tables']
    truth, responses = audit.RANK.factual(d, p)
    target, = np.flatnonzero((states == truth).all(axis=1))
    responses = [v-2 for v in responses]
    assert target == original['target'] and responses == original['observed']
    assert bool(group[target] == 0) == count_row['measurements'][LITERAL]['truth_in_scope']
    assert bool(group[target] != 2) == count_row['old_truth_in_scope']
    scores, clean, noise, addresses = (count_row[k].copy() for k in ('scores', 'clean', 'noise', 'addresses'))
    for m, q in choice.items():
        addresses[m] = q
        scores[m], clean[m], noise[m] = prior.effective_score(tables[q], target, responses[q])
        np.testing.assert_allclose([scores[m], clean[m], noise[m]], original['returns'][q], atol=EPS, rtol=0.)
    return {'key': key, 'history': history, 'scores': scores, 'clean': clean, 'noise': noise, 'addresses': addresses,
            'group': int(group[target]), 'probability': raw.tolist(), 'calibrated': adjusted.tolist(),
            'guard': guard, 'forecast': forecasts.tolist(), 'probe': probe}


def ledger(stream, original, count_rows, fixed, weights, expected_probes):
    refs = [{tuple(row['key']): row for row in rows} for rows in (original, count_rows)]
    results = []
    n = 0
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        before, latest = (index.pop(key) for index in refs)
        use = n < expected_probes and bool(latest['terminal'][1])
        results.append(evaluate(d, p, before, latest, fixed, weights, use))
        n += use
    assert n == expected_probes and not any(refs)
    return results


def summarize(groups, inherited, controls):
    comparisons = [(m, c) for m in rule.MODES for c in controls]
    family = inherited+len(groups)*len(comparisons)
    result = {}
    for group, rows in groups.items():
        scores = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*rule.MODES, *controls)}
        differences = np.column_stack([scores[m]-scores[c] for m, c in comparisons])
        differences[np.abs(differences) < EPS] = 0.
        intervals, n = audit.REPLAY.archive.intervals(rows, differences, family)
        events = {}
        for m in (*rule.MODES, LITERAL):
            switches = [r for r in rows if r['addresses'][m] != r['addresses'][BASE]]
            losses = [r for r in switches if r['clean'][m] < r['clean'][BASE]]
            repairs = [r for r in switches if r['clean'][m] > r['clean'][BASE]]
            events[m] = {'switches': len(switches), 'clean_losses': len(losses), 'clean_repairs': len(repairs),
                         'repairs_in_dialogues': len({r['key'][0] for r in repairs}),
                         'outside_scope_clean_losses': sum(r['group'] != 0 for r in losses),
                         'new_clean_losses_vs_literal': sum(r['clean'][m] < r['clean'][LITERAL] for r in rows)}
        percent = {m: float(100.*p.mean()) for m, p in scores.items()}
        raw, calibrated = (np.asarray([r[name] for r in rows]) for name in ('probability', 'calibrated'))
        target = np.asarray([r['group'] for r in rows])
        calibration = {m: train.old.scoring(raw[:, i], calibrated[:, i], target) for i, m in enumerate(('joint', 'independent'))}
        result[group] = {'frames': len(rows), 'dialogues': n, 'percent': percent, 'events': events, 'calibration': calibration,
                         'paired_pp': {f'{m}/{c}': band.tolist() for (m, c), band in zip(comparisons, intervals, strict=True)}}
        print(group, {m: percent[m] for m in (*rule.MODES, LITERAL, BASE, *prior.BASELINES)}, events, flush=True)
    return family, result


def run(paths):
    train_path = paths.training.resolve()
    calibration = audit.read(train_path)
    assert calibration['source'] == sha(train.__file__) and calibration['rule'] == sha(rule.__file__)
    assert calibration['count_rule'] == sha(count.rule.__file__) and calibration['stage'] == 'training_only'
    weights = tuple(np.asarray(w) for w in calibration['weights'])
    stream, fixed, split, _, inputs, development_id = audit.load_run(paths.data)
    assert calibration['input_models'] == inputs
    freezes = (ORIGINAL/'freeze.json', COUNT/'run/freeze.json')
    earlier, previous = map(audit.read, freezes)
    assert previous['mode'] == LITERAL and previous['input_models'] == inputs and previous['dataset'] == development_id
    assert previous['source'] == sha(count.__file__)
    dev_paths = (ORIGINAL/'development.json', COUNT/'run/development.json')
    for lock, artifact in zip((earlier, previous), dev_paths, strict=True):
        assert lock['one_read'] == 1 and lock['margin'] == MARGIN and lock['rate'] == RATE and lock['development'] == sha(artifact)
    old, current = map(audit.read, dev_paths)
    development = ledger(stream, old['records'], current['records'], fixed, weights, 8)
    seen = set(split['seen_services'])
    groups = {'all': development, 'seen': [r for r in development if r['key'][1] in seen],
              'unseen': [r for r in development if r['key'][1] not in seen]}
    assert [len(g) for g in groups.values()] == [758, 413, 345]
    family, summary = summarize(groups, current['family'], DEV_CONTROLS)
    paths.output.mkdir()
    output, freeze_out = (paths.output/k for k in ('development.json', 'freeze.json'))
    atomic_json(output, {'records': development, 'family': family, 'summary': summary})
    result = summary['all']
    acceptable = [m for m in rule.MODES if not result['events'][m]['new_clean_losses_vs_literal'] and
                  result['percent'][m] >= result['percent'][LITERAL] and
                  all(result['paired_pp'][f'{m}/{c}'][1] > 0. for c in (BASE, *prior.BASELINES))]
    locked = max(acceptable, key=lambda m: result['percent'][m]) if acceptable else LITERAL
    atomic_json(freeze_out, {'training': sha(train_path), 'source': sha(__file__), 'rule': sha(rule.__file__),
                             'parents': [sha(p) for p in freezes], 'development': sha(output), 'mode': locked,
                             'inputs': inputs, 'dataset': development_id, 'one_read': 1, 'margin': MARGIN, 'rate': RATE,
                             'stage': 'development_only'})
    print('Frozen from development', locked, flush=True)
    history_files = (ORIGINAL/'historical.json', COUNT/'historical.json')
    old, count_results = map(audit.read, history_files)
    assert old['freeze'] == sha(freezes[0]) and count_results['freeze'] == sha(freezes[1])
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader = joblib.load(audit.RESULTS/audit.INPUTS['reader'])
    state_calibrator = audit.read(audit.INPUTS['calibration'])
    roster = audit.read(count_history.historical.ROSTER)
    source = audit.read(count_history.historical.SOURCE)
    history = {}
    for (group, partition), digest in zip(count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, matched = audit.RANK.read_split(paths.data/partition, multi=True)
        assert digest == matched
        keep = set(roster['roster'][group])
        truth = {(r['dialogue'], r['service'], r['turn']): r for r in source['records'][group] if r['dialogue'] in keep}
        frames = audit.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], truth, reader, state_calibrator)
        history[group] = ledger(((d, p) for _, _, _, p, _, _, d, _ in frames), old['records'][group],
                                count_results['records'][group], fixed, weights, 6)
        assert not truth
    assert [len(g) for g in history.values()] == [1004, 978]
    family, summary = summarize(history, count_results['family'], HISTORY_CONTROLS)
    atomic_json(paths.output/'historical.json', {'records': history, 'family': family, 'summary': summary, 'freeze': sha(freeze_out),
                                               'previous': [sha(p) for p in history_files], 'stage': 'historical_diagnostic'})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for argument in ('data', 'training', 'output'):
        cli.add_argument('--'+argument, required=True, type=Path)
    run(cli.parse_args())
