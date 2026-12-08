"""Fit and replay emitted-state probability calibration on the fixed SGD protocol."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_reachable_calibration as calibration
from benchmarks.results.edit_closure_sgd_context_scope_20261125 import role_scoped as parent
from experiments.io import atomic_json, sha


AUDIT, SCAN, PRIOR = parent.audit, parent.scan, parent.scan.prior
RATE, MARGIN, EPS = parent.trial.RATE, parent.trial.MARGIN, parent.trial.EPS
BASE = 'role_scoped'
MODELS = AUDIT.RESULTS/'edit_closure_sgd_context_scope_20261125'/'role-scoped'
MODES = (*calibration.ARMS, 'locked')
MATCHED = PRIOR.BASELINES


def training_ec2(prefix, menus):
    """Rebuild the EC² starting address for fitting from the public state and channel."""
    energy = AUDIT.CAL.energy
    scores = []
    for menu, (slot, _) in zip(menus, prefix.anchors, strict=True):
        kernel = (menu.noisy_joint/menu.prior).T
        scores.append(energy.cross.decisions(menu.states, menu.prior, kernel, slot)[1])
    old_ec2 = AUDIT.RANK.slot.predict(prefix, RATE)[0]['ec2']
    return energy.unary.best_addresses(np.asarray(scores), old_ec2)[1]


def public(visible, prefix, fixed, archived=None):
    frozen, shape, coefficients, learned = fixed
    menus = tuple(AUDIT.budget.decode.branches(visible, prefix, frozen, shape))
    states, joint = menus[0].states, menus[0].prior
    ec2 = training_ec2(prefix, menus) if archived is None else archived['ec2']
    history = [[slot, at] for slot, (at, *_) in prefix.anchors]
    assert len(menus) == len(history) and all(t <= prefix.turn for _, t in history)
    bindings, _ = AUDIT.CAL.archive.witness.terminal_bindings(visible, prefix.turn, only_requests=True)
    scope = np.ones(len(states), dtype=bool)
    for slot, value in bindings.items():
        scope &= states[:, slot] == value
    picks, support, noisy = [], [], []
    for menu, (slot, stamp) in zip(menus, history, strict=True):
        np.testing.assert_array_equal(menu.states, states)
        values, _ = AUDIT.CAL.decisions(visible, prefix, menu, slot, coefficients, bindings, learned)
        picks.append(values[:, AUDIT.REPLAY.INDEXES[1]])
        support.append(AUDIT.evidence.historical_masks(visible, slot, stamp, prefix.turn)[-1])
        noisy.append(menu.noisy_joint/joint)
    recap_path = PRIOR.confirmed.prior.recap_guard
    clean_agreement = PRIOR.confirmed.prior.rule
    _, eligible, constant, delta = AUDIT.rule.choose(picks, support, joint, scope, ec2, RATE, MARGIN)
    support = [recap_path.expand_support(visible, slot, stamp, mask)
               for (slot, stamp), mask in zip(history, support, strict=True)]
    recap = ec2
    terminal = constant[ec2]
    if terminal is not None and clean_agreement.common_clean_state(picks[ec2], support[ec2]) == terminal:
        retained = [i for i in eligible if clean_agreement.common_clean_state(picks[i], support[i]) == terminal]
        best = max(retained, key=lambda i: (delta[i, terminal], i == ec2, -i))
        if delta[best, terminal] > MARGIN:
            recap = best
    confirmed = PRIOR.confirmed.rule
    facts = confirmed.confirmed_values(AUDIT.evidence.witnesses(visible, prefix.turn))
    credible = confirmed.credible_states(states, scope, facts)
    tables = [confirmed.select(picks, support, credible, i, RATE, MARGIN, allow_switch=False)[1]
              for i in range(len(picks))]
    original, revised = parent.scopes(visible, prefix.turn, states)
    product = AUDIT.CAL.energy.independent(joint, states, tuple(map(len, visible.domains)))
    incumbent, guard, _ = parent.rule.selection(states, revised, tables, support,
                                                [(k, joint, product) for k in noisy], recap, MARGIN, RATE)
    if archived is not None:
        assert recap == archived[PRIOR.BASE]
    projected = calibration.project(tables, support, noisy, joint, original, revised, RATE)
    return projected, states, tables, incumbent, history, guard


def factual(dialogue, prefix, states, tables):
    truth, reads = AUDIT.RANK.factual(dialogue, prefix)
    target, = np.flatnonzero(np.all(states == truth, axis=1))
    observed = [v-2 for v in reads]
    assert len(observed) == len(tables) and all(0 <= j < len(t) for j, t in zip(observed, tables, strict=True))
    scores = np.asarray([PRIOR.effective_score(t, target, j) for t, j in zip(tables, observed, strict=True)])
    return target, observed, scores


def fit(paths, fixed, reader, reader_cal, reader_lock):
    train, _, identity = AUDIT.RANK.read_split(paths.data/'train')
    assert identity == reader_lock['datasets'][0]
    data, indices, rates = [], [], []
    previous = AUDIT.read(MODELS/'training.json')['records']
    emitted, cases = 0, 0
    for (dialogue, prefix), old in zip(SCAN.shared.frame_rows(train, reader, reader_cal), previous, strict=True):
        key = [prefix.cluster, prefix.service, prefix.turn]
        projected, states, tables, incumbent, _, _ = public(SCAN.shared.masked(dialogue, prefix.turn), prefix, fixed)
        target, _, realized = factual(dialogue, prefix, states, tables)
        assert key == old['key']
        index = projected.target(target)
        emitted += index < len(projected.states)
        cases += len(tables)
        data.append((prefix.service, projected, index))
        indices.append(incumbent)
        rates.append(realized)
        if len(data) % 1200 == 0:
            print('Training frames', len(data), flush=True)
    assert len(data) == 5629 and cases == 12953
    original_folds = AUDIT.read(AUDIT.INPUTS['calibrated'])['folds']
    services = {s for s, *_ in data}
    assert services == {s for row in original_folds for s in row['services']}
    reports, deltas = [], {mode: [] for mode in calibration.ARMS}
    for fold in original_folds:
        held = set(fold['services'])
        beta = calibration.fit([row for row in data if row[0] not in held])
        nll, result = [], {mode: [] for mode in calibration.ARMS}
        for idx, (service, panel, target) in enumerate(data):
            if service not in held:
                continue
            prior = panel.masses[target]
            fitted = calibration.probabilities(panel, beta)
            nll.append((-np.log(prior), -np.log(fitted[target])))
            incumbent, scores = indices[idx], rates[idx]
            choices, _ = calibration.choose(panel, fitted, incumbent, MARGIN)
            for mode, q in choices.items():
                result[mode].append(scores[q]-scores[incumbent])
        assert len(nll) == fold['original_frames']
        reports.append({'held': sorted(held), 'frames': len(nll), 'nll': np.mean(nll, axis=0).tolist(),
                        'gain_pp': {mode: (100*np.asarray(v).mean(axis=0)).tolist() for mode, v in result.items()}})
        for mode, rows in result.items():
            deltas[mode].extend(rows)
    utility = {m: (100*np.asarray(delta).mean(axis=0)).tolist() for m, delta in deltas.items()}
    winner = max(calibration.ARMS, key=lambda m: utility[m][0])
    selected = winner if utility[winner][0] > EPS else BASE
    beta = calibration.fit(data)
    return beta, {'frames': len(data), 'addresses': cases, 'services': len(services),
                  'emitted_targets': int(emitted), 'folds': reports, 'held_gain_pp': utility,
                  'mode': selected, 'dataset': identity}


def evaluate(dialogue, prefix, old, before, fixed, beta, selected, probe=False):
    assert before['key'] == old['key'] == [prefix.cluster, prefix.service, prefix.turn]
    visible = SCAN.shared.masked(dialogue, prefix.turn)
    projected, states, tables, incumbent, history, guard = public(visible, prefix, fixed, before['addresses'])
    assert history == before['history'] == old['history']
    assert [t.tolist() for t in tables] == before['tables'] and incumbent == old['addresses'][BASE]
    assert guard == old['guard']
    fitted = calibration.probabilities(projected, beta)
    choices, forecast = calibration.choose(projected, fitted, incumbent, MARGIN)
    choices['locked'] = incumbent if selected == BASE else choices[selected]
    if probe:
        blank = replace(dialogue, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call))
                                              for t in dialogue.turns))
        copy, _, _, alternative, _, _ = public(SCAN.shared.masked(blank, prefix.turn), prefix, fixed, before['addresses'])
        assert incumbent == alternative
        np.testing.assert_array_equal(projected.features, copy.features)
        np.testing.assert_array_equal(projected.payoffs, copy.payoffs)
    true, observed, rewards = factual(dialogue, prefix, states, tables)
    assert true == before['target'] and observed == before['observed']
    np.testing.assert_allclose(rewards, before['returns'], atol=EPS, rtol=0.)
    addresses, points, clean, noise = (old[k].copy() for k in ('addresses', 'scores', 'clean', 'noise'))
    for mode, q in choices.items():
        addresses[mode] = q
        points[mode], clean[mode], noise[mode] = rewards[q].tolist()
    target = projected.target(true)
    return {'key': old['key'], 'history': history, 'addresses': addresses, 'scores': points, 'clean': clean, 'noise': noise,
            'target_emittable': target < len(projected.states), 'classes': len(projected.states)+1,
            'target_probability': [float(projected.masses[target]), float(fitted[target])],
            'guard_from_incumbent': [projected.supported[incumbent] <= q for q in projected.supported],
            'forecast': forecast.tolist(), 'actual_returns': rewards[:, 0].tolist(), 'probe': probe}


def replay(stream, baseline, before, fixed, beta, mode):
    old, original = ({tuple(r['key']): r for r in rows} for rows in (baseline, before))
    records = []
    for i, (d, p) in enumerate(stream):
        key = p.cluster, p.service, p.turn
        records.append(evaluate(d, p, old.pop(key), original.pop(key), fixed, beta, mode, i < 3))
    assert not old and not original
    return records


def summarize(groups, inherited):
    controls = tuple(k for k in groups[next(iter(groups))][0]['scores'] if k not in MODES)
    pairs = [(m, c) for m in MODES for c in controls]
    family = inherited+len(groups)*len(pairs)
    result = {}
    for name, rows in groups.items():
        panels = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*MODES, *controls)}
        delta = np.column_stack([panels[m]-panels[c] for m, c in pairs])
        delta[np.abs(delta) < EPS] = 0.
        bands, n = AUDIT.REPLAY.archive.intervals(rows, delta, family)
        result[name] = {'frames': len(rows), 'dialogues': n,
                        'percent': {m: float(100.*p.mean()) for m, p in panels.items()},
                        'paired_pp': {f'{m}/{c}': band.tolist() for (m, c), band in zip(pairs, bands, strict=True)},
                        'target_outside_emissions': sum(not r['target_emittable'] for r in rows),
                        'nll': (-np.log([r['target_probability'] for r in rows]).mean(axis=0)).tolist(),
                        'effects': {m: {'switches': sum(r['addresses'][m] != r['addresses'][BASE] for r in rows),
                                        'clean_fixes': sum(r['clean'][m] > r['clean'][BASE] for r in rows),
                                        'clean_losses': sum(r['clean'][m] < r['clean'][BASE] for r in rows)}
                                    for m in MODES}}
        print(name, {m: result[name]['percent'][m] for m in (*MODES, BASE, *MATCHED)},
              result[name]['effects'], flush=True)
    return family, result


def run(paths):
    origin = MODELS/'freeze.json'
    previous = AUDIT.read(origin)
    assert previous['source'] == sha(parent.__file__) and previous['mode'] == BASE and previous['one_read'] == 1
    assert previous['rate'] == RATE and previous['margin'] == MARGIN
    stream, fixed, split, _, inputs, release = AUDIT.load_run(paths.data)
    files = {name: MODELS/f'{name}.json' for name in ('development', 'historical')}
    original = {name: SCAN.ORIGINAL/f'{name}.json' for name in files}
    assert previous['development'] == sha(files['development'])
    assert previous['parent_development'][0] == sha(original['development'])
    reader_lock = AUDIT.read(AUDIT.INPUTS['reader_freeze'])
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    reader_cal = AUDIT.read(AUDIT.INPUTS['calibration'])
    paths.output.mkdir()
    beta, training = fit(paths, fixed, reader, reader_cal, reader_lock)
    print('Training lock', training['mode'], training['held_gain_pp'], flush=True)
    seal = paths.output/'freeze.json'
    atomic_json(seal, {'source': sha(__file__), 'policy': sha(calibration.__file__), 'previous': sha(origin),
                       'one_read': 1, 'rate': RATE, 'margin': MARGIN, 'training': training,
                       'weights': beta.tolist(), 'inputs': inputs, 'development_release': release})
    old, before = map(AUDIT.read, (files['development'], original['development']))
    rows = replay(stream, old['records'], before['records'], fixed, beta, training['mode'])
    seen = set(split['seen_services'])
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen],
              'unseen': [r for r in rows if r['key'][1] not in seen]}
    assert [len(rows) for rows in groups.values()] == [758, 413, 345]
    family, summary = summarize(groups, old['family'])
    atomic_json(paths.output/'development.json', {'freeze': sha(seal), 'family': family, 'records': rows, 'summary': summary})
    old, before = map(AUDIT.read, (files['historical'], original['historical']))
    assert old['freeze'] == sha(origin) and old['parents'][0] == sha(original['historical'])
    historical = SCAN.count_history.historical
    roster, target = AUDIT.read(historical.ROSTER), AUDIT.read(historical.SOURCE)
    frames = {}
    for (group, split_dir), expected in zip(SCAN.count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, identity = AUDIT.RANK.read_split(paths.data/split_dir, multi=True)
        assert identity == expected
        keep = set(roster['roster'][group])
        truth = {(r['dialogue'], r['service'], r['turn']): r for r in target['records'][group] if r['dialogue'] in keep}
        stream = AUDIT.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], truth, reader, reader_cal)
        frames[group] = replay(((d, p) for _, _, _, p, _, _, d, _ in stream), old['records'][group],
                               before['records'][group], fixed, beta, training['mode'])
        assert not truth
    family, summary = summarize(frames, old['family'])
    atomic_json(paths.output/'historical.json', {'freeze': sha(seal), 'family': family,
                                               'stage': 'historical_diagnostic', 'records': frames, 'summary': summary})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args())
