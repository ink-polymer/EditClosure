"""Fit read persistence on the original training roster, then replay the closed SGD decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_read_persistence as rule
from benchmarks.results.edit_closure_sgd_conditioned_selection_20261125 import replay as prior
from benchmarks.results.edit_closure_sgd_scope_calibration_20261125 import fit as scope_fit
from experiments.io import atomic_json, sha


audit, BASE, RATE, MARGIN, EPS = prior.audit, prior.BASE, prior.RATE, prior.MARGIN, prior.EPS
shared = audit.CAL.shared.previous
witness = audit.evidence
joint = audit.budget.decode.joint
TRAIN = 'edit_closure_sgd_scope_calibration_20261125/training.json'
PARENT = 'edit_closure_sgd_conditioned_selection_20261125/run'
LATEST = 'edit_closure_sgd_scope_calibration_20261125/lost-outcomes'
OLD = 'supported_outcome_guard'
PENALTY = 'calibrated_prior_penalty'
CONTROLS = (BASE, *prior.BASELINES, OLD, PENALTY, 'ec2', 'independent_address', 'mi_address', 'recap')


def public_channels(visible, prefix):
    _, bindings = witness.terminal_bindings(visible, prefix.turn, only_requests=True)
    account_pair = sum(slot in witness.ACCOUNT_NAMES for slot in visible.slots) > 1
    channels = []
    for (slot, channel), (paid, (stamp, _, keep, _)) in zip(joint.transport(prefix), prefix.anchors, strict=True):
        assert slot == paid and stamp <= prefix.turn
        n = len(channel)
        clean = (channel-RATE/n)/(1.-RATE)
        assert clean.min() >= -EPS
        clean = np.maximum(clean, 0.)
        np.testing.assert_allclose(clean.sum(axis=0), 1., rtol=0., atol=2e-12)
        support = witness.historical_masks(visible, slot, stamp, prefix.turn)[-1]
        domain = visible.domains[slot]
        kind = audit.RANK.slot.slot_type(domain)
        x = rule.design(n, prefix.turn-stamp, keep, kind, account_pair and visible.slots[slot] in witness.ACCOUNT_NAMES,
                        bindings.get(slot), support)
        channels.append((slot, clean, x))
    return channels


def sample(dialogue, prefix):
    public = public_channels(shared.masked(dialogue, prefix.turn), prefix)
    reference, actual = audit.RANK.factual(dialogue, prefix)
    key = [prefix.cluster, prefix.service, prefix.turn]
    rows = []
    for (slot, clean, x), value in zip(public, actual, strict=True):
        terminal = reference[slot]-2
        if terminal >= 0 and len(clean) > 1:
            rows.append({'key': key, 'slot': slot, 'p': float(clean[terminal, terminal+2]), 'x': x[terminal].tolist(),
                         'match': int(value-2 == terminal), 'count': len(public)})
    return key, len(public), rows


def data_arrays(rows):
    p = np.asarray([r['p'] for r in rows])
    x = np.asarray([r['x'] for r in rows])
    y = np.asarray([r['match'] for r in rows])
    service = np.asarray([r['key'][1] for r in rows])
    weights = np.asarray([1./r['count'] for r in rows])
    return p, x, y, service, weights


def fit_model(p, x, y, service, weights, frames):
    weights = weights / np.asarray([frames[name] for name in service])
    return rule.fit(p, x, y, weights)


def likelihood(p, y):
    p = np.clip(p, rule.EPSILON, 1.-rule.EPSILON)
    return {'nll': float(-np.log(np.where(y == 1, p, 1.-p)).mean()), 'brier': float(np.square(p-y).mean()),
            'prediction': float(p.mean()), 'mismatch': int((1-y).sum()), 'addresses': len(y)}


def fit_all(data):
    rows, counts, splits = data['records'], data['service_frames'], data['partitions']
    p, x, y, service, weights = data_arrays(rows)
    predictions = np.full(len(p), np.nan)
    groups = {}
    for partition in splits:
        fitting, held = (np.isin(service, partition[k]) for k in ('fit', 'held'))
        assert np.all(fitting ^ held) and np.isnan(predictions[held]).all()
        beta = fit_model(p[fitting], x[fitting], y[fitting], service[fitting], weights[fitting], counts)
        predictions[held] = rule.predicted(p[held], x[held], beta)
        groups['+'.join(partition['held'])] = {k: likelihood(v, y[held]) for k, v in
                                              (('transport', p[held]), ('calibrated', predictions[held]))}
    assert np.isfinite(predictions).all()
    beta = fit_model(p, x, y, service, weights, counts)
    summary = {k: likelihood(v, y) for k, v in (('transport', p), ('calibrated', predictions), ('identity', np.ones(len(p))))}
    return beta.tolist(), summary, groups


def train(paths, output):
    old = audit.read(TRAIN)
    assert old['source'] == sha(scope_fit.__file__)
    reader_lock = audit.read(audit.INPUTS['reader_freeze'])
    reader_file = audit.RESULTS/audit.INPUTS['reader']
    assert reader_lock['model'] == sha(reader_file)
    reader = joblib.load(reader_file)
    calibration = audit.read(audit.INPUTS['calibration'])
    dialogues, _, receipt = audit.RANK.read_split(paths.data/'train')
    assert receipt == old['dataset'] == reader_lock['datasets'][0]
    records, roster, total = [], [], 0
    for d, p in shared.frame_rows(dialogues, reader, calibration):
        key, addresses, rows = sample(d, p)
        roster.append(key)
        records.extend(rows)
        total += addresses
    assert len(roster) == old['frames'] == 5629 and total == 12953
    assert [r['key'] for r in old['records']] == roster
    data = {'records': records, 'service_frames': dict(Counter(key[1] for key in roster)), 'legal_addresses': total,
            'partitions': old['partitions'], 'reference': sha(audit.RESULTS/TRAIN), 'dataset': receipt,
            'source': sha(__file__), 'rule': sha(rule.__file__), 'features': rule.FEATURES}
    beta, summary, by_fold = fit_all(data)
    print('Held-service response equality', summary, flush=True)
    atomic_json(output, {**data, 'weights': beta, 'summary': summary, 'by_fold': by_fold})
    return np.asarray(beta)


def choices(visible, prefix, original, fixed, beta):
    states, scope, supports, tables, forecast, picks, allowed = prior.decisions(visible, prefix, fixed, original['addresses'])
    np.testing.assert_array_equal(forecast, original['forecast'])
    assert allowed == original['allowed_by_guard'] and picks[OLD] == original['addresses'][OLD]
    frozen, shape, _, _ = fixed
    public = public_channels(visible, prefix)
    identity, fitted, predictions = [], [], []
    for (paid, clean, x), menu, table in zip(public, audit.budget.decode.branches(visible, prefix, frozen, shape), tables, strict=True):
        np.testing.assert_array_equal(menu.states, states)
        np.testing.assert_allclose(menu.noisy_joint/menu.prior, ((1.-RATE)*clean+RATE/len(clean))[:, states[:, paid]],
                                   rtol=0., atol=2e-12)
        product = audit.CAL.energy.independent(menu.prior, states, tuple(map(len, visible.domains)))
        raw = rule.diagonal(clean)
        updated = rule.predicted(raw, x, beta) if len(raw) > 1 else raw
        predictions.append((raw, updated))
        for rows, weights in ((identity, np.ones(len(clean))), (fitted, updated)):
            rows.append(rule.panel(rule.response(clean, weights), table, states, paid, menu.prior, product, scope, RATE))
    identity, fitted = np.asarray(identity), np.asarray(fitted)
    q0 = original['addresses'][BASE]
    selected = rule.select(identity, fitted, allowed, q0, MARGIN)
    return states, tables, identity, fitted, selected, predictions


def evaluate(dialogue, prefix, original, penalties, fixed, beta, probe):
    assert original['key'] == penalties['key'] == [prefix.cluster, prefix.service, prefix.turn]
    history = [[slot, stamp] for slot, (stamp, *_) in prefix.anchors]
    assert history == original['history'] and all(t <= prefix.turn for _, t in history)
    visible = shared.masked(dialogue, prefix.turn)
    states, tables, identity, fitted, selected, predictions = choices(visible, prefix, original, fixed, beta)
    assert [v.tolist() for v in tables] == original['tables']
    if probe:
        hidden = replace(dialogue, turns=tuple(replace(line, earlier_call=dict.fromkeys(line.earlier_call, '<masked>'), reference=())
                                               for line in dialogue.turns))
        s, t, i, f, modes, probabilities = choices(shared.masked(hidden, prefix.turn), prefix, original, fixed, beta)
        assert modes == selected
        for a, b in zip((states, *tables, identity, fitted, *[np.asarray(p) for p in predictions]),
                        (s, *t, i, f, *[np.asarray(p) for p in probabilities]), strict=True):
            np.testing.assert_array_equal(a, b)
    reference, returned = audit.RANK.factual(dialogue, prefix)
    observations = [v-2 for v in returned]
    target, = np.flatnonzero((states == reference).all(axis=1))
    assert observations == original['observed'] and target == original['target']
    all_returns = [prior.effective_score(table, target, response) for table, response in zip(tables, observations, strict=True)]
    np.testing.assert_allclose(all_returns, original['returns'], atol=EPS, rtol=0.)
    scores, clean, noise, addresses = ({**original[k], PENALTY: penalties[k][PENALTY]} for k in ('scores', 'clean', 'noise', 'addresses'))
    for m, q in selected.items():
        addresses[m] = q
        scores[m], clean[m], noise[m] = all_returns[q]
    equality = [(pair[0][reference[slot]-2], pair[1][reference[slot]-2], int(read == reference[slot]))
                for (slot, _), pair, read in zip(history, predictions, returned, strict=True)
                if reference[slot] >= 2 and len(pair[0]) > 1]
    return {'key': original['key'], 'history': history, 'identity': identity.tolist(), 'fitted': fitted.tolist(),
            'guard': original['allowed_by_guard'], 'returns': all_returns, 'addresses': addresses, 'scores': scores,
            'clean': clean, 'noise': noise, 'probe': probe, 'equality': equality}


def opportunity(rows, source):
    result = {}
    for m in (BASE, OLD, *rule.MODES):
        recoverable, accepted, supported = [], [], []
        for new, old in zip(rows, source, strict=True):
            assert new['key'] == old['key']
            q0 = new['addresses'][BASE]
            clean_gain = [q for q, value in enumerate(new['returns']) if value[1] > new['clean'][m]]
            if clean_gain:
                recoverable.append(new['key'][0])
            eligible = [q for q in clean_gain if new['guard'][q]]
            if eligible:
                accepted.append(new['key'][0])
            if any(min(np.asarray(old['forecast'][q][1:])-old['forecast'][q0][1:]) > MARGIN for q in eligible):
                supported.append(new['key'][0])
        result[m] = {'clean_recoverable': [len(recoverable), len(set(recoverable))],
                     'passes_original_guard': [len(accepted), len(set(accepted))],
                     'passes_original_forecast_and_guard': [len(supported), len(set(supported))]}
    return result


def summarize(groups, existing_family):
    comparisons = [(m, c) for m in rule.MODES for c in CONTROLS]
    family = existing_family + len(groups)*len(comparisons)
    summary = {}
    for name, rows in groups.items():
        scores = {m: np.asarray([r['scores'][m] for r in rows]) for m in (*rule.MODES, *CONTROLS)}
        delta = np.column_stack([scores[m]-scores[c] for m, c in comparisons])
        delta[np.abs(delta) < EPS] = 0.
        intervals, dialogues = audit.REPLAY.archive.intervals(rows, delta, family)
        events = {}
        for m in rule.MODES:
            effects = [r for r in rows if r['addresses'][m] != r['addresses'][BASE]]
            better = [r for r in effects if r['scores'][m] > r['scores'][BASE]+EPS]
            worse = [r for r in effects if r['scores'][m]+EPS < r['scores'][BASE]]
            events[m] = {'changed': len(effects), 'gains': len(better), 'losses': len(worse),
                         'gain_dialogues': len({r['key'][0] for r in better}), 'loss_dialogues': len({r['key'][0] for r in worse}),
                         'clean_repairs': sum(r['clean'][m] > r['clean'][BASE] for r in effects),
                         'clean_losses': sum(r['clean'][m] < r['clean'][BASE] for r in effects)}
        p, updated, y = np.asarray([e for r in rows for e in r['equality']]).T
        percent = {m: float(100.*x.mean()) for m, x in scores.items()}
        summary[name] = {'frames': len(rows), 'dialogues': dialogues, 'percent': percent, 'events': events,
                         'paired_pp': {f'{m}/{c}': z.tolist() for (m, c), z in zip(comparisons, intervals, strict=True)},
                         'conditional_equality': {k: likelihood(v, y) for k, v in (('transport', p), ('calibrated', updated))}}
        print(name, percent, events, flush=True)
    return family, summary


def run(paths):
    paths.output.mkdir()
    old_lock, current_lock = (audit.read(p+'/freeze.json') for p in (PARENT, LATEST))
    assert old_lock['source'] == sha(prior.__file__) and old_lock['rule'] == sha(prior.rule.__file__)
    assert current_lock['previous'] == sha(audit.RESULTS/PARENT/'freeze.json')
    assert old_lock['one_read'] == current_lock['one_read'] == 1
    assert old_lock['rate'] == current_lock['rate'] == RATE and old_lock['margin'] == current_lock['margin'] == MARGIN
    fit_file = paths.output/'training.json'
    beta = train(paths, fit_file)
    stream, fixed, split, _, inputs, digest = audit.load_run(paths.data)
    source_file, penalties_file = (audit.RESULTS/p/'development.json' for p in (PARENT, LATEST))
    assert sha(source_file) == old_lock['development'] and sha(penalties_file) == current_lock['development']
    previous, penalties = map(audit.read, (source_file, penalties_file))
    source = {tuple(r['key']): r for r in previous['records']}
    downside = {tuple(r['key']): r for r in penalties['records']}
    rows, probes = [], 0
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        probe = probes < 8
        rows.append(evaluate(d, p, source.pop(key), downside.pop(key), fixed, beta, probe))
        probes += probe
    assert len(rows) == 758 and not source and not downside and probes == 8
    seen = set(split['seen_services'])
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen], 'unseen': [r for r in rows if r['key'][1] not in seen]}
    family, summary = summarize(groups, penalties['family'])
    reference = {tuple(r['key']): r for r in previous['records']}
    gaps = {name: opportunity(group, [reference[tuple(r['key'])] for r in group]) for name, group in groups.items()}
    out = paths.output/'development.json'
    atomic_json(out, {'records': rows, 'family': family, 'summary': summary, 'opportunity': gaps})
    full = summary['all']
    passing = [m for m in rule.MODES if not full['events'][m]['clean_losses'] and
               all(full['paired_pp'][f'{m}/{c}'][1] > 0. for c in (BASE, *prior.BASELINES))]
    mode = max(passing, key=lambda m: full['percent'][m]) if passing else BASE
    atomic_json(paths.output/'freeze.json', {'source': sha(__file__), 'rule': sha(rule.__file__), 'training': sha(fit_file),
                                            'development': sha(out), 'parent': old_lock['development'],
                                            'penalties': current_lock['development'], 'mode': mode, 'input_models': inputs,
                                            'dataset': digest, 'margin': MARGIN, 'rate': RATE, 'one_read': 1,
                                            'stage': 'development_only'})
    print('Development selection', mode, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    run(cli.parse_args())
