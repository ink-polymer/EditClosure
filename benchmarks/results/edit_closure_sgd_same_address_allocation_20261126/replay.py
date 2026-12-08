"""Replan responses at frozen SGD addresses with state-conditional protection."""

from argparse import ArgumentParser
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_noise_confirmation as confirmation
from benchmarks import edit_closure_sgd_same_address_allocation as policy
from benchmarks.results.edit_closure_sgd_boolean_acquisition_20261126 import replay as prior
from experiments.io import atomic_json, sha


AUDIT, SCAN, PRIOR = prior.AUDIT, prior.SCAN, prior.PRIOR
EPS, RATE, MARGIN = prior.EPS, prior.RATE, prior.MARGIN
BASE, LOCKED = 'fixed_boolean', 'locked_allocation'
PEERS = prior.PEERS
PREVIOUS = Path(prior.__file__).parent/'run'


def public(visible, prefix, frozen, archived=None):
    _, states, old, incumbent, history, _ = PRIOR.public(visible, prefix, frozen, archived)
    _, role = PRIOR.parent.scopes(visible, prefix.turn, states)
    claims = prior.parent.evidence.trace(visible, prefix.turn)
    mapped = prior.policy.edit_map(states, role, claims, prefix.turn)
    tables = [mapped[table] for table in old]
    pool = np.unique(np.concatenate(tables))
    binding = confirmation.confirmed_values(AUDIT.evidence.witnesses(visible, prefix.turn))
    binding.update({i: c.value for i, c in claims.items() if c.turn == prefix.turn or c.source == 'answer'})
    confirmed = confirmation.credible_states(states, role, binding)
    anchors = {BASE: incumbent}
    if archived is not None:
        anchors.update({name: archived[old] for name, old in zip(PEERS, prior.parent.MATCHED, strict=True)})
    recap = PRIOR.PRIOR.confirmed.prior.recap_guard
    menus = tuple(AUDIT.budget.decode.branches(visible, prefix, *frozen[:2]))
    joint = menus[0].prior
    supports = [recap.expand_support(visible, i, t, AUDIT.evidence.historical_masks(visible, i, t, prefix.turn)[-1])
                for i, t in history]
    actions = {}
    for q in sorted(set(anchors.values())):
        menu = menus[q]
        assert np.array_equal(menu.states, states)
        table = tables[q]
        laws = prior.TRANSPORT.forecasts((menu.noisy_joint/menu.prior)[:, pool], supports[q], joint[pool])
        variants = {}
        for mode in policy.MODES:
            scope = confirmed if mode.endswith('_confirmed') else role
            persistent = mode.startswith('persistent_')
            requirement, fixed = policy.protection(states, table, history[q][0], supports[q], scope,
                                                   persistent=persistent, all_clean=mode.endswith('_protect_all'))
            objective = laws*scope[pool]
            candidate = policy.optimize(table, requirement, fixed, objective.mean(axis=0), pool)
            rows = np.arange(len(table))
            gain = (objective[:, rows, np.searchsorted(pool, candidate)]
                    - objective[:, rows, np.searchsorted(pool, table)]).sum(axis=1)
            variants[mode] = (candidate if gain.min() > MARGIN else table,
                              gain, requirement, fixed, scope, persistent)
        actions[q] = variants
    return states, tables, pool, anchors, history, supports, actions


def accuracy(table, target, receipt):
    correct = table == target
    clean = int(correct[receipt])
    ratio = Fraction(int(correct.sum()), len(table))
    return [(3*clean+float(ratio))/4, clean, float(ratio)]


def oracle(table, target, receipt, required, fixed, pool):
    utility = np.zeros((len(table), len(pool)))
    if target in pool:
        column = np.searchsorted(pool, target)
        utility[:, column] = 1./len(table)
        utility[receipt, column] += 3.
    return policy.optimize(table, required, fixed, utility, pool)


def frame(d, p, frozen, before, archived, probe):
    visible = SCAN.shared.masked(d, p.turn)
    read = None if archived is None else archived['addresses']
    states, tables, pool, anchors, history, supports, actions = public(visible, p, frozen, read)
    if probe:
        blank = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call)) for t in d.turns))
        masked = public(SCAN.shared.masked(blank, p.turn), p, frozen, read)
        assert masked[3:5] == (anchors, history)
        for left, right in zip((*masked[1], *masked[5]), (*tables, *supports), strict=True):
            np.testing.assert_array_equal(left, right)
        for q, variants in actions.items():
            for mode, a in variants.items():
                b = masked[-1][q][mode]
                for left, right in zip((*a[:2], a[2].states, a[2].quotas, *a[3:5]),
                                       (*b[:2], b[2].states, b[2].quotas, *b[3:5]), strict=True):
                    np.testing.assert_array_equal(left, right)
    key = [p.cluster, p.service, p.turn]
    assert before['key'] == key and history == before['history'] and all(t <= p.turn for _, t in history)
    assert before['incumbent'] == anchors[BASE] and before['peers'] == {m: anchors[m] for m in anchors if m != BASE}
    assert before['tables'] == [t.tolist() for t in tables]
    target, receipts = before['target'], before['observed']
    plain = {name: accuracy(tables[q], target, receipts[q]) for name, q in anchors.items()}
    for name, q in anchors.items():
        np.testing.assert_allclose(plain[name], before['payoff'][q], rtol=0., atol=EPS)
    output = {'key': key, 'history': history, 'addresses': anchors, 'probe': probe, 'target': target, 'received': receipts,
              'old': plain, 'new': {}, 'audit': {}, 'upper': {}, 'previous': before['previous']}
    for name, q in anchors.items():
        values = {}
        for mode, (answer, gain, required, fixed, scope, persistent) in actions[q].items():
            evaluated = accuracy(answer, target, receipts[q])
            changes = np.flatnonzero(answer != tables[q])
            credible, covered = policy.realized_protection(states, history[q][0], supports[q], scope,
                                                            target, receipts[q], persistent=persistent)
            if credible:
                assert evaluated[2]+EPS >= plain[name][2]
            if covered and (credible or mode.endswith('_protect_all')):
                assert evaluated[1] >= plain[name][1]
            values[mode] = evaluated
            if name == BASE:
                best = oracle(tables[q], target, receipts[q], required, fixed, pool)
                upper = accuracy(best, target, receipts[q])
                assert upper[0]+EPS >= max(evaluated[0], plain[name][0])
                output['upper'][mode] = upper
                output['audit'][mode] = {'n_changed': len(changes), 'scope': credible, 'support': covered,
                                         'gain': gain.tolist(), 'frozen_rows': np.flatnonzero(fixed.any(axis=1)).tolist(),
                                         'quotas': [[s, n] for s, n in zip(required.states.tolist(), required.quotas.tolist(),
                                                                          strict=True) if n],
                                         'edits': [[i, int(answer[i])] for i in changes.tolist()],
                                         'oracle_edits': [[i, int(best[i])] for i in np.flatnonzero(best != tables[q]).tolist()]}
        output['new'][name] = values
    return output


def replay(stream, frozen, parent, raw=None):
    book = {tuple(r['key']): r for r in parent}
    old = None if raw is None else {tuple(r['key']): r for r in raw}
    rows = []
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        rows.append(frame(d, p, frozen, book.pop(key), None if old is None else old.pop(key), len(rows)<3))
        if len(rows) % 1400 == 0:
            print('Replayed frames', len(rows), flush=True)
    assert not book and not old
    return rows


def effects(rows, mode):
    differences = np.stack([np.asarray(r['new'][BASE][mode])-r['old'][BASE] for r in rows])
    reports = [r['audit'][mode] for r in rows if r['audit'][mode]['n_changed']]
    return {'gain_pp': 100*float(differences[:, 0].mean()), 'clean_fixes': int((differences[:, 1]>0).sum()),
            'clean_losses': int((differences[:, 1]<0).sum()), 'uniform_fixes': int((differences[:, 2]>EPS).sum()),
            'uniform_losses': int((differences[:, 2]<-EPS).sum()), 'changed': len(reports),
            'edited_outside_scope': sum(not t['scope'] for t in reports),
            'edited_outside_support': sum(not t['support'] for t in reports)}


def summarize(groups, mode, inherited):
    before = (BASE, *PEERS)
    after = (LOCKED, *policy.MODES, *(f'upper_{m}' for m in policy.MODES))
    peers = tuple(f'allocated_{m}' for m in PEERS)
    pairs = [(m, c) for m in after for c in (*before, *peers)]
    family = inherited+len(groups)*len(pairs)
    summary = {}
    for name, rows in groups.items():
        matrix = {m: np.asarray([r['old'][m][0] for r in rows]) for m in before}
        matrix.update({m: np.asarray([r['new'][BASE][m][0] for r in rows]) for m in policy.MODES})
        matrix.update({f'upper_{m}': np.asarray([r['upper'][m][0] for r in rows]) for m in policy.MODES})
        matrix[LOCKED] = matrix[mode]
        matrix.update({f'allocated_{m}': np.asarray([r['old'][m][0] if mode == BASE else r['new'][m][mode][0] for r in rows])
                       for m in PEERS})
        delta = np.column_stack([matrix[m]-matrix[c] for m, c in pairs])
        delta[np.abs(delta)<EPS] = 0.
        intervals, count = AUDIT.REPLAY.archive.intervals(rows, delta, family)
        summary[name] = {'frames': len(rows), 'dialogues': count,
                         'percent': {m: 100*float(v.mean()) for m, v in matrix.items()},
                         'paired_pp': {f'{m}/{c}': v.tolist() for (m, c), v in zip(pairs, intervals, strict=True)},
                         'effects': {m: effects(rows, m) for m in policy.MODES}}
        print(name, summary[name]['percent'], summary[name]['effects'], flush=True)
    return family, summary


def run(paths):
    paths.output.mkdir()
    last = PREVIOUS/'freeze.json'
    lock = AUDIT.read(last)
    assert lock['source'] == sha(prior.__file__) and lock['policy'] == sha(prior.policy.__file__)
    assert lock['mode'] == prior.INCUMBENT and lock['one_read'] == 1 and lock['rate'] == RATE and lock['margin'] == MARGIN
    assert all(lock[k] == sha(PREVIOUS/f'{k}.json') for k in ('training', 'development'))
    dev, fixed, split, _, inputs, release = AUDIT.load_run(paths.data)
    assert inputs == lock['inputs']
    reader_lock = AUDIT.read(AUDIT.INPUTS['reader_freeze'])
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    calibration = AUDIT.read(AUDIT.INPUTS['calibration'])
    training, _, digest = AUDIT.RANK.read_split(paths.data/'train')
    assert digest == reader_lock['datasets'][0]
    old = AUDIT.read(PREVIOUS/'training.json')
    train_rows = replay(SCAN.shared.frame_rows(training, reader, calibration), fixed, old['records'])
    assert len(train_rows) == 5629 and sum(len(r['history']) for r in train_rows) == 12953
    training = paths.output/'training.json'
    trained = {m: effects(train_rows, m) for m in policy.MODES}
    atomic_json(training, {'records': train_rows, 'dataset': digest, 'effects': trained})
    print('Training effects', trained, flush=True)
    old, raw = (AUDIT.read(p/'development.json') for p in (PREVIOUS, SCAN.ORIGINAL))
    rows = replay(dev, fixed, old['records'], raw['records'])
    known = set(split['seen_services'])
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in known], 'unseen': [r for r in rows if r['key'][1] not in known]}
    assert [len(v) for v in groups.values()] == [758, 413, 345]
    measured = {m: effects(rows, m) for m in policy.MODES}
    passing = [m for m in policy.MODES if min(trained[m]['gain_pp'], measured[m]['gain_pp']) > EPS
               and trained[m]['clean_losses'] == measured[m]['clean_losses'] == 0 and effects(groups['unseen'], m)['gain_pp'] >= -EPS]
    mode = max(passing, key=lambda m: measured[m]['gain_pp'], default=BASE)
    family, summary = summarize(groups, mode, old['family'])
    dev_path, seal = paths.output/'development.json', paths.output/'freeze.json'
    atomic_json(dev_path, {'records': rows, 'family': family, 'summary': summary})
    atomic_json(seal, {'source': sha(__file__), 'policy': sha(policy.__file__), 'previous': sha(last), 'inputs': inputs,
                       'training': sha(training), 'development': sha(dev_path), 'release': release,
                       'mode': mode, 'one_read': 1, 'rate': RATE, 'margin': MARGIN, 'stage': 'historical_replay'})
    print('Development lock', mode, flush=True)
    old, raw = (AUDIT.read(p/'historical.json') for p in (PREVIOUS, SCAN.ORIGINAL))
    assert old['freeze'] == sha(last)
    hist = SCAN.count_history.historical
    registry, truth = AUDIT.read(hist.ROSTER), AUDIT.read(hist.SOURCE)
    groups = {}
    for (name, part), expected in zip(SCAN.count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, identity = AUDIT.RANK.read_split(paths.data/part, multi=True)
        assert expected == identity
        keep = set(registry['roster'][name])
        facts = {(r['dialogue'], r['service'], r['turn']): r for r in truth['records'][name] if r['dialogue'] in keep}
        stream = AUDIT.budget.previous.screen.model_records([d for d in dialogues if d.cluster in keep], facts, reader, calibration)
        groups[name] = replay(((d, p) for _, _, _, p, _, _, d, _ in stream), fixed, old['records'][name], raw['records'][name])
        assert not facts
    family, summary = summarize(groups, mode, old['family'])
    atomic_json(paths.output/'historical.json', {'records': groups, 'freeze': sha(seal), 'family': family, 'summary': summary})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args())
