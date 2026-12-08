"""Replay schema Boolean evidence at each frozen SGD read address."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_boolean_evidence as evidence
from benchmarks.results.edit_closure_sgd_clean_transport_20261126 import replay as parent
from experiments.io import atomic_json, sha


PRIOR = parent.parent
AUDIT, SCAN = parent.AUDIT, parent.SCAN
RATE, MARGIN, EPS = parent.RATE, parent.MARGIN, parent.EPS
BASE = parent.BASE
ARMS = ('role_edit', 'boolean_direct', 'boolean_confirmed', 'combined',
        'boolean_guarded', 'boolean_guarded_confirmed')
LOCKED = 'boolean_locked'
MATCHED = PRIOR.MATCHED
READOUT_PEERS = tuple('shared_readout_'+m.removeprefix('allocated_') for m in MATCHED)
PREVIOUS = AUDIT.RESULTS/'edit_closure_sgd_clean_transport_20261126'/'run'


def public(visible, prefix, fixed, archived=None):
    _, states, tables, q, history, _ = PRIOR.public(visible, prefix, fixed, archived)
    _, scope = PRIOR.parent.scopes(visible, prefix.turn, states)
    direct = evidence.trace(visible, prefix.turn)
    recap = evidence.trace(visible, prefix.turn, confirmed=True)
    repaired = evidence.repair_tables(states, tables, scope, direct, recap, prefix.turn)
    assert tuple(repaired) == ARMS
    return states, tables, q, history, direct, recap, repaired


def scores(tables, q, target, observed):
    return PRIOR.PRIOR.effective_score(tables[q], target, observed[q])


def measure(dialogue, prefix, public_result):
    states, tables, q, history, direct, recap, repaired = public_result
    label, observed, archived = PRIOR.factual(dialogue, prefix, states, tables)
    performance = {BASE: archived[q].tolist()}
    performance.update({m: scores(tab, q, label, observed) for m, tab in repaired.items()})
    emitted = {BASE: any(label in t for t in tables),
               **{m: any(label in t for t in variants) for m, variants in repaired.items()}}
    candidates = {}
    for method, claims in (('direct', direct), ('recap', recap)):
        candidates[method] = [[i, c.value, c.source, c.turn, bool(states[label, i] == c.value)]
                              for i, c in sorted(claims.items())]
    deltas = {m: [[int(i), int(tab[q][i])] for i in np.flatnonzero(tables[q] != tab[q])]
              for m, tab in repaired.items()}
    return {'key': [prefix.cluster, prefix.service, prefix.turn], 'read': q, 'history': history,
            'target': int(label), 'observed': observed, 'values': performance, 'emittable': emitted,
            'claims': candidates, 'edits': deltas}


def effects(rows):
    summary = {}
    for method in ARMS:
        source = [r['values'][method] for r in rows]
        base = np.asarray([r['values'][BASE] for r in rows])
        differences = np.asarray(source)-base
        summary[method] = {'gain_pp': 100.*float(differences[:, 0].mean()),
                           'clean_fixes': int((differences[:, 1] > 0.).sum()),
                           'clean_losses': int((differences[:, 1] < 0.).sum()),
                           'newly_emittable': sum(r['emittable'][method] and not r['emittable'][BASE] for r in rows),
                           'lost_emittable': sum(r['emittable'][BASE] and not r['emittable'][method] for r in rows)}
    return summary


def claim_summary(rows):
    counts = {stage: Counter() for stage in ('direct', 'recap')}
    for row in rows:
        for stage, entries in row['claims'].items():
            for _, _, source, _, correct in entries:
                counts[stage][source+('_correct' if correct else '_wrong')] += 1
    return {stage: dict(values) for stage, values in counts.items()}


def train(paths, fixed, reader, calibration, reader_lock):
    dialogues, _, identity = AUDIT.RANK.read_split(paths.data/'train')
    assert identity == reader_lock['datasets'][0]
    rows = []
    for d, p in SCAN.shared.frame_rows(dialogues, reader, calibration):
        result = public(SCAN.shared.masked(d, p.turn), p, fixed)
        rows.append(measure(d, p, result))
        if len(rows) % 1400 == 0:
            print('Training frames', len(rows), flush=True)
    assert len(rows) == 5629 and sum(len(r['history']) for r in rows) == 12953
    return {'records': rows, 'effects': effects(rows), 'claims': claim_summary(rows), 'dataset': identity}


def replay(stream, original, previous, fixed, locked):
    books = [{tuple(r['key']): r for r in a} for a in (original, previous)]
    output = []
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        receipt, last = (b.pop(key) for b in books)
        visible = SCAN.shared.masked(d, p.turn)
        evidence_state = public(visible, p, fixed, receipt['addresses'])
        row = measure(d, p, evidence_state)
        assert row['history'] == receipt['history'] == last['history']
        assert row['read'] == last['incumbent']
        assert row['target'] == receipt['target'] and row['observed'] == receipt['observed']
        assert [a.tolist() for a in evidence_state[1]] == receipt['tables']
        np.testing.assert_allclose(row['values'][BASE], receipt['returns'][row['read']], atol=EPS, rtol=0.)
        assert abs(row['values'][BASE][0]-last['scores'][BASE]) <= EPS
        if len(output) < 3:
            modified = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call, 'unused'))
                                               for t in d.turns))
            alternate = public(SCAN.shared.masked(modified, p.turn), p, fixed, receipt['addresses'])
            assert alternate[2:6] == evidence_state[2:6]
            for name in ARMS:
                for a, b in zip(alternate[6][name], evidence_state[6][name], strict=True):
                    np.testing.assert_array_equal(a, b)
        row['probe'] = len(output) < 3
        row['comparators'] = last['scores']
        row['peer_values'] = {}
        for arm in (BASE, *ARMS):
            candidate = evidence_state[1] if arm == BASE else evidence_state[6][arm]
            row['peer_values'][arm] = {new: scores(candidate, receipt['addresses'][old], row['target'], row['observed'])[0]
                                       for new, old in zip(READOUT_PEERS, MATCHED, strict=True)}
        assert all(abs(row['peer_values'][BASE][new]-last['scores'][old]) <= EPS
                   for new, old in zip(READOUT_PEERS, MATCHED, strict=True))
        row['values'][LOCKED] = row['values'][locked]
        output.append(row)
    assert not any(books)
    return output


def summarize(groups, inherited, locked):
    oldest = tuple(next(iter(groups.values()))[0]['comparators'])
    controls = (*oldest, *READOUT_PEERS)
    pairs = [(a, c) for a in (*ARMS, LOCKED) for c in controls]
    family = inherited+len(groups)*len(pairs)
    result = {}
    for group, rows in groups.items():
        matrix = {m: np.asarray([r['comparators'][m] for r in rows]) for m in oldest}
        matrix.update({m: np.asarray([r['peer_values'][locked][m] for r in rows]) for m in READOUT_PEERS})
        matrix.update({m: np.asarray([r['values'][m][0] for r in rows]) for m in (*ARMS, LOCKED)})
        contrast = np.column_stack([matrix[a]-matrix[c] for a, c in pairs])
        contrast[np.abs(contrast) < EPS] = 0.
        ci, size = AUDIT.REPLAY.archive.intervals(rows, contrast, family)
        changes = effects(rows)
        result[group] = {'frames': len(rows), 'dialogues': size,
                         'scores': {m: float(100.*a.mean()) for m, a in matrix.items()},
                         'paired_pp': {f'{a}/{c}': band.tolist() for (a, c), band in zip(pairs, ci, strict=True)},
                         'effects': changes, 'claims': claim_summary(rows)}
        print(group, {m: result[group]['scores'][m] for m in (BASE, *ARMS, LOCKED, *READOUT_PEERS)},
              {m: (v['clean_fixes'], v['clean_losses'], v['newly_emittable']) for m, v in changes.items()}, flush=True)
    return family, result


def run(paths):
    parent_lock = PREVIOUS/'freeze.json'
    previous = AUDIT.read(parent_lock)
    assert previous['source'] == sha(parent.__file__) and previous['rule'] == sha(parent.transport.__file__)
    assert previous['one_read'] == 1 and previous['rate'] == RATE and previous['margin'] == MARGIN
    stream, fixed, split, _, inputs, identity = AUDIT.load_run(paths.data)
    reader_lock = AUDIT.read(AUDIT.INPUTS['reader_freeze'])
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    calibration = AUDIT.read(AUDIT.INPUTS['calibration'])
    paths.output.mkdir()
    training = train(paths, fixed, reader, calibration, reader_lock)
    training_file = paths.output/'training.json'
    atomic_json(training_file, training)
    print('Training diagnostics', training['effects'], training['claims'], flush=True)
    old, ref = (AUDIT.read(p/'development.json') for p in (SCAN.ORIGINAL, PREVIOUS))
    assert previous['development'] == sha(PREVIOUS/'development.json')
    rows = replay(stream, old['records'], ref['records'], fixed, BASE)
    measured = effects(rows)
    admitted = [m for m, v in measured.items() if v['gain_pp'] > EPS and v['clean_fixes'] >= v['clean_losses']
                and training['effects'][m]['gain_pp'] > EPS]
    selected = max(admitted, key=lambda m: measured[m]['gain_pp']) if admitted else BASE
    for row in rows:
        row['values'][LOCKED] = row['values'][selected]
    seen = set(split['seen_services'])
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen],
              'unseen': [r for r in rows if r['key'][1] not in seen]}
    assert [len(r) for r in groups.values()] == [758, 413, 345]
    family, summary = summarize(groups, ref['family'], selected)
    development, seal = paths.output/'development.json', paths.output/'freeze.json'
    atomic_json(development, {'records': rows, 'summary': summary, 'family': family})
    atomic_json(seal, {'source': sha(__file__), 'policy': sha(evidence.__file__), 'previous': sha(parent_lock),
                       'training': sha(training_file), 'development': sha(development), 'mode': selected,
                       'one_read': 1, 'rate': RATE, 'margin': MARGIN, 'inputs': inputs, 'release': identity,
                       'stage': 'development_and_previously_scored_historical'})
    print('Development lock', selected, flush=True)
    old, ref = (AUDIT.read(p/'historical.json') for p in (SCAN.ORIGINAL, PREVIOUS))
    assert ref['freeze'] == sha(parent_lock)
    historic = SCAN.count_history.historical
    roster, truth = AUDIT.read(historic.ROSTER), AUDIT.read(historic.SOURCE)
    cohorts = {}
    for (group, part), expected in zip(SCAN.count_history.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogs, _, manifest = AUDIT.RANK.read_split(paths.data/part, multi=True)
        assert manifest == expected
        keep = set(roster['roster'][group])
        ledger = {(r['dialogue'], r['service'], r['turn']): r for r in truth['records'][group] if r['dialogue'] in keep}
        stream = AUDIT.budget.previous.screen.model_records([d for d in dialogs if d.cluster in keep], ledger, reader, calibration)
        cohorts[group] = replay(((d, p) for _, _, _, p, _, _, d, _ in stream),
                                old['records'][group], ref['records'][group], fixed, selected)
        assert not ledger
    family, summary = summarize(cohorts, ref['family'], selected)
    atomic_json(paths.output/'historical.json', {'freeze': sha(seal), 'records': cohorts, 'summary': summary, 'family': family})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args())
