"""Score updated property constraints, address choice and their interaction."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_property_update as policy
from experiments.io import atomic_json, sha
from . import sgd_restaurant_price_override as parent


study, gate, BASE = parent.study, parent.gate, parent.BASE
MODES = policy.MODES


def homes(row):
    return row['key'][1].startswith('Homes_')


def replay(data, part, rows, fixed, runtime, expected_homes):
    split, _, (_, originals, composed) = study.SCOPE.read_input(part)
    release, _, fingerprint = study.AUDIT.RANK.read_split(data/split)
    reader_lock = study.AUDIT.read(study.AUDIT.INPUTS['reader_freeze'])
    if fingerprint != reader_lock['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The original release changed')
    reader = joblib.load(study.AUDIT.RESULTS/study.AUDIT.INPUTS['reader'])
    calibration = study.AUDIT.read(study.AUDIT.INPUTS['calibration'])
    pending = {tuple(r['key']): r for r in rows if homes(r)}
    if len(pending) != expected_homes:
        raise ValueError('The original property roster changed')
    window = runtime['quantity_receipt_route']['selected']
    margin = runtime['quantity_receipt_route']['margin']
    for row in rows:
        row['scores'].update(dict.fromkeys(MODES, row['scores'][BASE]))
        row['addresses'] = dict.fromkeys(MODES, row['chosen'])
    stream = study.AUDIT.CAL.shared.previous.frame_rows(
        [d for d in release if d.service.startswith('Homes_')], reader, calibration)
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        row = pending.pop(key)
        history, turn, q = row['history'], prefix.turn, row['chosen']
        visible = study.ORIG.SCAN.shared.masked(dialogue, turn)
        facts = policy.evidence(visible, turn, history, window)
        if not any(facts[:2]):
            continue
        if facts != policy.evidence(dialogue, turn, history, window):
            raise ValueError(f'Property decision depends on private values: {key}')
        dims = tuple(map(len, dialogue.domains))
        grid = parent.previous.state_grid(dims)
        native = list(parent.previous.legal_tables(visible, prefix, fixed, runtime, history))
        if [address for address, _ in native] != list(range(len(history))):
            raise ValueError(f'Invalid original menu: {key}')
        current = [np.ravel_multi_index(a.T, dims) for _, a in native]
        initial = [np.asarray(originals[key]['decoded'][str(address)][study.SCOPE.parent.ANCHOR]) for address, _ in native]
        protected = study.ORIG.previous.cue(composed[key], 'carrier') | study.ORIG.previous.cue(composed[key], 'preference')
        candidates = policy.results(dialogue.domains, grid, history, initial, current, protected, q, facts, turn, margin)
        legal_edits = set(facts[0]) | set(facts[1])
        for mode, (tables, address) in candidates.items():
            if not 0 <= address < len(history):
                raise ValueError(f'Invalid selected address: {key}/{mode}')
            for original, previous, revised, (paid, _) in zip(initial, current, tables, history, strict=True):
                delta = grid[revised] != grid[previous]
                if (delta[:, paid].any() or (delta.sum(axis=1) > 1).any()
                        or ((grid[revised] != grid[original]).sum(axis=1) > 2).any()
                        or not set(np.flatnonzero(delta.any(axis=0))) <= legal_edits
                        or any(delta[:, i].any() and (grid[revised][delta[:, i], i] != v).any() for i, v in protected.items())):
                    raise ValueError(f'Property update violated closure: {key}/{mode}')
        # Select the decoder and address before exposing the factual read or state.
        truth, received = study.AUDIT.RANK.factual(dialogue, prefix)
        target = np.ravel_multi_index(truth, dims)
        baseline = [study.ORIG.score(a, target, v-2) for a, v in zip(current, received, strict=True)]
        if baseline != row['scores'][BASE]:
            raise ValueError(f'Frozen response payoffs changed: {key}')
        row['property_evidence'] = {
            name: [[dialogue.slots[i], value, truth[i]] for i, value in evidence.items()]
            for name, evidence in zip(('logged', 'revised'), facts[:2], strict=True)
        }
        for mode, (tables, address) in candidates.items():
            row['addresses'][mode] = address
            row['scores'][mode] = [study.ORIG.score(a, target, v-2) for a, v in zip(tables, received, strict=True)]
    if pending:
        raise ValueError('Original property frames were omitted')


def values(rows, mode, scenario):
    if mode == BASE:
        return study.booking.values(rows, mode, scenario)
    points = np.asarray([r['scores'][mode][r['addresses'][mode]] for r in rows])
    return study.ORIG.expect(points, scenario)


def effects(rows, mode):
    metrics = {'frames': len(rows), 'changed_addresses': sum(r['addresses'][mode] != r['chosen'] for r in rows)}
    for scenario in study.SCOPE.SCENARIOS:
        delta = values(rows, mode, scenario)-values(rows, BASE, scenario)
        gain, loss = delta > study.SCOPE.EPS, delta < -study.SCOPE.EPS
        metrics[scenario] = {'gain_pp': 100.*float(delta.mean()), 'repairs': int(gain.sum()), 'regressions': int(loss.sum()),
                             'positive_dialogues': len({r['key'][0] for r, improve in zip(rows, gain, strict=True) if improve})}
    metrics['all_address_clean_regressions'] = sum(
        new[0] < original[0] for row in rows for new, original in zip(row['scores'][mode], row['scores'][BASE], strict=True))
    return metrics


def comparisons(rows, mode, family):
    controls = (BASE, *study.ORIG.PEERS, 'fixed_revised_write')
    report = {}
    for scenario in study.SCOPE.SCENARIOS:
        same_decode = [study.booking.values(rows, mode, scenario, name) for name in study.ORIG.PEERS]
        points = np.column_stack([values(rows, mode, scenario), values(rows, BASE, scenario),
                                  *same_decode, values(rows, 'revised_write', scenario)])
        report[scenario] = gate.comparisons(rows, points[:, :, None], {'metrics': ['state'], 'controls': controls}, family)['state']
    return report


def run(data, output):
    runtime = gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    lock, archive = study.ROOT/'freeze.json', study.ROOT/'summary.json'
    frozen, record = (study.AUDIT.read(p) for p in (lock, archive))
    original_dev = study.ROOT/'development.jsonl.gz'
    if sha(lock) != runtime[BASE]['freeze'] or record['freeze'] != sha(lock) or record['development'] != sha(original_dev):
        raise ValueError('The baseline changed')
    own_audit = study.ROOT.with_name('sgd-property-receipts-20261127.json')
    evidence = study.AUDIT.read(own_audit)
    if evidence['rule'] != sha(policy.property_quantity.__file__):
        raise ValueError('The verified property parser changed')
    _, fixed, cuts, *_ = study.AUDIT.load_run(data)
    train = list(study.rows(data, 'training', runtime, ()))
    original = frozen['training'][frozen['selected']]
    if len(train) != 5629 or any(abs(100.*values(train, BASE, c).mean()-original[c+'_pct']) > study.SCOPE.EPS
                                  for c in ('clean', 'iid25')):
        raise ValueError('The original training roster changed')
    replay(data, 'training', train, fixed, runtime, evidence['views']['training']['frames'])
    training = {m: effects(train, m) for m in MODES}
    folds = [{m: effects([r for r in train if r['key'][1] in f['services']], m) for m in MODES} for f in cuts['folds']]
    admitted = [m for m, s in training.items() if s['iid25']['gain_pp'] > study.SCOPE.EPS
                and not s['all_address_clean_regressions']
                and all(not s[n]['regressions'] for n in study.SCOPE.SCENARIOS)
                and all(f[m]['iid25']['gain_pp'] >= -study.SCOPE.EPS for f in folds)]
    selection = max(admitted, key=lambda m: training[m]['iid25']['gain_pp'], default=BASE)
    print('training', selection, {m: (s['clean'], s['iid25'], s['changed_addresses'], s['all_address_clean_regressions'])
                                  for m, s in training.items()}, flush=True)
    output.mkdir()
    training_trace = output/'property-training.jsonl.gz'
    study.ORIG.dump(training_trace, [r for r in train if homes(r)])
    manifest = output/'freeze.json'
    atomic_json(manifest, {'stage': 'property_closed_training', 'source': sha(__file__), 'policy': sha(policy.__file__),
                           'quantity': evidence['rule'], 'evidence': sha(own_audit), 'base': sha(lock),
                           'training_trace': sha(training_trace), 'read_budget': 1, 'selected': selection,
                           'admitted': admitted, 'training': training, 'folds': folds})

    dev = study.SCOPE.parent.load(original_dev)
    if len(dev) != 758:
        raise ValueError('Original development roster changed')
    for row in dev:
        row['scores'][BASE] = row['scores'][frozen['selected']]
    replay(data, 'development', dev, fixed, runtime, evidence['views']['development']['frames'])
    seen = set(cuts['seen_services'])
    views = {'all': dev, 'property': [r for r in dev if homes(r)], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    prior_report = study.AUDIT.read(study.ROOT.with_name('sgd-joint-channel')/'summary.json')
    family = prior_report['family']+len(views)*len(MODES)*len(study.SCOPE.SCENARIOS)*(len(study.CONTROLS)+1)
    report = {g: {m: {'effects': effects(batch, m), 'comparisons': comparisons(batch, m, family)} for m in MODES}
              for g, batch in views.items()}
    trace = output/'development.jsonl.gz'
    study.ORIG.dump(trace, dev)
    atomic_json(output/'summary.json', {'stage': 'property_closed_archived_development', 'freeze': sha(manifest),
                                        'trace': sha(trace), 'family': family, 'views': report})
    print('development', {g: {m: (s['effects']['clean'], s['effects']['iid25'], s['effects']['changed_addresses'])
                             for m, s in report[g].items()} for g in report}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
