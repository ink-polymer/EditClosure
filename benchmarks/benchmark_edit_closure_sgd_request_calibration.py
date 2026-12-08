"""Fit numeric-request evidence against an out-of-service closed-state posterior."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_log_witness as archive
from . import edit_closure_sgd_request_calibration as calibration


decode, rank, shared, energy = archive.decode, archive.rank, archive.shared, archive.previous.energy
INPUTS = (*archive.INPUTS, 'component', 'development')
MODES = ('frozen_witness', 'pooled_odds', 'context_odds', 'schema_odds', 'schema_positive', 'service_agreement', 'hard_request')


def inspect(dialogue, prefix, menu, paid, coefficients, bindings):
    proposed, weights = decode.select(menu, coefficients)
    original = np.where(menu.witnessed, proposed[:, 1], proposed[:, 4])
    responsibility = np.where(menu.witnessed, 1., weights[:, 2])
    evidence = calibration.extract(dialogue, prefix.turn, paid, menu, responsibility, original, bindings)
    return original, responsibility, evidence


def training_rows(fitting, component, frozen, coefficients):
    groups = np.asarray([d.service for d, _ in fitting])
    rows, accounts = [], []
    requests = []
    for d, p in fitting:
        visible = shared.previous.masked(d, p.turn)
        bindings, _ = archive.witness.terminal_bindings(visible, p.turn, only_requests=True)
        requests.append((visible, bindings))
    for fold, (training, held) in enumerate(GroupKFold(n_splits=4).split(fitting, groups=groups)):
        expected = component['folds'][fold]
        if sorted(set(groups[held])) != expected['held'] or sorted(set(groups[training])) != expected['fit']:
            raise ValueError('Changed the original service-held fit')
        models, _, absent = energy.learn([fitting[j] for j in training], frozen)
        if absent:
            raise ValueError('A service-held fit lost a terminal state')
        start = len(rows)
        frame_count = 0
        for j in held:
            d, p = fitting[j]
            visible, bindings = requests[j]
            if not bindings:
                continue
            examples = []
            for q, (menu, (paid, _)) in enumerate(zip(decode.branches(visible, p, frozen, models[1]), p.anchors, strict=True)):
                _, _, evidence = inspect(visible, p, menu, paid, coefficients, bindings)
                if evidence is not None:
                    examples.append((q, evidence))
            if not examples:
                continue
            frame_count += 1
            label, observed = rank.factual(d, p)
            present = all(label[k] == v for k, v in bindings.items())
            for q, evidence in examples:
                _, mass = decode.label_components(len(evidence.mass), observed[q]-2)
                rows.append((d.service, fold, evidence, present, mass/len(examples)))
        accounts.append({'services': expected['held'], 'original_frames': len(held), 'bound_frames': frame_count,
                         'usable_addresses': len(rows)-start})
        print('Fold', fold+1, accounts[-1], flush=True)
    return rows, accounts


def train(rows):
    labels = tuple(sorted({term for _, _, evidence, _, _ in rows for term in evidence.terms}))
    feature = {'pooled': 0, 'context': len(calibration.CONTEXT), 'schema': len(calibration.CONTEXT)+len(labels)}
    counts = Counter(service for service, *_ in rows)
    mass = np.concatenate([weight/counts[service] for service, _, _, _, weight in rows])
    target = np.concatenate([np.full(len(evidence.mass), label) for _, _, evidence, label, _ in rows])
    base = np.concatenate([evidence.mass for _, _, evidence, _, _ in rows])
    x = np.concatenate([calibration.design(evidence, labels) for _, _, evidence, _, _ in rows])
    folds = np.concatenate([np.full(len(evidence.mass), fold) for _, fold, evidence, _, _ in rows])
    weights = {name: calibration.fit(base, x[:, :n], target, mass) for name, n in feature.items()}
    held = []
    for k in range(4):
        use = folds != k
        held.append(calibration.fit(base[use], x[use], target[use], mass[use]))
    return labels, weights, held, counts, int(target.sum()), len(target)


def decisions(visible, prefix, menu, paid, coefficients, bindings, learned):
    original, responsibility, evidence = inspect(visible, prefix, menu, paid, coefficients, bindings)
    hard = archive.witness.enforce(menu, original, responsibility, bindings)
    if evidence is None:
        return np.column_stack((original, original, original, original, original, original, hard)), None
    labels, fitted, folds = learned
    features = calibration.design(evidence, labels)
    effects = [fit[0] + features[:, :len(fit)-1] @ fit[1:] for fit in fitted.values()]
    minimum = np.maximum(0., np.min([fit[0]+features @ fit[1:] for fit in folds], axis=0))
    increments = (*effects, np.maximum(0., effects[-1]), minimum)
    picks = [calibration.apply(evidence, original, value) for value in increments]
    return np.column_stack((original, *picks, hard)), (evidence, np.column_stack(increments))


def evaluate(dialogue, prefix, record, frozen, shape, coefficients, learned):
    q = record['read_field']
    history = [[slot, a[0]] for slot, a in prefix.anchors]
    if history != record['history'] or any(t > prefix.turn for _, t in history):
        raise ValueError('An arm changed the protected EC² read address')
    visible = shared.previous.masked(dialogue, prefix.turn)
    bindings, _ = archive.witness.terminal_bindings(visible, prefix.turn, only_requests=True)
    if {str(k): v for k, v in bindings.items()} != record['requested']:
        raise ValueError('The original numeric request extractor changed')
    menu = tuple(decode.branches(visible, prefix, frozen, shape))[q]
    picks, detail = decisions(visible, prefix, menu, history[q][0], coefficients, bindings, learned)
    values = menu.states[picks]
    np.testing.assert_array_equal(values[:, [0, -1]], np.asarray(record['plans'])[:, [0, archive.METHODS.index('request_numeric')]])
    truth, observed = rank.factual(dialogue, prefix)
    y = observed[q]-2
    matches = (values == truth).all(axis=2)
    _, p = decode.label_components(len(matches), y)
    score = p @ matches
    oracle = float(score[0])
    if detail is not None:
        e, _ = detail
        both = np.stack((menu.states[e.consistent], menu.states[e.inconsistent]), axis=1)
        oracle = float(p @ ((both == truth).all(axis=2).any(axis=1)))
    return {'key': record['key'], 'history': history, 'address': q, 'observed': y, 'target': truth,
            'requested': bindings, 'scores': score.tolist(), 'clean': matches[y].astype(int).tolist(),
            'plans': values.tolist(), 'oracle': oracle, 'original_ec2': record['scores'][-1],
            'event_mass': None if detail is None else detail[0].mass.tolist(),
            'adjustments': None if detail is None else detail[1].tolist()}


def run(paths):
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    e, j, u, weights, d, reader_lock, correction, component = map(rank.load, (paths.energy, paths.joint, paths.unary,
        paths.decoder, paths.development, paths.reader_freeze, paths.calibration, paths.component))
    if (d['source'] != sha(archive.__file__) or d['implementation'] != sha(archive.witness.__file__)
            or weights['source'] != sha(decode.__file__) or weights['inputs']['component'] != inputs['component']
            or d['inputs'] != {k: inputs[k] for k in archive.INPUTS} or reader_lock['model'] != inputs['reader']):
        raise ValueError('The original decoder, calibration, and data inputs changed')
    reader = joblib.load(paths.reader)
    train_data, dev_data = (rank.read_split(paths.data/s) for s in ('train', 'dev'))
    if [train_data[2], dev_data[2]] != reader_lock['datasets'][:2]:
        raise ValueError('The original training/development split changed')
    ids = [{rank.noisy.fingerprint(x) for x in part[0]} for part in (train_data, dev_data)]
    if ids[0] & ids[1] or set.union(*ids) != set(reader['fit_text']):
        raise ValueError('Original reader split identity did not reproduce')
    fitting = list(shared.previous.frame_rows(train_data[0], reader, correction))
    if len(fitting) != component['training_frames']:
        raise ValueError('Changed the original supervised decision frames')
    frozen = (np.asarray(u['fit']['weights']), [tuple(x) for x in j['named_pairs']],
              {k: np.asarray(x['weights']) for k, x in j['fit']['uncertain'].items()})
    coefficients = tuple(map(np.asarray, weights['weights']))
    train_rows, folds = training_rows(fitting, component, frozen, coefficients)
    terms, estimates, ensemble, counts, positive, responses = train(train_rows)
    shape = np.asarray(e['fit'][1]['weights'])
    reference = {tuple(row['key']): row for row in d['records']}
    rows = [evaluate(dialogue, p, reference.pop((p.cluster, p.service, p.turn)), frozen, shape,
                     coefficients, (terms, estimates, ensemble))
            for dialogue, p in shared.previous.frame_rows(dev_data[0], reader, correction)]
    if reference or len(rows) != 758:
        raise ValueError('Changed the original development frames')
    print('Usable addresses', len(train_rows), 'positive responses', positive, 'responses', responses, flush=True)
    print('Development', dict(zip(MODES, (100.*np.asarray([r['scores'] for r in rows]).mean(axis=0)).tolist(), strict=True)), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(calibration.__file__),
                'inputs': inputs, 'methods': MODES, 'seen_services': d['seen_services'], 'folds': folds, 'terms': terms,
                'fit': {k: v.tolist() for k, v in estimates.items()}, 'ensemble': [v.tolist() for v in ensemble],
                'training_addresses_by_service': dict(counts), 'positive_responses': positive, 'responses': responses,
                'records': rows}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', *INPUTS, 'output'):
        cli.add_argument('--'+name.replace('_', '-'), required=True, type=Path)
    run(cli.parse_args())
