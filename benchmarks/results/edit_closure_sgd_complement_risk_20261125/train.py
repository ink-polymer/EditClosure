"""Reconstruct training-service-held masses for the count-refined state scope."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from benchmarks import edit_closure_sgd_complement_risk as rule
from benchmarks import edit_closure_sgd_count_commitment as count
from benchmarks.results.edit_closure_sgd_scope_calibration_20261125 import fit as old
from experiments.io import atomic_json, sha


audit, energy = old.audit, old.energy
SOURCE = 'edit_closure_sgd_scope_calibration_20261125/training.json'
FEATURES = ('intercept', 'shared_counts_refine_scope', 'literal_counts_add_refinement')


def bucket_inputs(visible, prefix, states, scope):
    terminal, _ = count.trace(visible, prefix.turn)
    confirmed, literal = (count.scoped(states, scope, evidence) for evidence in terminal)
    removed = scope & ~literal
    return rule.partition(scope, literal), np.asarray([1., bool((removed & ~confirmed).any()),
                                                        bool((removed & confirmed).any())])


def sample(d, p, frozen, shape):
    visible = audit.CAL.shared.previous.masked(d, p.turn)
    states, priors, old_group, _, _ = old.probabilities(visible, p, frozen, shape)
    group, features = bucket_inputs(visible, p, states, old_group == 0)
    forecast = [rule.mass(law, group).tolist() for law in priors]
    truth = d.turns[p.turn].reference
    target, = np.flatnonzero((states == truth).all(axis=1))
    return {'key': [p.cluster, p.service, p.turn], 'design': features.tolist(), 'prior': forecast,
            'target': int(group[target]), 'original_target': int(old_group[target])}


def optimize(records, partitions):
    p, x, y, _ = old.readout(records)
    services = np.asarray([r['key'][1] for r in records])
    crossfit = np.empty_like(p)
    summary = {}
    for (fit, test), part in zip(GroupKFold(n_splits=4).split(records, groups=services), partitions, strict=True):
        assert sorted(set(services[fit])) == part['fit'] and sorted(set(services[test])) == part['held']
        for j, beta in enumerate(old.fit([records[k] for k in fit])):
            crossfit[test, j] = rule.posterior(p[test, j], x[test], beta)
        summary['+'.join(part['held'])] = {m: old.scoring(p[test, j], crossfit[test, j], y[test])
                                           for j, m in enumerate(('joint', 'independent'))}
    final = old.fit(records)
    aggregate = {m: old.scoring(p[:, j], crossfit[:, j], y) for j, m in enumerate(('joint', 'independent'))}
    return [w.tolist() for w in final], aggregate, summary


def run(paths):
    original = audit.read(SOURCE)
    assert original['source'] == sha(old.__file__)
    lock = audit.read(audit.INPUTS['reader_freeze'])
    reader_file = audit.RESULTS/audit.INPUTS['reader']
    assert lock['model'] == sha(reader_file)
    reader = joblib.load(reader_file)
    calibration = audit.read(audit.INPUTS['calibration'])
    _, fixed, _, _, inputs, _ = audit.load_run(paths.data)
    assert original['input_models'] == inputs
    dialogues, _, data = audit.RANK.read_split(paths.data/'train')
    assert data == original['dataset'] == lock['datasets'][0]
    frames = list(audit.CAL.shared.previous.frame_rows(dialogues, reader, calibration))
    services = np.asarray([d.service for d, _ in frames])
    partitions = original['partitions']
    records = [None]*len(frames)
    for (fit, test), part in zip(GroupKFold(n_splits=4).split(frames, groups=services), partitions, strict=True):
        assert sorted(set(services[fit])) == part['fit'] and sorted(set(services[test])) == part['held']
        shapes, _, absent = energy.learn([frames[j] for j in fit], fixed[0])
        assert not absent
        for j in test:
            records[j] = sample(*frames[j], fixed[0], shapes[1])
        print('Rebuilt count scope for held services', part['held'], len(test), flush=True)
    assert len(records) == 5629
    for r, before in zip(records, original['records'], strict=True):
        assert r['key'] == before['key'] and r['original_target'] == before['target']
        np.testing.assert_allclose(np.asarray(r['prior'])[:, 2], np.asarray(before['prior'])[:, 1:].sum(axis=1), atol=1e-12, rtol=0.)
    weights, metrics, groups = optimize(records, partitions)
    print('Held-service calibration', metrics, flush=True)
    atomic_json(paths.output, {'source': sha(__file__), 'rule': sha(rule.__file__), 'count_rule': sha(count.__file__),
                              'reference': sha(audit.RESULTS/SOURCE), 'records': records, 'partitions': partitions,
                              'features': FEATURES, 'input_models': inputs, 'dataset': data, 'weights': weights,
                              'metrics': metrics, 'groups': groups, 'stage': 'training_only'})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    run(cli.parse_args())
