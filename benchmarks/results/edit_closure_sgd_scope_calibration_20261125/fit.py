"""Fit the confidence in public SGD constraints on the original training roster."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from benchmarks import edit_closure_sgd_scope_calibration as rule
from benchmarks.results.edit_closure_sgd_conditioned_selection_20261125 import replay as prior
from experiments.io import atomic_json, sha


audit, energy = prior.audit, prior.audit.CAL.energy
COMPONENT = 'edit_closure_sgd_component_utility_20261125/complete-development.json'
REVISION = re.compile(r"\b(?:actually|instead|change|rather|sorry|cancel|update|don't|do not)\b", re.I)
ALTERNATIVES = re.compile(r'\b(?:or|either|another|different)\b', re.I)
FEATURES = ('constant', 'turn', 'slots', 'legal_addresses', 'explicit_fraction', 'jointly_confirmed_fraction',
            'revision', 'alternatives', 'question', 'top_state_mass', 'state_entropy')


def context(visible, prefix, states, law):
    direct, _ = audit.CAL.archive.witness.terminal_bindings(visible, prefix.turn, only_requests=True)
    explicit = np.ones(len(states), dtype=bool)
    for slot, value in direct.items():
        explicit &= states[:, slot] == value
    feasible = bool(explicit.any())
    if not feasible:
        explicit[:] = True
    shared = prior.confirmed.rule.confirmed_values(audit.evidence.witnesses(visible, prefix.turn))
    confirmed = prior.confirmed.rule.credible_states(states, explicit, shared)
    utterance = visible.turns[prefix.turn].user
    slots = states.shape[1]
    positive = law[law > 0.]
    design = np.asarray([1., np.log1p(prefix.turn)/3., slots/16., len(prefix.anchors)/8., len(direct)/slots,
                         len(shared)/slots, bool(REVISION.search(utterance)), bool(ALTERNATIVES.search(utterance)),
                         '?' in utterance, law.max(), -(positive @ np.log(positive))/max(np.log(len(law)), 1.)])
    assert design.shape == (len(FEATURES),)
    return rule.buckets(explicit, confirmed), design, feasible


def probabilities(visible, prefix, frozen, shape):
    states, raw, features, _ = energy.public(visible, prefix, frozen)
    joint = softmax(np.log(raw)+features@shape)
    independent = energy.independent(joint, states, tuple(map(len, visible.domains)))
    group, x, feasible = context(visible, prefix, states, joint)
    priors = joint, independent
    return states, priors, group, x, feasible


def sample(dialogue, prefix, shape, frozen):
    visible = audit.CAL.shared.previous.masked(dialogue, prefix.turn)
    states, priors, grouped, x, feasible = probabilities(visible, prefix, frozen, shape)
    forecast = [rule.mass(law, grouped).tolist() for law in priors]
    target = dialogue.turns[prefix.turn].reference
    j, = np.flatnonzero((states == target).all(axis=1))
    return {'key': [prefix.cluster, prefix.service, prefix.turn], 'design': x.tolist(),
            'prior': forecast, 'target': int(grouped[j]), 'explicit_feasible': feasible}


def readout(rows):
    prior = np.asarray([r['prior'] for r in rows])
    x = np.asarray([r['design'] for r in rows])
    y = np.asarray([r['target'] for r in rows])
    services = Counter(r['key'][1] for r in rows)
    importance = np.asarray([1./services[r['key'][1]] for r in rows])
    return prior, x, y, importance


def fit(rows):
    prior, x, y, importance = readout(rows)
    return tuple(rule.fit(p, x, y, importance) for p in prior.transpose(1, 0, 2))


def scoring(prior, selected, target):
    expected = np.eye(len(rule.BUCKETS))[target]
    assert prior.shape == selected.shape == expected.shape
    return {'nll': [float(-np.log(p[np.arange(len(target)), target]).mean()) for p in (prior, selected)],
            'brier': [float(np.square(p-expected).sum(axis=1).mean()) for p in (prior, selected)],
            'mean_bucket_probability': [p.mean(axis=0).tolist() for p in (prior, selected)],
            'observed_buckets': np.bincount(target, minlength=len(rule.BUCKETS)).tolist()}


def run(paths):
    reader_state = audit.read(audit.INPUTS['reader_freeze'])
    reader_file = audit.RESULTS/audit.INPUTS['reader']
    assert reader_state['model'] == sha(reader_file)
    reader = joblib.load(reader_file)
    calibration = audit.read(audit.INPUTS['calibration'])
    _, fixed, _, _, inputs, _ = audit.load_run(paths.data)
    frozen = fixed[0]
    dialogues, _, receipt = audit.RANK.read_split(paths.data/'train')
    assert receipt == reader_state['datasets'][0]
    frames = list(audit.CAL.shared.previous.frame_rows(dialogues, reader, calibration))
    component = audit.read(COMPONENT)
    assert len(frames) == component['training_frames'] == reader_state['frames'][0] == 5629
    service = np.asarray([d.service for d, _ in frames])
    partitions = list(GroupKFold(n_splits=4).split(frames, groups=service))
    rows = [None]*len(frames)
    for (fit_idx, test_idx), lock in zip(partitions, component['folds'], strict=True):
        assert sorted(set(service[fit_idx])) == lock['fit'] and sorted(set(service[test_idx])) == lock['held']
        shapes, _, absent = energy.learn([frames[j] for j in fit_idx], frozen)
        assert not absent
        for j in test_idx:
            rows[j] = sample(*frames[j], shapes[1], frozen)
        print('Rebuilt held services', lock['held'], len(test_idx), flush=True)
    assert all(r is not None for r in rows)
    assert len({tuple(r['key']) for r in rows}) == len(rows)
    prior, features, target, _ = readout(rows)
    out_of_fold = np.empty_like(prior)
    for train, hold in partitions:
        beta = fit([rows[j] for j in train])
        for k, matrix in enumerate(beta):
            out_of_fold[hold, k] = rule.posterior(prior[hold, k], features[hold], matrix)
    final = fit(rows)
    summary = {name: scoring(prior[:, k], out_of_fold[:, k], target) for k, name in enumerate(('joint', 'independent'))}
    print('SGD train held-service calibration', summary, flush=True)
    atomic_json(paths.output, {'source': sha(__file__), 'rule': sha(rule.__file__), 'component': sha(audit.RESULTS/COMPONENT),
                              'input_models': inputs, 'dataset': receipt, 'frames': len(rows), 'features': FEATURES,
                              'buckets': rule.BUCKETS, 'partitions': component['folds'], 'stats': summary,
                              'weights': [w.tolist() for w in final], 'records': rows, 'stage': 'training_only'})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
