"""Isolate closed COPY attribution in fixed-address labeled synthetic programs."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from experiments.io import atomic_json, sha


SEED = 729154
CASES = 512
DRAWS = 40000
LABELS = np.asarray(list(product(range(3), repeat=5)))
CODE = 3**np.arange(4,-1,-1)
METHODS = ('closed', 'independent', 'locked')
GROUPS = ('distinct', 'shared')
CONTRASTS = len(GROUPS)*2*2


def make_case(rng, group):
    venue_mass = rng.dirichlet([1.7]*3, size=3)
    link_mass = rng.dirichlet([1.4]*3, size=2)
    mass = venue_mass[np.arange(3), LABELS[:,:3]].prod(axis=1)
    source = LABELS[:,3:]
    mass *= link_mass[np.arange(2), source].prod(axis=1)
    if group == 'shared':
        mass *= source[:,0] == source[:,1]
    else:
        mass *= source[:,0] != source[:,1]
    mass /= mass.sum()
    displayed = LABELS.copy()
    displayed[:,3:] = LABELS[np.arange(len(LABELS))[:,None], source]
    if rng.random() < .5:
        # The atom is copied before this overwrite, so endpoint values survive.
        displayed[:,rng.integers(3)] = rng.integers(3)
    address = int(rng.integers(3))
    return mass, source, displayed, address


def evaluate(mass, source, displayed, address):
    display = displayed @ CODE
    pairs = source @ np.array([3,1])
    initial = np.bincount(pairs, weights=mass, minlength=9).argmax()
    channel = .75*np.eye(3) + .25/3
    scores = np.zeros((len(METHODS),3))
    for observation in range(3):
        weights = mass * channel[LABELS[:,address], observation]
        support = np.zeros((243,9))
        np.add.at(support, (display,pairs), weights)
        state_marginals = np.stack([np.bincount(v, weights=weights, minlength=3) for v in displayed.T])
        source_marginals = np.stack([np.bincount(v, weights=weights, minlength=3) for v in source.T])
        modal = state_marginals.argmax(axis=1) @ CODE
        modal_source = source_marginals.argmax(axis=1)
        utility = (source_marginals[0,:,None]+source_marginals[1,None,:]).ravel()/2

        chosen_state = int(support.sum(axis=1).argmax())
        chosen_source = int(np.where(support[chosen_state]>0., utility, -np.inf).argmax())
        pinned_state = int(np.where(support[:,initial]>0, support.sum(axis=1), -np.inf).argmax())
        predictions = ((chosen_state,chosen_source), (int(modal),3*modal_source[0]+modal_source[1]),
                       (pinned_state,int(initial)))
        for i,(s,pair) in enumerate(predictions):
            exact = weights[display == s].sum()
            links = np.mean(source == (pair//3,pair%3), axis=1)
            invalid = support[s,pair] == 0.
            scores[i] += (exact, weights @ links, weights.sum()*invalid)
    np.testing.assert_allclose(scores[[0,2],2], 0.)
    assert scores[0,0] >= max(scores[1:,0])-1e-12 and scores[1,1] >= max(scores[[0,2],1])-1e-12
    return scores


def run(output):
    atomic_json(output/'copy-controlled-protocol.json', {'source': sha(__file__), 'seed': SEED,
                'cases_per_group': CASES, 'groups': list(GROUPS), 'fixed_reads': 1, 'uniform_replacement': .25,
                'compared_methods': list(METHODS), 'bootstrap_draws': DRAWS, 'family': CONTRASTS}, replace=False)
    rng = np.random.default_rng(SEED)
    indices = np.random.default_rng(SEED+1).integers(CASES, size=(DRAWS, CASES), dtype=np.int16)
    groups = {}
    for group in GROUPS:
        data = 100*np.stack([evaluate(*make_case(rng, group)) for _ in range(CASES)])
        differences = data[:,:1,:2]-data[:,1:,:2]
        differences[abs(differences)<1e-10] = 0.
        names = ('state', 'copy_source', 'invalid_assignment')
        means = {m: dict(zip(names,row,strict=True)) for m,row in zip(METHODS,data.mean(axis=0),strict=True)}
        contrasts = {}
        for i,m in enumerate(METHODS[1:]):
            contrasts[m] = {}
            for j,metric in enumerate(names[:2]):
                values = differences[:,i,j]
                ends = np.quantile(values[indices].mean(axis=1), [.025/CONTRASTS,1-.025/CONTRASTS]).tolist()
                contrasts[m][metric] = {'pp': float(values.mean()), 'ci_pp': ends}
        groups[group] = {'mean_pct': means, 'closed_minus_control': contrasts}
    atomic_json(output/'copy-controlled-scores.json', {'protocol': sha(output/'copy-controlled-protocol.json'),
                'groups': groups}, replace=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
