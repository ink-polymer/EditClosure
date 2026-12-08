"""Evaluate temporally scoped historical and terminal witnesses at one fixed read address."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_witness_replay as previous
from . import edit_closure_sgd_log_witness as witness


decode, rank, shared = previous.candidate, previous.rank, previous.shared
HISTORY = ('original_witness', *witness.MODES)
METHODS = (*HISTORY, 'current_numeric', 'current_roles', 'current_prior_protected', 'combined', 'request_numeric', 'original_ec2')
INPUTS = ('energy', 'joint', 'unary', 'reader', 'reader_freeze', 'calibration', 'decoder', 'baseline')


def frame(dialogue, prefix, old, recorded, frozen, shape, coefficients):
    key = prefix.cluster, prefix.service, prefix.turn
    history = [[i, t] for i, (t, *_) in prefix.anchors]
    address = old['address']
    paid, stamp = history[address]
    if history != old['history'] or stamp > prefix.turn or recorded['addresses'][previous.ARM] != address:
        raise ValueError('Expected the untouched EC² read receipt')
    visible = shared.previous.masked(dialogue, prefix.turn)
    # The archived read selector and shape model stay fixed for every decoder arm.
    menu = tuple(decode.branches(visible, prefix, frozen, shape))[address]
    proposals, responsibility = decode.select(menu, coefficients)
    if menu.witnessed.tolist() != old['witnessed']:
        raise ValueError('The frozen historical evidence was not reproduced')
    masks = (menu.witnessed, *witness.historical_masks(visible, paid, stamp, prefix.turn))
    historical = [np.where(mask, proposals[:, 1], proposals[:, 4]) for mask in masks]
    numeric, scoped = witness.terminal_bindings(visible, prefix.turn)
    requested, _ = witness.terminal_bindings(visible, prefix.turn, only_requests=True)
    weight = np.where(menu.witnessed, 1., responsibility[:, 2])
    reweighted = np.where(masks[-1], 1., responsibility[:, 2])
    alternatives = (witness.enforce(menu, historical[0], weight, numeric),
                    witness.enforce(menu, historical[0], weight, scoped),
                    witness.enforce(menu, historical[0], weight, scoped, require_prior=True),
                    witness.enforce(menu, historical[-1], reweighted, scoped),
                    witness.enforce(menu, historical[0], weight, requested), proposals[:, 0])
    plans = np.column_stack((*historical, *alternatives))
    # Load the realized read and state only after computing each response's decision.
    reference, observations = rank.factual(dialogue, prefix)
    observed = observations[address]-2
    target = np.asarray(reference)
    values = menu.states[plans]
    exact = np.all(values == target, axis=2)
    _, mass = decode.label_components(len(exact), observed)
    scores = mass @ exact
    clean = exact[observed].astype(int)
    if observed != old['observed']:
        raise ValueError('The original clean read observation changed')
    np.testing.assert_allclose(scores[[0, -1]], (recorded['score'][previous.ARM], old['score'][0]), atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(clean[[0, -1]], (recorded['clean'][previous.ARM], old['clean'][0]))
    changes = values != values[:, :1]
    return {'key': key, 'read_field': address, 'history': history, 'observed': observed, 'target': reference,
            'scores': scores.tolist(), 'clean': clean.tolist(), 'exact': exact.astype(int).tolist(),
            'plans': values.tolist(), 'masks': [m.tolist() for m in masks], 'numeric': numeric, 'scoped': scoped, 'requested': requested,
            'changed_values': (mass @ changes.any(axis=2)).tolist(),
            'changed_unpaid': (mass @ changes[:, :, np.arange(len(reference)) != paid].any(axis=2)).tolist()}


def run(paths):
    e, j, u, fit, baseline, frozen_reader, cal = map(rank.load, (paths.energy, paths.joint, paths.unary,
        paths.decoder, paths.baseline, paths.reader_freeze, paths.calibration))
    identity = {n: sha(getattr(paths, n)) for n in INPUTS}
    receipt = paths.baseline.with_name('freeze.json')
    lock = rank.load(receipt)
    if (fit['source'] != sha(decode.__file__) or e['source'] != sha(previous.energy.__file__)
            or baseline['freeze'] != sha(receipt) or lock['source'] != sha(previous.__file__)
            or lock['inputs']['development'] != identity['decoder'] or frozen_reader['model'] != identity['reader']
            or any(lock['inputs'][n] != identity[n] for n in INPUTS if n not in ('decoder', 'baseline'))):
        raise ValueError('The closed state support, frozen response classifier, or prior selection changed')
    reader = joblib.load(paths.reader)
    d, _, split = rank.read_split(paths.data/'dev')
    if split != frozen_reader['datasets'][1]:
        raise ValueError('The development data release changed')
    fixed = (np.asarray(u['fit']['weights']), [tuple(x) for x in j['named_pairs']],
             {k: np.asarray(x['weights']) for k, x in j['fit']['uncertain'].items()})
    shape, coefficients = np.asarray(e['fit'][1]['weights']), tuple(map(np.asarray, fit['weights']))
    earlier = {tuple(r['key']): r for r in fit['records']}
    archived = {tuple(r['key']): r for r in baseline['records']}
    rows = []
    for dialogue, prefix in shared.previous.frame_rows(d, reader, cal):
        k = prefix.cluster, prefix.service, prefix.turn
        rows.append(frame(dialogue, prefix, earlier.pop(k), archived.pop(k), fixed, shape, coefficients))
    if earlier or archived or len(rows) != 758:
        raise ValueError('The original frame roster changed')
    score = np.asarray([r['scores'] for r in rows])
    print('Development', dict(zip(METHODS, (100.*score.mean(axis=0)).tolist(), strict=True)), flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'implementation': sha(witness.__file__),
                'inputs': identity, 'methods': METHODS, 'seen_services': e['reader_training_services'],
                'rate': decode.RATE, 'records': rows}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', *INPUTS, 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
