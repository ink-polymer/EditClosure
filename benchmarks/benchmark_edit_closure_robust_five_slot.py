"""Cross-fit a one-read selector against the strongest frozen five-slot policy."""

import argparse
from functools import partial
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_read_value as old
from .benchmark_edit_closure_read_value import FieldReceipts
from .edit_closure_robust_switch import StateRead, calibrate, forecasts, selected


BASELINES = ('frozen', 'mi', 'ec2', 'analytic', 'learned')


def to_state(receipt, previous):
    scores = previous['learner'].predict(old.aligned(receipt, receipt.controls['mi']))
    _, margin, scope = previous['setting']
    anchors = {m: receipt.controls[m] for m in BASELINES[:-1]}
    anchors['learned'] = old.choice(receipt, scores, margin, scope)
    return StateRead(receipt.key[0].split(':',1)[1], receipt.section, receipt.inputs, old.primary_value(receipt),
                     old.source_value(receipt), anchors, 'frozen')


def provenance(paths):
    return {'read_value': old.freeze_identity(paths), 'old_policy': sha(paths.old_policy), 'train': sha(paths.train),
            'implementation': {name: sha(Path(__file__).with_name(name)) for name in
                               ('benchmark_edit_closure_robust_five_slot.py','edit_closure_robust_switch.py')}}


def confirm(samples, fitted, previous):
    states = [to_state(r, previous) for r in samples]
    predictions = forecasts(states, fitted['models'])
    records = {}
    for receipt, state, guess in zip(samples, states, predictions, strict=True):
        choice = selected(state, guess, fitted['winner']['setting'])
        records.setdefault(receipt.stratum, []).append({'dialogue': receipt.key[0], 'turn': receipt.key[1],
            'methods': {'replan': receipt.reads[choice], **{m: receipt.reads[q] for m,q in state.controls.items()}},
            'endpoints': receipt.endpoints, 'reference': [sorted(s) for s in receipt.reference],
            'sources': receipt.sources})
    for name, rows in records.items():
        print(name, len(rows), {m: float(np.mean([r['methods'][m]['exact'] for r in rows]))
                              for m in ('replan', *BASELINES)}, flush=True)
    return records


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('develop','confirm'))
    names = ('data', 'past', 'weights', 'features', 'cache', 'reader', 'artifact', 'prior', 'spans', 'open_model',
             'guard', 'train', 'model', 'old_policy', 'output')
    for name in names:
        cli.add_argument('--'+name.replace('_','-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() or (args.stage == 'develop' and args.model.exists()):
        cli.error('Use new artifact paths')
    info = provenance(args)
    previous = joblib.load(args.old_policy)
    if previous['integrity'] != info['read_value'] or previous['train'] != info['train']:
        raise ValueError('Existing read policy and paired training records differ')
    if args.stage == 'develop':
        convert = partial(to_state, previous=previous)
        model, scores = calibrate(list(map(convert, joblib.load(args.train))), list(map(convert, old.collect(args, 'val'))))
        joblib.dump({**model, 'provenance': info}, args.model)
        atomic_json(args.output, {'winner': model['winner'], 'sweep': scores, 'model': sha(args.model), **info})
    else:
        model = joblib.load(args.model)
        if model['provenance'] != info:
            raise ValueError('The benchmark requires the development-frozen configuration')
        ledger = confirm(list(old.collect(args,'test',emit_clean=True)), model, previous)
        atomic_json(args.output, {'records': ledger, 'model': sha(args.model), **info})
