"""Independently verify the bank-role scores and decompose the residual on training only."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import gzip
import json
from math import isclose
from pathlib import Path

from experiments.io import atomic_json, sha
from . import sgd_bank_account_roles_replay as run


NOISE = {'clean': Fraction(0), 'iid10': Fraction(1, 10), 'iid25': Fraction(1, 4),
         'iid40': Fraction(2, 5), 'burst25': Fraction(1, 4), 'shift25': Fraction(1, 4)}


def records(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def score(payoff, channel):
    fact, uniform, shifted, width = payoff
    rate = NOISE[channel]
    return (1-rate)*fact + rate*(shifted if channel == 'shift25' else Fraction(uniform, width))


def check_ledger(path, parents, scores):
    rows = records(path)
    keys = {tuple(row['key']) for row in rows}
    if len(rows) != len(keys) or keys != {k for k in parents if k[1].startswith('Banks_')}:
        raise ValueError('The bank frames did not match the frozen roster')
    for row in rows:
        parent = parents[tuple(row['key'])]
        if (row['history'], row['fold'], row['incumbent'], row['prior']) != (
                parent['history'], parent['fold'], parent['picks']['chosen'], parent['payoffs'][run.FROZEN]):
            raise ValueError('A frozen read address or expected payoff changed')
        for mode in run.MODES:
            q, payoffs = row['pick'][mode], row['payoffs'][mode]
            if not 0 <= q < len(row['history']) or len(payoffs) != len(row['history']):
                raise ValueError('A bank candidate exceeded the one-read menu')
            if not row['claims'] and (payoffs != row['prior'] or q != row['incumbent']):
                raise ValueError('A frame changed without a public account claim')
    for mode in run.MODES:
        for channel in NOISE:
            delta = sum(score(r['payoffs'][mode][r['pick'][mode]], channel) -
                        score(r['prior'][r['incumbent']], channel) for r in rows)
            if not isclose(float(100*delta/len(rows)), scores[mode]['gain_pp'][channel], abs_tol=1e-12):
                raise ValueError('A paired delta did not reproduce with exact arithmetic')
    return rows


def residual(data, rows, parents):
    frontier = run.parent.replay.checked_frontier('training')
    masks = {}
    for file in sorted((data/'train').glob('dialogues_*.json')):
        for d in json.loads(file.read_text()):
            if 'Banks_1' in d['services']:
                masks[d['dialogue_id']] = [f['state'] for turn in d['turns'] if turn['speaker'] == 'USER'
                                           for f in turn['frames'] if f['service'] == 'Banks_1']
    counts = {'correct_other_address': Counter(), 'no_correct_address': Counter()}
    mentions = 0
    for r in rows:
        key = tuple(r['key'])
        old = frontier[key]
        if (r['prior'][r['incumbent']][0] or
                'recipient_account_type' not in old['tables'][old['picks']['chosen']]['missing_slots']):
            continue
        if (r['history'] != old['menu'] or r['incumbent'] != old['picks']['chosen']
                or any(q == r['incumbent'] for q, _, _ in parents[key]['edits'][run.FROZEN])):
            raise ValueError('The residual audit used a different route or address menu')
        state = masks[key[0]][key[2]]
        bucket = 'correct_other_address' if any(v[0] for v in r['prior']) else 'no_correct_address'
        value = 'retained' if state['slot_values'].get('recipient_account_type') else 'empty'
        counts[bucket][f'{state["active_intent"]}/{value}'] += 1
        mentions += any(slot == 1 for slot, _ in r['claims'])
    return {'recipient_slot_claims': mentions, 'by_address_reachability': counts,
            'frames': sum(sum(c.values()) for c in counts.values()), 'source_split': 'train'}


def verify(data, output):
    lock, development, parent = (run.FLIGHT.READ(p) for p in (
        output/'freeze.json', output/'development.json', run.SOURCE/'development.json'))
    if (lock['read_budget'] != 1 or lock['source'] != sha(run.__file__) or lock['policy'] != sha(run.roles.__file__)
            or lock['parent'] != parent['freeze'] or development['freeze'] != sha(output/'freeze.json')
            or lock['training'] != sha(output/'training.jsonl.gz') or development['trace'] != sha(output/'development.jsonl.gz')):
        raise ValueError('A bank-role source or ledger no longer matches its fingerprint')
    train_parent = run.load_archive('training', parent)
    train = check_ledger(output/'training.jsonl.gz', train_parent, lock['scores'])
    dev = check_ledger(output/'development.jsonl.gz', run.load_archive('development', parent), development['scores'])
    claims = sum(bool(r['claims']) for r in dev)
    if claims or not lock['selected'] or lock['selected'] != development['selected_by_training']:
        raise ValueError('The reported no-coverage diagnosis or training selection changed')
    for by_channel in development['comparisons'].values():
        for result in by_channel.values():
            anchor = result['comparisons'][run.FROZEN]
            if anchor['win_tie_loss'] != [0, len(dev), 0] or anchor['delta_pp'] or anchor['ci_pp'] != [0., 0.]:
                raise ValueError('The exact development tie against the frozen decoder changed')
    atomic_json(output/'verification.json', {'source': sha(__file__), 'development': sha(output/'development.json'),
                'train_frames': len(train), 'development_frames': len(dev), 'development_claim_frames': claims,
                'exact_delta_checks': 2*len(run.MODES)*len(NOISE), 'read_budget': 1,
                'recipient_residual': residual(data, train, train_parent)})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    verify(**vars(parser.parse_args()))
