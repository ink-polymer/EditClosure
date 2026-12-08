"""Check the new revision experiment against the fixed one-read development witness."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from experiments.io import atomic_json, sha
from . import sgd_scoped_revisions_replay as experiment


def load(path):
    with gzip.open(path, 'rt') as source:
        return [json.loads(row) for row in source]


def clean_support(rows, mode):
    totals, oracle = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        results = [a[0] for a in row['scores'][mode]]
        best = max(results)
        observed = results[row['choices'][mode]]
        chat = row['key'][0]
        for peer in experiment.PEERS:
            base = results[row['peers'][peer]]
            totals[chat][peer] += observed-base
            oracle[chat][peer] += best-base
    return {p: {'observed_positive': sum(v[p] > 0 for v in totals.values()),
                'observed_negative': sum(v[p] < 0 for v in totals.values()),
                'all_read_oracle_positive': sum(v[p] > 0 for v in oracle.values())}
            for p in experiment.PEERS}


def run(run, output):
    original = experiment.ROOT/'sgd-joint-noise-frontier'/'audit.json'
    source = experiment.ROOT/'sgd-joint-noise-frontier'/'verification.json'
    base = experiment.STUDY.AUDIT.read(original)
    if experiment.STUDY.AUDIT.read(source)['audit'] != sha(original):
        raise ValueError('The joint repair witness has not been independently verified')
    training, results = (experiment.STUDY.AUDIT.read(run/name) for name in ('freeze.json', 'development.json'))
    training_trace, dev_trace = (run/name for name in ('training.jsonl.gz', 'development.jsonl.gz'))
    if (training['source'] != sha(experiment.__file__) or training['policy'] != sha(experiment.policy.__file__)
            or training['trace'] != sha(training_trace) or results['trace'] != sha(dev_trace)
            or results['freeze'] != sha(run/'freeze.json')):
        raise ValueError('The revision frozen sources or their traces changed')
    train, dev = load(training_trace), load(dev_trace)
    native = {tuple(r['key']): r for r in base['records']}
    if len(train) != 5629 or len(dev) != 758 or set(native) != {tuple(r['key']) for r in dev}:
        raise ValueError('The fixed training or development roster changed')
    peer_mode = 'with_receipts'
    checked = []
    witness = base['result']['reader_or_surface_one_write']['nonnegative_dialogues']['witness']
    by_key = {tuple(r['key']): r for r in dev}
    for entry in witness['edited_choices']:
        if not entry['ideal_repair']:
            continue
        row = by_key[tuple(entry['key'])]
        address = row['history'].index(entry['read'])
        if row['history'] != [a['read'] for a in native[tuple(row['key'])]['addresses']]:
            raise ValueError('The scored candidate and repair witness disagree on legal reads')
        checked.append({'key': entry['key'], 'witness_read': entry['read'],
                        'previous_at_witness': row['scores'][experiment.ROUTED_SHARED][address][0],
                        'revised_at_witness': row['scores'][peer_mode][address][0],
                        'revised_at_selected': row['scores'][peer_mode][row['choices'][peer_mode]][0]})
    unseen = [r for r in dev if not native[tuple(r['key'])]['seen']]
    if len(unseen) != 345 or len(checked) != 12:
        raise ValueError('The fixed unseen service repair roster changed')
    supports = {m: clean_support(unseen, m) for m in (experiment.ROUTED_SHARED, peer_mode)}
    info = {s: {'witnessed_addresses': sum(len(r['receipts']) for r in rows),
                'correct_witnesses': sum(c['correct'] for r in rows for c in r['receipts']),
                'receipt_dependent_switches': sum(r['choices']['without_receipts'] != r['choices'][peer_mode] for r in rows)}
            for s, rows in (('training', train), ('development', dev))}
    atomic_json(output, {'source': sha(__file__), 'train': sha(training_trace), 'development': sha(dev_trace),
                         'witness': sha(original), 'read_budget': 1, 'coverage': checked, 'clean_support': supports,
                         'receipts': info})
    print('coverage', {k: sum(r[k] for r in checked)
                       for k in ('previous_at_witness', 'revised_at_witness', 'revised_at_selected')}, supports, info, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.run, args.output)
