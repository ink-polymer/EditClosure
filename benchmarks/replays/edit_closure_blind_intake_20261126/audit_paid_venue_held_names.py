"""Measure open-title recovery with one deterministic name fold hidden from the training vocabulary."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import joblib

from benchmarks import edit_closure_paid_venue_confirmation as method
from benchmarks.edit_closure_crosswoz import read_split
from benchmarks.edit_closure_english_updates import ROUTE_PACKAGE
from benchmarks.edit_closure_entities import log_fields, release_values
from benchmarks.edit_closure_open_spans import visible_prefix
from experiments.io import atomic_json, sha


def fold(name):
    return sha256(name.encode()).digest()[0] % 4


def run(data, reference, output):
    vocabulary = joblib.load(ROUTE_PACKAGE)[1][0].venue_names
    frame_receipts = joblib.load(reference)['rows']['train']
    if len(frame_receipts) != 1834 or len({r['key'] for r in frame_receipts}) != 1834:
        raise ValueError('Use the original training roster')
    raw, acts, _ = read_split(data, 'train')
    dialogues = {row['dialogue_id']: row for row in raw}
    catalogs = [method.Candidate.load(None, tuple(frozenset(n for n in names if fold(n) != held)
                                                  for names in vocabulary)).catalog for held in range(4)]
    totals, substitutions = Counter(), Counter()
    for row in frame_receipts:
        key, turn = row['key']
        role, stamp = paid = row['fields'][row['controls']['frozen']]
        dialog = dialogues[key]
        historical = dialog['turns'][stamp]
        actual = dict(log_fields(historical, acts[key][str(stamp)]))[role]
        if actual not in vocabulary[role]:
            continue
        totals['hidden_catalogue_names'] += 1
        catalog = catalogs[fold(actual)]
        prefix = visible_prefix(dialog, turn)
        proof = method.public_confirmations(prefix, (paid,), catalog).get(paid)
        if proof is None or method.clause_names(historical['utterance'], catalog[role]):
            continue
        terminal = release_values(dialog['turns'][turn])[role]
        totals.update({'open_proposals': 1, 'correct_paid_value': proof.name == actual,
                       'target_in_terminal_labels': proof.name in terminal,
                       'would_override_factual_read': proof.intervenes(actual)})
        if proof.name != actual:
            substitutions[actual, proof.name] += 1
    atomic_json(output, {'stage': 'training_with_held_name_folds', 'source': sha(__file__), 'implementation': sha(method.__file__),
                         'roster': sha(reference), 'vocabulary': sha(ROUTE_PACKAGE), 'counts': dict(totals),
                         'substitutions': [{'actual': a, 'proposed': b, 'count': n}
                                           for (a, b), n in sorted(substitutions.items())]})
    print(totals, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'reference', 'output'):
        cli.add_argument('--'+key, required=True, type=Path)
    args = cli.parse_args()
    run(args.data, args.reference, args.output)
