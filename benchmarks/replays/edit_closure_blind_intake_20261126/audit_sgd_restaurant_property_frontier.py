"""Rebuild the latest SGD decoder at every legal read on the old development roster."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.io import atomic_json, sha
from .sgd_missing_state_witnesses import visible_mentions
from . import verify_sgd_restaurant_property as frozen


PEERS = frozen.native.updates.PEERS
EPS = 1e-12
SCENARIOS = tuple(frozen.gate.sgd_noise.SCENARIOS)


def exact_positive_floor(dialogues, family):
    return next(k for k in range(1, dialogues+1) if (dialogues-k)**dialogues * 40*family <= dialogues**dialogues)


def summarize(rows, family):
    n = len({r['key'][0] for r in rows})
    outcomes = {}
    for scenario in SCENARIOS:
        candidate = np.asarray([r['conditions'][scenario]['candidate'] for r in rows])
        outcomes[scenario] = {'candidate_pct': 100.*float(candidate.mean())}
        for regime in ('oracle', 'clean_safe_oracle', 'all_conditions_safe_oracle'):
            best = np.asarray([r['conditions'][scenario][regime] for r in rows])
            effects = {'candidate': candidate, **{m: [r['conditions'][scenario][m] for r in rows] for m in PEERS}}
            summary = {'pct': 100.*float(best.mean()), 'contrasts': {}}
            for method, estimate in effects.items():
                difference = best - estimate
                totals = Counter()
                for row, delta in zip(rows, difference, strict=True):
                    totals[row['key'][0]] += float(delta)
                positive = sum(v > EPS for v in totals.values())
                summary['contrasts'][method] = {'delta_pp': 100.*float(difference.mean()),
                    'positive_frames': int((difference > EPS).sum()), 'positive_dialogues': positive,
                    'negative_dialogues': sum(v < -EPS for v in totals.values()),
                    'zero_tail_lower_bound': ((n-positive)/n)**n}
            outcomes[scenario][regime] = summary
    wrong = [r for r in rows if not r['conditions']['clean']['candidate']]
    return {'dialogues': n, 'frames': len(rows), 'minimum_positive_dialogues_for_signed_interval':
            exact_positive_floor(n, family), 'conditions': outcomes, 'clean_error_frames': len(wrong),
            'best_clean_wrong_slot_counts': dict(Counter(r['best_clean_distance'] for r in wrong)),
            'clean_errors_by_service': dict(Counter(r['key'][1] for r in wrong).most_common()),
            'unreachable_with_any_response': sum(not r['any_response_hits'] for r in wrong),
            'clean_error_dialogues_by_service': dict(sorted(Counter(s for _, s in {tuple(r['key'][:2]) for r in wrong}).items())),
            'missing_slot_values': dict(Counter(s['slot'] for r in wrong for s in r['absent_slots']).most_common()),
            'missing_slot_values_with_public_mention': dict(Counter(s['slot'] for r in wrong
                for s in r['absent_slots'] if s['mentions']).most_common())}


def compare_frame(dialogue, prefix, fixed, runtime, row, prior):
    study = frozen.study
    key, history, chosen = tuple(row['key']), row['history'], row['address']
    if history != prior['history'] or row['old_address'] != prior['chosen']:
        raise ValueError(f'Archived one-read menus differ at {key}')
    visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
    tables = list(frozen.legal_tables(visible, prefix, fixed, runtime, history))
    if [q for q, _ in tables] != list(range(len(history))):
        raise ValueError(f'Incomplete legal read menu at {key}')
    target, observed = study.AUDIT.RANK.factual(dialogue, prefix)
    target = np.asarray(target)
    dims = tuple(map(len, dialogue.domains))
    encoded = np.ravel_multi_index(target, dims)
    payoffs = np.asarray([study.ORIG.score(np.ravel_multi_index(t.T, dims), encoded, observed[q]-2)
                          for q, t in tables])
    methods = {'candidate': chosen, frozen.combined.FIXED_READ: row['old_address'],
               **{m: prior['peers'][m] for m in PEERS}}
    for name, q in methods.items():
        if payoffs[q].tolist() != row['expectations'][name]:
            raise ValueError(f'Frozen SGD scores did not reproduce at {key}/{name}')
    matrix = np.stack([study.ORIG.expect(payoffs, scenario) for scenario in SCENARIOS], axis=1)
    clean = SCENARIOS.index('clean')
    clean_safe = matrix[:, clean] >= matrix[chosen, clean]-EPS
    all_safe = (matrix >= matrix[chosen]-EPS).all(axis=1)
    conditions = {scenario: {**{name: float(matrix[q, index]) for name, q in methods.items()},
                  'oracle': float(matrix[:, index].max()),
                  'clean_safe_oracle': float(matrix[clean_safe, index].max()),
                  'all_conditions_safe_oracle': float(matrix[all_safe, index].max())}
                  for index, scenario in enumerate(SCENARIOS)}
    clean_vectors = np.asarray([t[observed[q]-2] for q, t in tables])
    absent = (np.vstack([t for _, t in tables]) != target).all(axis=0)
    return {'key': key, 'history': history, 'chosen_index': chosen,
            'matched_indices': methods, 'scores_by_address': dict(zip(SCENARIOS, matrix.T.tolist(), strict=True)),
            'conditions': conditions, 'best_clean_distance': int((clean_vectors != target).sum(axis=1).min()),
            'any_response_hits': bool((payoffs[:, 1] > 0).any()),
            'absent_slots': [{'slot': name, 'mentions': visible_mentions(visible, domain[value])}
                             for name, domain, value, missing in zip(dialogue.slots, dialogue.domains,
                                                                     target, absent, strict=True) if missing]}


def run(data, output):
    study = frozen.study
    protocol = frozen.gate.pinned_protocol(sgd_candidate=frozen.combined.MODE)
    runtime = protocol['sgd_prediction']['quantity_revision']
    folder = Path(frozen.__file__).with_name('sgd-restaurant-property')
    ledger, parent = folder/'development.jsonl.gz', study.ROOT/'development.jsonl.gz'
    score_path = folder/'summary.json'
    manifest = study.AUDIT.read(score_path)
    earlier = study.AUDIT.read(study.ROOT/'summary.json')
    # The historical replay wrapper predates later opt-in policies. Pin its
    # model assets and every inherited recipe, then verify its scores below.
    archived_runtime = manifest['runtime']
    current = protocol['sgd_prediction']
    if (sha(ledger) != manifest['development_trace'] or sha(parent) != earlier['development']
            or archived_runtime['inputs'] != current['inputs'] or archived_runtime['sources'] != current['sources']
            or {k: v for k, v in archived_runtime['quantity_revision'].items() if k != 'implementation'}
               != {k: v for k, v in runtime.items() if k != 'implementation'}
            or earlier['freeze'] != runtime[frozen.native.updates.BOOKING_QUANTITY_MODE]['freeze']):
        raise ValueError('The original SGD development ledgers changed')
    latest, prior = [study.ORIG.indexed(study.SCOPE.parent.load(path)) for path in (ledger, parent)]
    if latest.keys() != prior.keys() or len(latest) != 758:
        raise ValueError('The historical development roster changed')
    _, fixed, cuts, *_ = study.AUDIT.load_run(data)
    rows = []
    for dialogue, prefix in frozen.streams(data, False):
        key = (prefix.cluster, prefix.service, prefix.turn)
        rows.append(compare_frame(dialogue, prefix, fixed, runtime, latest.pop(key), prior.pop(key)))
    if latest or prior:
        raise ValueError('Incomplete historical development replay')
    seen = set(cuts['seen_services'])
    subsets = {'all': rows, 'unseen_service': [r for r in rows if r['key'][1] not in seen]}
    family = manifest['family']
    views = {name: summarize(records, family) for name, records in subsets.items()}
    atomic_json(output, {'stage': 'sgd_restaurant_property_development_one_read_frontier', 'source': sha(__file__),
                         'decoder': runtime[frozen.combined.MODE], 'archive_summary': sha(score_path),
                         'archive_ledger': sha(ledger), 'read_budget': 1, 'family': family,
                         'legal_addresses': sum(len(r['history']) for r in rows), 'views': views, 'frames': rows})
    for name, view in views.items():
        print(name, view['frames'], 'frames', 'clean candidate', view['conditions']['clean']['candidate_pct'],
              'clean oracle', view['conditions']['clean']['oracle']['pct'], flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
