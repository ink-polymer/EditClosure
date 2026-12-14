"""Rebuild every one-read response on SGD frames with a missing terminal state."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import re

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_fresh_sgd_replay as native
from experiments.io import atomic_json, sha
from . import latest_one_read_ceiling as ceiling


study = ceiling.sgd


def visible_mentions(visible, value):
    if value in ('', 'dontcare', 'none', 'null'):
        return []
    words = re.findall(r'\w+', value.casefold())
    if not words:
        return []
    pattern = re.compile(r'\b' + r'\W+'.join(map(re.escape, words)) + r'\b')
    return [(i, speaker) for i, turn in enumerate(visible.turns)
            for speaker in ('user', 'system') if pattern.search(getattr(turn, speaker).casefold())]


def legal_tables(visible, prefix, fixed, runtime, history):
    """Inspect each legal address via the same conditional response decoder as the peers."""
    methods = native.updates.PEER_READS
    for start in range(0, len(history), len(methods)):
        indices = list(range(start, min(start + len(methods), len(history))))
        assigned = dict(zip(methods, [*indices, *[indices[-1]]*(len(methods)-len(indices))], strict=True))
        variants = native.updates.response_states(visible, prefix, fixed, runtime, assigned)
        for q, name in zip(indices, native.updates.PEERS):
            key, states = variants[name]
            if key != history[q]:
                raise ValueError('A counterfactual decoder changed its assigned address')
            yield q, states


def audit(data):
    mode = native.updates.BOOKING_QUANTITY_MODE
    protocol = gate.pinned_protocol(sgd_candidate=mode)
    runtime = protocol['sgd_prediction']['quantity_revision']
    selected = runtime[mode]['selected']
    ledger = ceiling.SGD/'development.jsonl.gz'
    frozen = ceiling.SGD/'freeze.json'
    summary = study.AUDIT.read(ceiling.SGD/'summary.json')
    if sha(ledger) != summary['development'] or sha(frozen) != runtime[mode]['freeze']:
        raise ValueError('Expected the original booking quantity responses')
    rows = study.SCOPE.parent.load(ledger)
    missing = {key: r for key, r in study.ORIG.indexed(rows).items() if r['unreachable'][selected]}
    seen_services = set(study.AUDIT.read(study.AUDIT.INPUTS['calibrated'])['seen_services'])
    stream, fixed, *_ = study.AUDIT.load_run(data)
    checked, results = set(), []
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        if key not in missing:
            continue
        row = missing.pop(key)
        visible = study.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        history = row['history']
        tables = list(legal_tables(visible, prefix, fixed, runtime, history))
        target, factual = study.AUDIT.RANK.factual(dialogue, prefix)
        selected_clean = None
        all_rows, clean_rows = [], []
        dims = tuple(map(len, dialogue.domains))
        truth = np.ravel_multi_index(target, dims)
        for q, states in tables:
            clean = states[factual[q]-2]
            scored = study.ORIG.score(np.ravel_multi_index(states.T, dims), truth, factual[q]-2)
            if scored != row['scores'][selected][q] or any(scored):
                raise ValueError(f'The native terminal omission did not reproduce at {key}/{q}')
            clean_rows.append(clean)
            all_rows.extend(states)
            if q == row['chosen']:
                selected_clean = clean
            checked.add((key, q))
        clean_rows, all_rows = np.asarray(clean_rows), np.asarray(all_rows)
        if selected_clean is None or len(tables) != len(history):
            raise ValueError(f'The legal one-read menu was incomplete at {key}')
        unavoidable = (all_rows != target).all(axis=0)
        clean_wrong = selected_clean != target
        slots = [{'slot': name, 'expected': domain[target[i]], 'selected': domain[selected_clean[i]],
                   'absent_from_all_responses': bool(unavoidable[i]),
                   'visible_mentions': visible_mentions(visible, domain[target[i]])}
                 for i, (name, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True))
                 if clean_wrong[i]]
        results.append({'key': key, 'seen_service': key[1] in seen_services, 'read': history[row['chosen']],
                        'best_clean_distance': int((clean_rows != target).sum(axis=1).min()),
                        'best_any_response_distance': int((all_rows != target).sum(axis=1).min()),
                        'slots': slots})
    if missing or len(results) != 34:
        raise ValueError('The original development omission roster changed')
    output = {}
    for scope, subset in (
        ('all', results),
        ('unseen', [r for r in results if not r['seen_service']]),
    ):
        slots = [s for r in subset for s in r['slots']]
        absent = [s for s in slots if s['absent_from_all_responses']]
        output[scope] = {
            'frames': len(subset), 'dialogues': len({r['key'][0] for r in subset}),
            'best_clean_distance_counts': dict(Counter(r['best_clean_distance'] for r in subset)),
            'best_any_response_distance_counts': dict(Counter(r['best_any_response_distance'] for r in subset)),
            'wrong_selected_slots': dict(Counter(s['slot'] for s in slots)),
            'absent_slots': dict(Counter(s['slot'] for s in absent)),
            'absent_slot_surface_mentions': dict(Counter(s['slot'] for s in absent if s['visible_mentions'])),
        }
    return {'stage': 'sgd_historical_development_missing_terminal', 'source': sha(__file__), 'archive': sha(ledger),
            'freeze': sha(frozen), 'read_budget': 1, 'tables_verified': len(checked), 'views': output,
            'records': results}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.data)
    atomic_json(args.output, report)
    print(report['views'])
