"""Replay unread count provenance on the archived SGD train/development split."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_unread_provenance as provenance
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_quantity_scope_20261127 import replay as scope
from experiments.io import atomic_json, sha


ORIG, AUDIT = scope.parent.ORIG, scope.parent.AUDIT
ROOT = Path(scope.__file__).parent/'run'
BASE = 'scoped_quantity'
MODES = (BASE, *provenance.MODES)


def dialogue_signatures(dialogues):
    def canonical(text):
        return ' '.join(text.casefold().split())

    return {sha256(json.dumps([(canonical(t.system), canonical(t.user)) for t in d.turns],
                              ensure_ascii=False).encode()).hexdigest() for d in dialogues}


def replay(data, part, lock, summary):
    case, _, (_, prior, composed) = scope.read_input(part)
    dialogues, _, release = AUDIT.RANK.read_split(data/case)
    split = AUDIT.read(AUDIT.INPUTS['reader_freeze'])
    if release != split['datasets'][0 if part == 'training' else 1]:
        raise ValueError(f'The raw {part} release changed')
    path = ROOT/f'{part}.jsonl.gz'
    if sha(path) != (lock['training_sha256'] if part == 'training' else summary['development_sha256']):
        raise ValueError(f'The scoped {part} artifact changed')
    raw = {(d.cluster, d.service): d for d in dialogues}
    rows = []
    for row in scope.parent.load(path):
        key = tuple(row['key'])
        turn = key[2]
        d = raw[key[:2]]
        visible = ORIG.SCAN.shared.masked(d, turn)
        packet, original = prior.pop(key), composed.pop(key)
        history = row['history']
        if history != packet['history'] or history != original['history']:
            raise ValueError(f'The visible read menu changed at {key}')
        protected = ORIG.previous.cue(original, 'carrier') | ORIG.previous.cue(original, 'preference')
        proposed = provenance.proposals(visible, turn, history)
        if any(proposed.values()):
            blank = replace(d, turns=tuple(replace(s, reference=(), earlier_call=dict.fromkeys(s.earlier_call))
                                           for s in d.turns))
            if proposed != provenance.proposals(ORIG.SCAN.shared.masked(blank, turn), turn, history):
                raise ValueError(f'A count proposal depended on a private value at {key}')
        dims = tuple(map(len, d.domains))
        states = state_grid(dims)
        tables = {m: [] for m in MODES}
        for q, (slot, stamp) in enumerate(history):
            initial = np.asarray(packet['decoded'][str(q)][scope.parent.ANCHOR])
            frozen = np.asarray(row['tables'][q][lock['selected']])
            if not 0 <= stamp <= turn or len(frozen) != len(d.domains[slot])-2:
                raise ValueError(f'The legal response alphabet changed at {key}')
            tables[BASE].append(frozen)
            for m, rules in proposed.items():
                arr = scope.scope.responses(initial, frozen, states, slot, protected, rules)
                delta = states[arr] != states[initial]
                if delta[:, slot].any() or (delta.sum(axis=1) > 1).any():
                    raise ValueError(f'A branch overwrote its paid slot or added multiple unread writes at {key}')
                tables[m].append(arr)

        # Scoring data is accessed only after all legal response tables are fixed.
        target = int(np.ravel_multi_index(d.turns[turn].reference, dims))
        reads = [d.domains[slot].index(d.turns[stamp].earlier_call[d.slots[slot]])-2 for slot, stamp in history]
        if target != row['label'] or reads != row['reads']:
            raise ValueError(f'The label or factual reading changed at {key}')
        scores = {m: [ORIG.score(t, target, y) for t, y in zip(arms, reads, strict=True)] for m, arms in tables.items()}
        if scores[BASE] != row['scores'][lock['selected']]:
            raise ValueError(f'The frozen scope comparator changed at {key}')
        gaps = {m: int(np.count_nonzero(states[np.concatenate(arms)] != states[target], axis=1).min())
                for m, arms in tables.items()}
        rows.append({'key': row['key'], 'scores': scores, 'anchor': row['anchors'][lock['route']],
                     'peers': {peer: row['anchors'][peer] for peer in ORIG.PEERS if peer in row['anchors']},
                     'changed_cells': {m: sum(int(np.count_nonzero(a != b))
                                              for a, b in zip(arms, tables[BASE], strict=True))
                                       for m, arms in tables.items() if m != BASE},
                     'candidate_gap': gaps})
    if prior or composed:
        raise ValueError(f'Some frozen frames were omitted in {part}')
    return rows, {'table_sha256': sha(path), 'dataset': release}, dialogue_signatures(dialogues)


def values(rows, method, scenario, peer=None):
    scores = np.asarray([r['scores'][method][r['anchor'] if peer is None else r['peers'][peer]] for r in rows])
    return ORIG.expect(scores, scenario)


def effects(rows, method):
    clean = values(rows, method, 'clean') - values(rows, BASE, 'clean')
    iid = values(rows, method, 'iid25') - values(rows, BASE, 'iid25')
    misses = Counter(r['candidate_gap'][method] for r in rows)
    ceilings = [max(ORIG.expect(np.asarray(s), 'iid25') for s in r['scores'][method]) for r in rows]
    return {'frames': len(rows), 'clean_accuracy_pct': float(100*values(rows, method, 'clean').mean()),
            'iid25_accuracy_pct': float(100*values(rows, method, 'iid25').mean()),
            'clean_repairs': int((clean > 0).sum()), 'clean_regressions': int((clean < 0).sum()),
            'iid25_gain_pp': float(100*iid.mean()), 'min_missing_state_slot_edits': dict(sorted(misses.items())),
            'iid25_true_label_routing_oracle_pp': float(100*(np.mean(ceilings)-values(rows, method, 'iid25').mean())),
            'response_cells_changed': sum(r['changed_cells'].get(method, 0) for r in rows)}


def compare(rows, family):
    keys, columns = [], []
    for method in MODES:
        for scenario in scope.SCENARIOS:
            y = values(rows, method, scenario)
            if method != BASE:
                keys.append((method, scenario, BASE))
                columns.append(y-values(rows, BASE, scenario))
            for peer in ORIG.PEERS:
                keys.append((method, scenario, peer))
                columns.append(y-values(rows, method, scenario, peer))
    contrast = np.column_stack(columns)
    contrast[np.abs(contrast) < scope.EPS] = 0
    intervals, units = AUDIT.REPLAY.archive.intervals(rows, contrast, family)
    return {'dialogues': units, 'effects': {m: effects(rows, m) for m in MODES},
            'paired_pp': {'/'.join(k): v.tolist() for k, v in zip(keys, intervals, strict=True)}}


def run(data, output):
    output.mkdir()
    freeze_path = ROOT/'freeze.json'
    lock, summary = AUDIT.read(freeze_path), AUDIT.read(ROOT/'summary.json')
    if (sha(freeze_path), lock['selected'], lock['route']) != (summary['freeze'], 'default_one', 'explicit_default_scope'):
        raise ValueError('The parent rule or route was not the locked scoped quantity candidate')
    training, train_inputs, train_signatures = replay(data, 'training', lock, summary)
    split = AUDIT.read(AUDIT.INPUTS['calibrated'])
    full = {m: effects(training, m) for m in MODES}
    folds = []
    for fold in split['folds']:
        held = [r for r in training if r['key'][1] in fold['services']]
        if len(held) != fold['original_frames']:
            raise ValueError('The original held-service partition changed')
        folds.append({'services': fold['services'], 'effects': {m: effects(held, m) for m in MODES}})
    admitted = [m for m in provenance.MODES if full[m]['iid25_gain_pp'] > scope.EPS and not full[m]['clean_regressions']
                and all(f['effects'][m]['iid25_gain_pp'] >= -scope.EPS for f in folds)]
    selected = max(admitted, key=lambda m: full[m]['iid25_gain_pp'], default=BASE)
    freeze = output/'freeze.json'
    atomic_json(freeze, {'selected': selected, 'admitted': admitted, 'training': full, 'folds': folds,
                         'inputs': train_inputs, 'parent_freeze': sha(freeze_path), 'source': sha(__file__),
                         'rule': sha(provenance.__file__), 'read_budget': 1, 'route': lock['route']})
    print('Train selection', selected, full, flush=True)

    development, dev_inputs, dev_signatures = replay(data, 'development', lock, summary)
    shared_keys = {tuple(r['key'][:2]) for r in training} & {tuple(r['key'][:2]) for r in development}
    if shared_keys or train_signatures & dev_signatures:
        raise ValueError('Training and development share a dialogue/service key or full normalized content')
    seen = set(split['seen_services'])
    views = {'all': development, 'seen': [r for r in development if r['key'][1] in seen],
             'unseen': [r for r in development if r['key'][1] not in seen]}
    if len(training) != 5629 or [len(v) for v in views.values()] != [758, 413, 345]:
        raise ValueError('The train or development cohort changed')
    family = summary['family']+len(views)*len(scope.SCENARIOS)*(len(MODES)*len(ORIG.PEERS)+len(MODES)-1)
    saved = output/'development.jsonl.gz'
    ORIG.dump(saved, development)
    atomic_json(output/'summary.json', {'stage': 'archived_development_diagnostic', 'family': family,
                'freeze': sha(freeze), 'development_sha256': sha(saved), 'inputs': dev_inputs,
                'overlap': {'dialogue_service_keys': 0, 'normalized_dialogue_contents': 0},
                'views': {g: compare(rows, family) for g, rows in views.items()}})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
