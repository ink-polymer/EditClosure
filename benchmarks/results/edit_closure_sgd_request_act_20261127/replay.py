"""Replay public speech-act evidence with the frozen SGD response decoder and routes."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_request_act as act
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_unread_provenance_20261127 import replay as prior
from experiments.io import atomic_json, sha


ORIG, AUDIT, SCOPE = prior.ORIG, prior.AUDIT, prior.scope
BASE = 'persistent_confirmed_recap'
PARENT = Path(prior.__file__).parent/'run-confirmed'
ARMS = (BASE, *act.MODES)


def rows(data, part, scope_lock, scope_summary, parent_summary):
    case, _, (_, initial, composed) = SCOPE.read_input(part)
    archived = prior.ROOT/f'{part}.jsonl.gz'
    expected = scope_lock['training_sha256'] if part == 'training' else scope_summary['development_sha256']
    if sha(archived) != expected:
        raise ValueError(f'The original {part} response tables changed')
    dialogues, _, release = AUDIT.RANK.read_split(data/case)
    release_lock = AUDIT.read(AUDIT.INPUTS['reader_freeze'])
    if release != release_lock['datasets'][0 if case == 'train' else 1]:
        raise ValueError(f'The original {part} dialogue release changed')
    native = {(d.cluster, d.service): d for d in dialogues}
    signatures = prior.dialogue_signatures(dialogues)
    checks = None
    if case == 'dev':
        receipt = PARENT/'development.jsonl.gz'
        if sha(receipt) != parent_summary['development_sha256']:
            raise ValueError('The earlier provenance ledger changed')
        checks = ORIG.indexed(SCOPE.parent.load(receipt))
    result = []
    for row in SCOPE.parent.load(archived):
        key = tuple(row['key'])
        turn = key[-1]
        d = native[key[:2]]
        visible = ORIG.SCAN.shared.masked(d, turn)
        before, packet = initial.pop(key), composed.pop(key)
        history = row['history']
        if not history or history != before['history'] or history != packet['history']:
            raise ValueError(f'The address menu changed at {key}')
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        proposal = act.proposals(visible, turn, history)
        frozen_rules = prior.provenance.proposals(visible, turn, history)[BASE]
        dims = tuple(map(len, d.domains))
        states = state_grid(dims)
        tables = {m: [] for m in ARMS}
        for q, (slot, stamp) in enumerate(history):
            old = np.asarray(before['decoded'][str(q)][SCOPE.parent.ANCHOR])
            scoped = np.asarray(row['tables'][q][scope_lock['selected']])
            fixed = SCOPE.scope.responses(old, scoped, states, slot, protected, frozen_rules)
            if not 0 <= stamp <= turn or len(fixed) != len(d.domains[slot])-2:
                raise ValueError(f'The one-read alphabet changed at {key}')
            tables[BASE].append(fixed)
            for m, rules in proposal.items():
                branch = SCOPE.scope.responses(old, fixed, states, slot, protected, rules)
                delta = states[branch] != states[old]
                if delta[:, slot].any() or (delta.sum(axis=1) > 1).any():
                    raise ValueError(f'A branch changed the paid slot or more than one unread slot at {key}')
                tables[m].append(branch)
        # The complete functions of a putative received value are defined before scoring.
        target = int(np.ravel_multi_index(d.turns[turn].reference, dims))
        observations = [d.domains[i].index(d.turns[t].earlier_call[d.slots[i]])-2 for i, t in history]
        if target != row['label'] or observations != row['reads']:
            raise ValueError(f'The archived scoring data changed at {key}')
        scores = {m: [ORIG.score(a, target, y) for a, y in zip(arms, observations, strict=True)]
                  for m, arms in tables.items()}
        anchor = row['anchors'][scope_lock['route']]
        peers = {m: row['anchors'][m] for m in ORIG.PEERS if m in row['anchors']}
        missing = {m: not any(np.any(a == target) for a in arms) for m, arms in tables.items()}
        if checks is not None:
            anchor_check = checks.pop(key)
            if (scores[BASE], anchor, peers, missing[BASE]) != (
                    anchor_check['scores'][BASE], anchor_check['anchor'], anchor_check['peers'],
                    bool(anchor_check['candidate_gap'][BASE])):
                raise ValueError(f'The earlier provenance output changed at {key}')
        result.append({'key': row['key'], 'anchor': anchor, 'peers': peers, 'scores': scores, 'missing': missing})
    if initial or composed or checks:
        raise ValueError(f'Archived {part} frames were skipped')
    return result, signatures


def effects(rows, method):
    clean = prior.values(rows, method, 'clean') - prior.values(rows, BASE, 'clean')
    noisy = prior.values(rows, method, 'iid25') - prior.values(rows, BASE, 'iid25')
    repair = clean > 0
    return {'frames': len(rows), 'iid25_accuracy_pct': float(100*prior.values(rows, method, 'iid25').mean()),
            'iid25_gain_pp': float(100*noisy.mean()), 'clean_repairs': int(repair.sum()),
            'clean_repaired_dialogues': len({r['key'][0] for r, hit in zip(rows, repair, strict=True) if hit}),
            'clean_regressions': int((clean < 0).sum()), 'absent_targets': sum(r['missing'][method] for r in rows)}


def report(rows, family):
    keys = [(m, s, peer) for m in ARMS for s in SCOPE.SCENARIOS for peer in (BASE, *ORIG.PEERS)
            if m != BASE or peer != BASE]
    matrix = np.column_stack([prior.values(rows, m, s)-prior.values(rows, BASE if p == BASE else m, s,
                                                                          None if p == BASE else p)
                              for m, s, p in keys])
    matrix[np.abs(matrix) < SCOPE.EPS] = 0
    intervals, dialogues = AUDIT.REPLAY.archive.intervals(rows, matrix, family)
    return {'dialogues': dialogues, 'effects': {m: effects(rows, m) for m in ARMS},
            'paired_pp': {'/'.join(key): value.tolist() for key, value in zip(keys, intervals, strict=True)}}


def run(data, output):
    output.mkdir()
    parent_lock = AUDIT.read(PARENT/'freeze.json')
    parent_summary = AUDIT.read(PARENT/'summary.json')
    scope_lock_path = prior.ROOT/'freeze.json'
    scope_lock, scope_summary = AUDIT.read(scope_lock_path), AUDIT.read(prior.ROOT/'summary.json')
    if (parent_summary['freeze'], parent_lock['parent_freeze'], parent_lock['rule'], parent_lock['selected']) != (
            sha(PARENT/'freeze.json'), sha(scope_lock_path), sha(prior.provenance.__file__), BASE):
        raise ValueError('The original provenance policy changed')
    training, train_signatures = rows(data, 'training', scope_lock, scope_summary, parent_summary)
    full = {m: effects(training, m) for m in ARMS}
    prev = parent_lock['training'][BASE]
    if (full[BASE]['iid25_accuracy_pct'], full[BASE]['absent_targets']) != (
            prev['iid25_accuracy_pct'], prev['frames']-prev['min_missing_state_slot_edits']['0']):
        raise ValueError('The training anchor differs from the frozen provenance policy')
    original = AUDIT.read(AUDIT.INPUTS['calibrated'])
    folds = []
    for f in original['folds']:
        held = [r for r in training if r['key'][1] in f['services']]
        if len(held) != f['original_frames']:
            raise ValueError('The original held-service fold changed')
        folds.append({'services': f['services'], 'effects': {m: effects(held, m) for m in ARMS}})
    admitted = [m for m in act.MODES if full[m]['iid25_gain_pp'] > SCOPE.EPS and not full[m]['clean_regressions']
                and all(f['effects'][m]['iid25_gain_pp'] >= -SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: full[m]['iid25_gain_pp'], default=BASE)
    freeze = output/'freeze.json'
    atomic_json(freeze, {'selected': selected, 'admitted': admitted, 'training': full, 'folds': folds,
                         'read_budget': 1, 'route': scope_lock['route'], 'parent': sha(PARENT/'freeze.json'),
                         'source': sha(__file__), 'rule': sha(act.__file__)})
    print('Training selection', selected, full, flush=True)
    dev, dev_signatures = rows(data, 'development', scope_lock, scope_summary, parent_summary)
    seen = set(original['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen],
             'unseen': [r for r in dev if r['key'][1] not in seen]}
    if train_signatures & dev_signatures or len(training) != 5629 or [len(v) for v in views.values()] != [758, 413, 345]:
        raise ValueError('The train/development cohorts changed or overlap')
    family = parent_summary['family']+len(views)*len(SCOPE.SCENARIOS)*(len(ARMS)*(1+len(ORIG.PEERS))-1)
    ledger = output/'development.jsonl.gz'
    ORIG.dump(ledger, dev)
    atomic_json(output/'summary.json', {'stage': 'archived_development_diagnostic', 'freeze': sha(freeze),
                 'development_sha256': sha(ledger), 'family': family,
                 'views': {name: report(subset, family) for name, subset in views.items()}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
