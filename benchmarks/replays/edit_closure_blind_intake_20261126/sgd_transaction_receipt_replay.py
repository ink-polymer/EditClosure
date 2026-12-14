"""Screen typed SGD transaction receipts on the frozen one-read tables."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_bootstrap_tail as bootstrap_tail
from benchmarks import edit_closure_sgd_transaction_receipts as policy
from experiments.io import atomic_json, sha
from . import sgd_public_receipt_route_replay as parent


AUDIT, ORIG, SCOPE, WITNESS = parent.AUDIT, parent.ORIG, parent.SCOPE, parent.WITNESS
BASE = 'public_receipt_route'
METHODS = (BASE, policy.MODE)
ROOT = artifact_path(__file__).with_name('sgd-public-receipt-route')


def tables(data, part, frozen, cabin):
    scope, summary, act, witness, _ = frozen
    split, _, (_, initial, composed) = SCOPE.read_input(part)
    source = WITNESS.former.prior.ROOT/f'{part}.jsonl.gz'
    expected = scope['training_sha256'] if split == 'train' else summary['development_sha256']
    if sha(source) != expected:
        raise ValueError('The frozen response tables changed')
    dialogues, _, receipt = AUDIT.RANK.read_split(data/split)
    if receipt != AUDIT.read(AUDIT.INPUTS['reader_freeze'])['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The original raw SGD split changed')
    raw = {(d.cluster, d.service): d for d in dialogues}
    for row in SCOPE.parent.load(source):
        key = tuple(row['key'])
        d = ORIG.SCAN.shared.masked(raw[key[:2]], key[2])
        history = row['history']
        initial_row, packet = initial.pop(key), composed.pop(key)
        if not history or history != packet['history'] or history != initial_row['history']:
            raise ValueError('The frozen read menu changed')
        grid = WITNESS.former.state_grid(tuple(map(len, d.domains)))
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        edits = (WITNESS.former.prior.provenance.proposals(d, key[2], history)[WITNESS.former.BASE],
                 WITNESS.former.act.proposals(d, key[2], history)[act['selected']],
                 parent.previous.cabin.proposals(d, key[2], history)[cabin['selected']])
        before_cabin, after_cabin = [], []
        for q, (slot, _) in enumerate(history):
            before = np.asarray(initial_row['decoded'][str(q)][SCOPE.parent.ANCHOR])
            after = np.asarray(row['tables'][q][scope['selected']])
            for rules in edits[:2]:
                after = SCOPE.scope.responses(before, after, grid, slot, protected, rules)
            before_cabin.append(after)
            after_cabin.append(SCOPE.scope.responses(before, after, grid, slot, protected, edits[2]))
        previous = WITNESS.route.choose(before_cabin, grid, row['anchors'][scope['route']],
                                        WITNESS.route.constraints(d, key[2]), scope['route_margin'])[witness['picked']]
        yield d, row, grid, after_cabin, previous
    if initial or composed:
        raise ValueError('Some frozen evaluation frames were omitted')


def rows(data, part, frozen, cabin, parent_lock):
    margin = parent_lock['margin']
    for d, row, grid, responses, old in tables(data, part, frozen, cabin):
        history = row['history']
        turn = row['key'][2]
        claims, support = parent.route.evidence(d, turn, history)
        base = parent.route.choose(responses, grid, history, old, claims, support, margin)[parent_lock['selected']]
        constraints, support = policy.evidence(d, turn, history)
        q = parent.route.choose(responses, grid, history, base, constraints, support, margin)['uniform_and_rotation']
        choices = {BASE: base, policy.MODE: q}
        target, receipts = row['label'], row['reads']
        scores = [ORIG.score(t, target, y) for t, y in zip(responses, receipts, strict=True)]
        state_ok = target not in np.union1d(responses[q], responses[base]) or all(
            grid[target, i] == v for i, v in constraints.items())
        receipt_ok = all(support.get(tuple(history[i]), receipts[i]+2) == receipts[i]+2 for i in (q, base))
        covered = q == base or bool(state_ok and receipt_ok)
        delta = np.asarray(scores[q])-scores[base]
        if covered and any(ORIG.expect(delta, noise) < -SCOPE.EPS for noise in SCOPE.SCENARIOS):
            raise ValueError(f'A covered certificate lost at {row["key"]}')
        yield {'key': row['key'], 'history': history, 'choices': choices, 'covered': {BASE: True, policy.MODE: covered}, 'scores': scores,
               'peers': {m: row['anchors'][m] for m in ORIG.PEERS if m in row['anchors']}}


def effects(rows, method):
    deltas = [parent.values(rows, method, s)-parent.values(rows, BASE, s) for s in ('clean', 'iid25')]
    switched = [r for r in rows if r['choices'][method] != r['choices'][BASE]]
    return {'frames': len(rows), 'switches': len(switched), 'switch_dialogues': len({r['key'][0] for r in switched}),
            'iid25_pct': 100*float(parent.values(rows, method, 'iid25').mean()),
            'gain_pp': 100*float(deltas[1].mean()), 'clean_regressions': int((deltas[0] < -SCOPE.EPS).sum()),
            'uncovered_switches': sum(not r['covered'][method] for r in switched)}


def run(data, output):
    frozen = parent.previous.freeze_inputs()
    cabin = AUDIT.read(parent.SOURCE/'freeze.json')
    parent_path, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    old, summary = AUDIT.read(parent_path), AUDIT.read(ROOT/'summary.json')
    if (old['source'] != sha(parent.__file__) or old['rule'] != sha(parent.route.__file__)
            or old['parent'] != sha(parent.SOURCE/'freeze.json') or old['read_budget'] != 1
            or old['margin'] != frozen[0]['route_margin'] or old['selected'] not in old['admitted']
            or summary['freeze'] != sha(parent_path) or summary['development'] != sha(ledger)):
        raise ValueError('The frozen public-receipt replay changed')
    splits = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', frozen, cabin, old))
    full = {m: effects(train, m) for m in METHODS}
    folds = [{'services': f['services'], 'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m)
                                                    for m in METHODS}} for f in splits['folds']]
    if (len(train) != 5629 or abs(full[BASE]['iid25_pct']-old['effects'][old['selected']]['iid25_pct']) > SCOPE.EPS
            or any(f['effects'][BASE]['frames'] != src['original_frames'] for f, src in zip(folds, splits['folds'], strict=True))):
        raise ValueError('The original training baseline or service folds changed')
    admitted = [m for m in (policy.MODE,) if full[m]['gain_pp'] > SCOPE.EPS and not full[m]['clean_regressions']
                and not full[m]['uncovered_switches'] and all(f['effects'][m]['gain_pp'] >= -SCOPE.EPS for f in folds)]
    chosen = max(admitted, key=lambda m: full[m]['gain_pp'], default=BASE)
    output.mkdir()
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'rule': sha(policy.__file__), 'parent': sha(parent_path),
                       'selected': chosen, 'admitted': admitted, 'effects': full, 'folds': folds,
                       'margin': old['margin'], 'read_budget': 1, 'interval_guard': sha(bootstrap_tail.__file__)})
    print('Training', chosen, full, flush=True)
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    dev = list(rows(data, 'development', frozen, cabin, old))
    for row in dev:
        prior = expected.pop(tuple(row['key']))
        if (row['history'], row['choices'][BASE], row['scores'], row['peers']) != (
                prior['history'], prior['choices'][old['selected']], prior['scores'], prior['peers']):
            raise ValueError('The frozen development route, scores or controls changed')
    if expected or len(dev) != 758:
        raise ValueError('The development roster changed')
    seen = set(splits['seen_services'])
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    tests = [(m, s, p) for m in METHODS for s in SCOPE.SCENARIOS for p in (BASE, *ORIG.PEERS) if m != BASE or p != BASE]
    family = summary['family'] + len(tests)*len(groups)
    report = {}
    for name, frames in groups.items():
        matrix = np.column_stack([parent.values(frames, m, s)-parent.values(frames, p, s) for m, s, p in tests])
        matrix[np.abs(matrix) < SCOPE.EPS] = 0.
        bands, dialogues = AUDIT.REPLAY.archive.intervals(frames, matrix, family)
        bands = bootstrap_tail.guard_zero(frames, matrix[:, :, None], bands[:, None, :], family)[:, 0, :]
        report[name] = {'dialogues': dialogues, 'effects': {m: effects(frames, m) for m in METHODS},
                        'paired_pp': {'/'.join(k): b.tolist() for k, b in zip(tests, bands, strict=True)}}
        print(name, report[name]['effects'], flush=True)
    outcome = output/'development.jsonl.gz'
    ORIG.dump(outcome, dev)
    atomic_json(output/'summary.json', {'stage': 'sgd_transaction_receipt_development', 'freeze': sha(lock),
                                         'family': family, 'development': sha(outcome), 'views': report})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
