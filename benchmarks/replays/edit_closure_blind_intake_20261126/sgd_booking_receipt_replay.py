"""Screen booking and transfer evidence with the frozen SGD response tables."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_bootstrap_tail as bootstrap_tail
from benchmarks import edit_closure_sgd_booking_receipts as policy
from experiments.io import atomic_json, sha
from . import sgd_unread_request_replay as parent


AUDIT, ORIG, SCOPE = parent.AUDIT, parent.ORIG, parent.SCOPE
BASE = 'unread_request_route'
METHODS = (BASE, *policy.MODES)
ROOT = artifact_path(__file__).with_name('sgd-unread-request-route')


def compile_rows(data, part, frozen, cabin, public):
    _, _, (_, first, composed) = SCOPE.read_input(part)
    previous, margin = parent.parent, public['margin']
    receipt_route = previous.parent.route
    request_edits = parent.policy
    for dialogue, row, grid, tables, witness in previous.tables(data, part, frozen, cabin):
        key, history = tuple(row['key']), row['history']
        before, packet = first.pop(key), composed.pop(key)
        if before['history'] != history or packet['history'] != history:
            raise ValueError('The frozen read menu changed')
        terminal, receipts = receipt_route.evidence(dialogue, key[-1], history)
        old = receipt_route.choose(tables, grid, history, witness, terminal, receipts, margin)[public['selected']]
        terminal, receipts = previous.policy.evidence(dialogue, key[-1], history)
        old = policy.decide(tables, grid, history, old, margin, terminal, receipts)
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        edits = request_edits.proposals(dialogue, key[-1])['combined']
        tables = [request_edits.responses(np.asarray(before['decoded'][str(q)][SCOPE.parent.ANCHOR]),
                                          tables[q], grid, slot, protected, edits) for q, (slot, _) in enumerate(history)]
        incumbent, _ = request_edits.certified_address(tables, grid, history, old, edits, margin)
        yield dialogue, row, grid, tables, incumbent
    if first or composed:
        raise ValueError('The compiled SGD stream omitted a frozen frame')


def rows(data, part, frozen, cabin, public):
    for dialogue, row, grid, tables, old in compile_rows(data, part, frozen, cabin, public):
        history, turn = row['history'], row['key'][-1]
        witnesses = policy.evidence(dialogue, turn, history)
        choices = {BASE: old, **{mode: policy.decide(tables, grid, history, old, public['margin'], claims, receipts)
                                for mode, (claims, receipts) in witnesses.items()}}
        # Supervision is used below for the audit only.
        target, factual = row['label'], row['reads']
        scores = [ORIG.score(table, target, y) for table, y in zip(tables, factual, strict=True)]
        covered = {BASE: True}
        for mode, (claims, receipts) in witnesses.items():
            q = choices[mode]
            unreachable = target not in tables[q] and target not in tables[old]
            state_ok = unreachable or policy.compatible(grid[target], claims)
            receipt_ok = all(receipts.get(tuple(history[i]), factual[i]+2) == factual[i]+2 for i in (q, old))
            covered[mode] = q == old or bool(state_ok and receipt_ok)
            delta = np.asarray(scores[q])-scores[old]
            if covered[mode] and any(ORIG.expect(delta, s) < -SCOPE.EPS for s in SCOPE.SCENARIOS):
                raise ValueError(f'Covered booking certificate lost at {row["key"]}/{mode}')
        yield {'key': row['key'], 'history': history, 'choices': choices, 'covered': covered, 'scores': scores,
               'peers': {m: row['anchors'][m] for m in ORIG.PEERS if m in row['anchors']}}


def values(rows, method, scenario):
    return parent.parent.parent.values(rows, method, scenario)


def effects(rows, method):
    clean = values(rows, method, 'clean')-values(rows, BASE, 'clean')
    noisy = values(rows, method, 'iid25')
    switches = [x for x in rows if x['choices'][method] != x['choices'][BASE]]
    return {'frames': len(rows), 'iid25_pct': 100*float(noisy.mean()),
            'gain_pp': 100*float((noisy-values(rows, BASE, 'iid25')).mean()),
            'clean_repairs': int((clean > SCOPE.EPS).sum()), 'clean_regressions': int((clean < -SCOPE.EPS).sum()),
            'switches': len(switches), 'switch_dialogues': len({r['key'][0] for r in switches}),
            'uncovered': sum(not x['covered'][method] for x in switches)}


def run(data, output):
    previous = parent.parent
    frozen = previous.parent.previous.freeze_inputs()
    cabin = AUDIT.read(previous.parent.SOURCE/'freeze.json')
    public = AUDIT.read(previous.ROOT/'freeze.json')
    parent_path, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    lock, summary = AUDIT.read(parent_path), AUDIT.read(ROOT/'summary.json')
    if (lock['source'] != sha(parent.__file__) or lock['rule'] != sha(parent.policy.__file__)
            or lock['parent'] != sha(parent.ROOT/'freeze.json') or lock['selected'] != parent.CERTIFIED
            or lock['read_budget'] != 1 or lock['itinerary'] != sha(parent.policy.itinerary.__file__)
            or summary['freeze'] != sha(parent_path) or summary['development'] != sha(ledger)):
        raise ValueError('The frozen unread-request stage changed')
    splits = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', frozen, cabin, public))
    totals = {m: effects(train, m) for m in METHODS}
    folds = [{'services': f['services'], 'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m)
                                                    for m in METHODS}} for f in splits['folds']]
    if (len(train) != 5629 or abs(totals[BASE]['iid25_pct']-lock['effects'][lock['selected']]['iid25_pct']) > SCOPE.EPS
            or any(f['effects'][BASE]['frames'] != ref['original_frames'] for f, ref in zip(folds, splits['folds'], strict=True))):
        raise ValueError('The frozen training baseline changed')
    admitted = [m for m in policy.MODES if totals[m]['gain_pp'] > SCOPE.EPS and not totals[m]['clean_regressions']
                and not totals[m]['uncovered'] and all(f['effects'][m]['gain_pp'] >= -SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: totals[m]['gain_pp'], default=BASE)
    output.mkdir()
    path = output/'freeze.json'
    atomic_json(path, {'source': sha(__file__), 'rule': sha(policy.__file__), 'parent': sha(parent_path),
                       'selected': selected, 'admitted': admitted, 'margin': public['margin'], 'read_budget': 1,
                       'interval_guard': sha(bootstrap_tail.__file__), 'effects': totals, 'folds': folds})
    print('Training', selected, totals, flush=True)
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    dev = list(rows(data, 'development', frozen, cabin, public))
    for row in dev:
        ref = expected.pop(tuple(row['key']))
        if (row['history'], row['choices'][BASE], row['scores'], row['peers']) != (
                ref['history'], ref['alternative'], ref['scores'][parent.CERTIFIED], ref['peers']):
            raise ValueError('A frozen development address or table score changed')
    if expected or len(dev) != 758:
        raise ValueError('The frozen SGD development roster changed')
    seen = set(splits['seen_services'])
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    contrasts = [(m, s, p) for m in METHODS for s in SCOPE.SCENARIOS for p in (BASE, *ORIG.PEERS) if m != BASE or p != BASE]
    family = summary['family'] + len(groups)*len(contrasts)
    views = {}
    for name, batch in groups.items():
        matrix = np.column_stack([values(batch, m, s)-values(batch, p, s) for m, s, p in contrasts])
        matrix[np.abs(matrix) < SCOPE.EPS] = 0.
        bands, dialogues = AUDIT.REPLAY.archive.intervals(batch, matrix, family)
        bands = bootstrap_tail.guard_zero(batch, matrix[:, :, None], bands[:, None, :], family)[:, 0, :]
        views[name] = {'dialogues': dialogues, 'effects': {m: effects(batch, m) for m in METHODS},
                       'paired_pp': {'/'.join(k): b.tolist() for k, b in zip(contrasts, bands, strict=True)}}
        print(name, views[name]['effects'], flush=True)
    outcome = output/'development.jsonl.gz'
    ORIG.dump(outcome, dev)
    atomic_json(output/'summary.json', {'stage': 'sgd_booking_receipt_development', 'freeze': sha(path),
                                         'family': family, 'development': sha(outcome), 'views': views})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
