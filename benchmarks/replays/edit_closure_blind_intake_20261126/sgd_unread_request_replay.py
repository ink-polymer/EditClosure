"""Screen unread request edits on the frozen SGD decoder, at identical read addresses."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_bootstrap_tail as bootstrap_tail
from benchmarks import edit_closure_sgd_unread_requests as policy
from experiments.io import atomic_json, sha
from . import sgd_transaction_receipt_replay as parent


AUDIT, ORIG, SCOPE = parent.AUDIT, parent.ORIG, parent.SCOPE
BASE = 'transaction_receipt_route'
CERTIFIED = policy.ROUTED
METHODS = (BASE, *policy.MODES, CERTIFIED)
ROOT = artifact_path(__file__).with_name('sgd-transaction-receipt-route')


def rows(data, part, frozen, cabin, public):
    _, _, (_, original, composed) = SCOPE.read_input(part)
    for d, row, grid, tables, witness in parent.tables(data, part, frozen, cabin):
        key, history = tuple(row['key']), row['history']
        claims, receipts = parent.parent.route.evidence(d, key[-1], history)
        old = parent.parent.route.choose(tables, grid, history, witness, claims, receipts, public['margin'])[public['selected']]
        claims, receipts = parent.policy.evidence(d, key[-1], history)
        selected = parent.parent.route.choose(tables, grid, history, old, claims, receipts, public['margin'])['uniform_and_rotation']
        packet = composed.pop(key)
        previous = original.pop(key)
        if previous['history'] != history or packet['history'] != history:
            raise ValueError('A frozen response table changed address')
        before = [np.asarray(previous['decoded'][str(q)][SCOPE.parent.ANCHOR]) for q in range(len(history))]
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        arms = {BASE: tables}
        proposals = policy.proposals(d, key[-1])
        for m, edits in proposals.items():
            arms[m] = [policy.responses(before[q], tables[q], grid, paid, protected, edits)
                       for q, (paid, _) in enumerate(history)]
        arms[CERTIFIED] = arms['combined']
        alternative, bounds = policy.certified_address(arms[CERTIFIED], grid, history, selected,
                                                       proposals['combined'], public['margin'])
        # Only the scorer below can see the reference or actual past API values.
        y, readings = row['label'], row['reads']
        scores = {m: [ORIG.score(t, y, receipt) for t, receipt in zip(arm, readings, strict=True)]
                  for m, arm in arms.items()}
        covered = (alternative == selected or not any(y in arms[CERTIFIED][q] for q in (selected, alternative))
                   or all(grid[y, i] == value for i, value in bounds.items()))
        route_delta = np.asarray(scores[CERTIFIED][alternative])-scores[CERTIFIED][selected]
        if covered and any(ORIG.expect(route_delta, noise) < -SCOPE.EPS for noise in SCOPE.SCENARIOS):
            raise ValueError(f'A covered certificate lost at {key}')
        yield {'key': row['key'], 'history': history, 'selected': selected, 'alternative': alternative,
               'covered': bool(covered), 'scores': scores,
               'peers': {m: row['anchors'][m] for m in ORIG.PEERS if m in row['anchors']},
               'reachable': {m: any(np.any(y == t) for t in arm) for m, arm in arms.items()},
               'edited_rows': {m: int(sum(np.count_nonzero(a != b) for a, b in zip(arm, tables, strict=True)))
                               for m, arm in arms.items()}}
    if original or composed:
        raise ValueError('A frozen SGD frame was omitted')


def values(rows, method, scenario, peer=None):
    address = 'alternative' if method == CERTIFIED else 'selected'
    results = np.asarray([r['scores'][method][r[address] if peer is None else r['peers'][peer]] for r in rows])
    return ORIG.expect(results, scenario)


def effects(rows, method):
    clean = values(rows, method, 'clean')-values(rows, BASE, 'clean')
    noisy = values(rows, method, 'iid25')
    return {'frames': len(rows), 'iid25_pct': 100*float(noisy.mean()),
            'gain_pp': 100*float((noisy - values(rows, BASE, 'iid25')).mean()),
            'clean_repairs': int(np.count_nonzero(clean > SCOPE.EPS)),
            'clean_regressions': int(np.count_nonzero(clean < -SCOPE.EPS)),
            'switches': sum(r['selected'] != r['alternative'] for r in rows) if method == CERTIFIED else 0,
            'uncovered_switches': sum(not r['covered'] for r in rows) if method == CERTIFIED else 0,
            'restored': sum(r['reachable'][method] and not r['reachable'][BASE] for r in rows),
            'lost': sum(r['reachable'][BASE] and not r['reachable'][method] for r in rows),
            'unreachable': sum(not r['reachable'][method] for r in rows),
            'edited_rows': sum(r['edited_rows'][method] for r in rows)}


def run(data, output):
    frozen = parent.parent.previous.freeze_inputs()
    cabin = AUDIT.read(parent.parent.SOURCE/'freeze.json')
    public = AUDIT.read(parent.ROOT/'freeze.json')
    freeze, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    old, report = AUDIT.read(freeze), AUDIT.read(ROOT/'summary.json')
    if (old['source'] != sha(parent.__file__) or old['rule'] != sha(parent.policy.__file__)
            or old['parent'] != sha(parent.ROOT/'freeze.json') or old['selected'] != parent.policy.MODE
            or old['read_budget'] != 1 or old['margin'] != public['margin']
            or report['freeze'] != sha(freeze) or report['development'] != sha(ledger)):
        raise ValueError('The frozen transaction read policy changed')
    splits = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', frozen, cabin, public))
    totals = {m: effects(train, m) for m in METHODS}
    folds = [{'services': f['services'],
              'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m) for m in METHODS}}
             for f in splits['folds']]
    if (len(train) != 5629 or abs(totals[BASE]['iid25_pct']-old['effects'][old['selected']]['iid25_pct']) > SCOPE.EPS
            or any(f['effects'][BASE]['frames'] != ref['original_frames'] for f, ref in zip(folds, splits['folds'], strict=True))):
        raise ValueError('The frozen SGD training results changed')
    admitted = [m for m in (*policy.MODES, CERTIFIED) if totals[m]['gain_pp'] > SCOPE.EPS and not totals[m]['clean_regressions']
                and not totals[m]['uncovered_switches']
                and all(f['effects'][m]['gain_pp'] >= -SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: totals[m]['gain_pp'], default=BASE)
    output.mkdir()
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'rule': sha(policy.__file__), 'parent': sha(freeze),
                       'interval_guard': sha(bootstrap_tail.__file__), 'itinerary': sha(policy.itinerary.__file__),
                       'selected': selected, 'admitted': admitted, 'read_budget': 1, 'effects': totals, 'folds': folds})
    print('Training', selected, totals, flush=True)
    dev = list(rows(data, 'development', frozen, cabin, public))
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    for row in dev:
        ref = expected.pop(tuple(row['key']))
        if (row['history'], row['selected'], row['peers'], row['scores'][BASE]) != (
                ref['history'], ref['choices'][parent.policy.MODE], ref['peers'], ref['scores']):
            raise ValueError('A frozen development address or score changed')
    if expected or len(dev) != 758:
        raise ValueError('The original development roster changed')
    seen = set(splits['seen_services'])
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen],
              'unseen': [r for r in dev if r['key'][1] not in seen]}
    comparisons = [(m, s, p) for m in METHODS for s in SCOPE.SCENARIOS for p in (BASE, *ORIG.PEERS) if m != BASE or p != BASE]
    comparisons.extend((CERTIFIED, s, 'combined') for s in SCOPE.SCENARIOS)
    family = report['family'] + len(groups)*len(comparisons)
    views = {}
    for name, batch in groups.items():
        matrix = np.column_stack([values(batch, m, s) -
                                  (values(batch, p, s) if p in METHODS else values(batch, m, s, peer=p))
                                  for m, s, p in comparisons])
        matrix[np.abs(matrix) < SCOPE.EPS] = 0.
        bands, dialogues = AUDIT.REPLAY.archive.intervals(batch, matrix, family)
        bands = bootstrap_tail.guard_zero(batch, matrix[:, :, None], bands[:, None, :], family)[:, 0, :]
        views[name] = {'dialogues': dialogues, 'effects': {m: effects(batch, m) for m in METHODS},
                       'paired_pp': {'/'.join(k): v.tolist() for k, v in zip(comparisons, bands, strict=True)}}
        print(name, views[name]['effects'], flush=True)
    outcome = output/'development.jsonl.gz'
    ORIG.dump(outcome, dev)
    atomic_json(output/'summary.json', {'stage': 'sgd_unread_request_development', 'freeze': sha(lock),
                                         'family': family, 'development': sha(outcome), 'views': views})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
