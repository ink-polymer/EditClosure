"""Select a carrier edit from training and replay it with matched addresses."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_carrier_intent as policy
from experiments.io import atomic_json, sha
from . import sgd_booking_receipt_replay as previous


AUDIT, ORIG, SCOPE = previous.AUDIT, previous.ORIG, previous.SCOPE
ROOT = Path(previous.__file__).with_name('sgd-booking-receipt-route')
BASE = 'booking_receipt_route'


def rows(data, part, lock, modes):
    parent = previous.parent.parent
    frozen = parent.parent.previous.freeze_inputs()
    cabin = AUDIT.read(parent.parent.SOURCE/'freeze.json')
    public = AUDIT.read(parent.ROOT/'freeze.json')
    _, _, (_, anchor, composed) = SCOPE.read_input(part)
    for dialogue, row, grid, tables, old in previous.compile_rows(data, part, frozen, cabin, public):
        key, history = tuple(row['key']), row['history']
        initial, packet = anchor.pop(key), composed.pop(key)
        claims, receipts = previous.policy.evidence(dialogue, key[-1], history)[lock['selected']]
        chosen = previous.policy.decide(tables, grid, history, old, lock['margin'], claims, receipts)
        options = policy.proposals(dialogue, key[-1], history)
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        before = [np.asarray(initial['decoded'][str(q)][SCOPE.parent.ANCHOR]) for q in range(len(history))]
        response = previous.parent.policy.responses
        panels = {BASE: tables, **{m: [response(before[q], tables[q], grid, paid, protected, options[m])
                                      for q, (paid, _) in enumerate(history)] for m in modes}}
        target, actual = row['label'], row['reads']
        yield {'key': list(key), 'history': history, 'chosen': chosen, 'endpoints': 0,
               'peers': {m: row['anchors'][m] for m in ORIG.PEERS if m in row['anchors']},
               'scores': {m: [ORIG.score(t, target, y) for t, y in zip(ts, actual, strict=True)] for m, ts in panels.items()},
               'unreachable': {m: not any(target in table for table in ts) for m, ts in panels.items()},
               'changed_responses': {m: sum(int(np.count_nonzero(a != b)) for a, b in zip(ts, tables, strict=True))
                                     for m, ts in panels.items()}}
    if anchor or composed:
        raise ValueError('The frozen SGD roster changed')


def scores(batch, decoder, noise, route=None):
    points = [r['scores'][decoder][r['chosen'] if route is None else r['peers'][route]] for r in batch]
    return ORIG.expect(np.asarray(points), noise)


def effects(batch, mode):
    clean = scores(batch, mode, 'clean')-scores(batch, BASE, 'clean')
    noisy = scores(batch, mode, 'iid25')
    return {'frames': len(batch), 'iid25_pct': 100*float(noisy.mean()),
            'gain_pp': 100*float((noisy-scores(batch, BASE, 'iid25')).mean()),
            'clean_repairs': int((clean > SCOPE.EPS).sum()), 'clean_regressions': int((clean < -SCOPE.EPS).sum()),
            'unreachable': sum(r['unreachable'][mode] for r in batch)}


def run(data, output):
    path, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    parent, summary = AUDIT.read(path), AUDIT.read(ROOT/'summary.json')
    if (parent['source'] != sha(previous.__file__) or parent['rule'] != sha(previous.policy.__file__)
            or parent['read_budget'] != 1 or summary['freeze'] != sha(path) or summary['development'] != sha(ledger)):
        raise ValueError('The carrier audit requires the frozen booking-receipt route')
    split = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', parent, policy.MODES))
    codes = (BASE, *policy.MODES)
    training = {m: effects(train, m) for m in codes}
    folds = [{'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m) for m in codes},
              'services': f['services']} for f in split['folds']]
    if (len(train) != 5629 or abs(training[BASE]['iid25_pct']-parent['effects'][parent['selected']]['iid25_pct']) > SCOPE.EPS
            or any(f['effects'][BASE]['frames'] != r['original_frames'] for f, r in zip(folds, split['folds'], strict=True))):
        raise ValueError('The parent training score or roster changed')
    admitted = [m for m in policy.MODES if training[m]['gain_pp'] > SCOPE.EPS and not training[m]['clean_regressions']
                and all(f['effects'][m]['gain_pp'] >= -SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: training[m]['gain_pp'], default=BASE)
    output.mkdir()
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'policy': sha(policy.__file__), 'itinerary': sha(policy.itinerary.__file__),
                       'parent': sha(path), 'read_budget': 1, 'design_rate': .25,
                       'selected': selected, 'admitted': admitted, 'training': training, 'folds': folds})
    print('training', selected, training, flush=True)
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    dev = list(rows(data, 'development', parent, () if selected == BASE else (selected,)))
    for r in dev:
        old = expected.pop(tuple(r['key']))
        q = old['choices'][parent['selected']]
        if (r['history'], r['chosen'], r['scores'][BASE], r['peers']) != (old['history'], q, old['scores'], old['peers']):
            raise ValueError('A frozen development score or read address changed')
    if expected or len(dev) != 758:
        raise ValueError('The frozen SGD development roster changed')
    seen = set(split['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    controls = (BASE, *ORIG.PEERS)
    family = summary['family'] + len(views)*len(SCOPE.SCENARIOS)*len(controls)
    output_views = {}
    for name, batch in views.items():
        results = {}
        for noise in SCOPE.SCENARIOS:
            values = np.column_stack([scores(batch, selected, noise), scores(batch, BASE, noise),
                                      *(scores(batch, selected, noise, m) for m in ORIG.PEERS)])
            results[noise] = gate.comparisons(batch, values[:, :, None], {'metrics': ['state'], 'controls': controls}, family)['state']
        output_views[name] = {'before': effects(batch, BASE), 'after': effects(batch, selected), 'scenarios': results}
        print(name, output_views[name]['after'], flush=True)
    records = output/'development.jsonl.gz'
    ORIG.dump(records, dev)
    atomic_json(output/'summary.json', {'stage': 'sgd_carrier_intent_development', 'freeze': sha(lock),
                                        'development': sha(records), 'family': family, 'views': output_views})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
