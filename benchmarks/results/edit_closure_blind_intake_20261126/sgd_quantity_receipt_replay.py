"""Screen causal quantity receipts while holding the carrier decoder fixed."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_quantity_receipts as policy
from experiments.io import atomic_json, sha
from . import sgd_carrier_intent_replay as carrier


BOOKING = carrier.previous
AUDIT, ORIG, SCOPE = carrier.AUDIT, carrier.ORIG, carrier.SCOPE
ROOT = Path(carrier.__file__).with_name('sgd-carrier-intent')
BASE = 'carrier_intent'


def rows(data, part, booking, decoder, modes):
    parent = BOOKING.parent.parent
    frozen = parent.parent.previous.freeze_inputs()
    cabin = AUDIT.read(parent.parent.SOURCE/'freeze.json')
    public = AUDIT.read(parent.ROOT/'freeze.json')
    _, _, (_, anchors, composed) = SCOPE.read_input(part)
    for d, r, grid, tables, old in BOOKING.compile_rows(data, part, frozen, cabin, public):
        key, history = tuple(r['key']), r['history']
        initial, packet = anchors.pop(key), composed.pop(key)
        prior = BOOKING.policy.evidence(d, key[-1], history)[booking['selected']]
        selected = BOOKING.policy.decide(tables, grid, history, old, booking['margin'], *prior)
        edits = carrier.policy.proposals(d, key[-1], history)[decoder['selected']]
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        response = BOOKING.parent.policy.responses
        panels = [response(np.asarray(initial['decoded'][str(q)][SCOPE.parent.ANCHOR]), table,
                           grid, paid, protected, edits) for q, (table, (paid, _)) in enumerate(zip(tables, history, strict=True))]
        target, actual = r['label'], r['reads']
        scores = [ORIG.score(table, target, y) for table, y in zip(panels, actual, strict=True)]
        evidence = policy.evidence(d, key[-1], history)
        choices, coverage = {BASE: selected}, {BASE: True}
        for mode in modes:
            q, claims, receipts = policy.route(panels, grid, history, selected, booking['margin'], evidence[mode], prior)
            reachable = target in panels[q] or target in panels[selected]
            state_ok = not reachable or BOOKING.policy.compatible(grid[target], claims)
            read_ok = all(receipts.get(tuple(history[i]), actual[i]+2) == actual[i]+2 for i in (q, selected))
            choices[mode], coverage[mode] = q, q == selected or bool(state_ok and read_ok)
            if coverage[mode] and any(ORIG.expect(np.asarray(scores[q])-scores[selected], s) < -SCOPE.EPS for s in SCOPE.SCENARIOS):
                raise ValueError(f'A covered quantity receipt lost at {key}/{mode}')
        yield {'key': list(key), 'history': history, 'choices': choices, 'coverage': coverage, 'scores': scores,
               'endpoints': 0, 'peers': {m: r['anchors'][m] for m in ORIG.PEERS if m in r['anchors']}}
    if anchors or composed:
        raise ValueError('The frozen SGD roster changed')


def values(batch, mode, noise):
    points = [r['scores'][(r['peers'] if mode in ORIG.PEERS else r['choices'])[mode]] for r in batch]
    return ORIG.expect(np.asarray(points), noise)


def effects(batch, mode):
    clean = values(batch, mode, 'clean')-values(batch, BASE, 'clean')
    noisy = values(batch, mode, 'iid25')
    moved = [r for r in batch if r['choices'][mode] != r['choices'][BASE]]
    return {'frames': len(batch), 'iid25_pct': 100*float(noisy.mean()),
            'gain_pp': 100*float((noisy-values(batch, BASE, 'iid25')).mean()),
            'clean_regressions': int((clean < -SCOPE.EPS).sum()),
            'switches': len(moved), 'switch_dialogues': len({r['key'][0] for r in moved}),
            'uncovered': sum(not r['coverage'][mode] for r in moved)}


def run(data, output):
    base, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    decoder, summary = AUDIT.read(base), AUDIT.read(ROOT/'summary.json')
    booking_path = carrier.ROOT/'freeze.json'
    booking = AUDIT.read(booking_path)
    if (decoder['source'] != sha(carrier.__file__) or decoder['policy'] != sha(carrier.policy.__file__)
            or decoder['parent'] != sha(booking_path) or decoder['read_budget'] != 1
            or summary['freeze'] != sha(base) or summary['development'] != sha(ledger)):
        raise ValueError('The carrier-intent decoder changed')
    split = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', booking, decoder, policy.WINDOWS))
    arms = (BASE, *policy.WINDOWS)
    training = {m: effects(train, m) for m in arms}
    folds = [{'services': f['services'], 'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m)
                                                    for m in arms}} for f in split['folds']]
    if (len(train) != 5629 or abs(training[BASE]['iid25_pct']-decoder['training'][decoder['selected']]['iid25_pct']) > SCOPE.EPS
            or any(f['effects'][BASE]['frames'] != r['original_frames'] for f, r in zip(folds, split['folds'], strict=True))):
        raise ValueError('The parent training roster or score changed')
    admitted = [m for m in policy.WINDOWS if training[m]['gain_pp'] > SCOPE.EPS and not training[m]['uncovered']
                and not training[m]['clean_regressions'] and all(f['effects'][m]['gain_pp'] >= -SCOPE.EPS for f in folds)]
    mode = max(admitted, key=lambda m: training[m]['gain_pp'], default=BASE)
    print('training', mode, training, flush=True)
    output.mkdir()
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'policy': sha(policy.__file__), 'revision': sha(policy.revisions.__file__),
                       'parent': sha(base), 'read_budget': 1, 'margin': booking['margin'], 'selected': mode,
                       'admitted': admitted, 'training': training, 'folds': folds})
    samples = list(rows(data, 'development', booking, decoder, () if mode == BASE else (mode,)))
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    for row in samples:
        old = expected.pop(tuple(row['key']))
        if (row['history'], row['scores'], row['choices'][BASE], row['peers']) != (
                old['history'], old['scores'][decoder['selected']], old['chosen'], old['peers']):
            raise ValueError('A frozen carrier response score or address changed')
    if expected or len(samples) != 758:
        raise ValueError('The frozen carrier development roster changed')
    seen = set(split['seen_services'])
    views = {'all': samples, 'seen': [r for r in samples if r['key'][1] in seen],
             'unseen': [r for r in samples if r['key'][1] not in seen]}
    controls = (BASE, *ORIG.PEERS)
    family = summary['family'] + len(views)*len(SCOPE.SCENARIOS)*len(controls)
    report = {}
    for name, batch in views.items():
        scenarios = {}
        for noise in SCOPE.SCENARIOS:
            points = np.column_stack([values(batch, m, noise) for m in (mode, *controls)])
            scenarios[noise] = gate.comparisons(batch, points[:, :, None], {'metrics': ['state'], 'controls': controls}, family)['state']
        report[name] = {'before': effects(batch, BASE), 'after': effects(batch, mode), 'scenarios': scenarios}
        print(name, report[name]['after'], flush=True)
    batch = output/'development.jsonl.gz'
    ORIG.dump(batch, samples)
    atomic_json(output/'summary.json', {'stage': 'sgd_quantity_receipt_development', 'freeze': sha(lock),
                                        'development': sha(batch), 'family': family, 'views': report})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
