"""Screen public itinerary carrier writes on the pinned booking-quantity decoder."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_itinerary_carrier as policy
from experiments.io import atomic_json, sha
from . import sgd_booking_quantity_replay as booking


AUDIT, ORIG, SCOPE = booking.AUDIT, booking.ORIG, booking.SCOPE
ROOT = artifact_path(__file__).with_name('sgd-booking-quantities')
BASE = 'booking_quantities'
ARMS = (BASE, *policy.MODES)
CONTROLS = (BASE, *ORIG.PEERS)


def rows(data, part, runtime, modes):
    previous, parent = booking.prior, booking.BOOKING
    inherited = parent.parent.parent
    frozen = inherited.parent.previous.freeze_inputs()
    cabin = AUDIT.read(inherited.parent.SOURCE/'freeze.json')
    receipt = AUDIT.read(inherited.ROOT/'freeze.json')
    # The input receipts and all selected stages are checked by the native gate.
    booking_route = runtime['booking_receipt_route']
    carrier, quantity = runtime['carrier_intent'], runtime['quantity_receipt_route']
    attributes, counts = runtime['ungrounded_attributes'], runtime[BASE]
    _, _, (_, original, composed) = SCOPE.read_input(part)
    respond = parent.parent.policy.responses
    for dialogue, frame, grid, tables, old in parent.compile_rows(data, part, frozen, cabin, receipt):
        key, history = tuple(frame['key']), frame['history']
        turn = key[-1]
        initial, packet = original.pop(key), composed.pop(key)
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        before = [np.asarray(initial['decoded'][str(q)][SCOPE.parent.ANCHOR]) for q in range(len(history))]
        paid = [i for i, _ in history]
        evidence = parent.policy.evidence(dialogue, turn, history)[booking_route['selected']]
        anchor = parent.policy.decide(tables, grid, history, old, booking_route['margin'], *evidence)
        carrier_edits = previous.CARRIER.policy.proposals(dialogue, turn, history)[carrier['selected']]
        first = [respond(a, b, grid, i, protected, carrier_edits) for a, b, i in zip(before, tables, paid, strict=True)]
        quantity_rule = previous.prior.prior.policy
        facts = quantity_rule.evidence(dialogue, turn, history)[quantity['selected']]
        chosen, _, _ = quantity_rule.route(first, grid, history, anchor, quantity['margin'], facts, evidence)
        removed = previous.prior.policy.proposals(dialogue, turn, history)[attributes['selected']]
        filtered = [respond(a, b, grid, i, protected, removed) for a, b, i in zip(before, first, paid, strict=True)]
        composed_edits = previous.policy.proposals(dialogue, turn, history)
        current = [previous.policy.compose(a, b, grid, i, protected, composed_edits)
                   for a, b, i in zip(before, filtered, paid, strict=True)]
        count_edits = booking.policy.proposals(dialogue, turn, history)[counts['selected']]
        current = [booking.policy.apply(a, b, grid, i, protected, count_edits)
                   for a, b, i in zip(before, current, paid, strict=True)]
        proposals = policy.proposals(dialogue, turn, history)
        panels = {BASE: current}
        for mode in modes:
            revised = [policy.apply(a, b, grid, i, protected, proposals[mode])
                       for a, b, i in zip(before, current, paid, strict=True)]
            for q, (a, b, c, i) in enumerate(zip(before, current, revised, paid, strict=True)):
                changes = grid[c] != grid[b]
                if changes[:, i].any() or ((grid[c] != grid[a]).sum(axis=1) > 2).any():
                    raise ValueError(f'The closure or read budget changed at {key}/{q}')
                if proposals[mode] and changes.any() and set(np.flatnonzero(changes.any(axis=0))) != {proposals[mode][0].slot}:
                    raise ValueError(f'An unsupported coordinate changed at {key}/{q}')
            panels[mode] = revised
        target, observed = frame['label'], frame['reads']
        yield {'key': list(key), 'history': history, 'chosen': chosen, 'endpoints': 0,
               'peers': {m: frame['anchors'][m] for m in ORIG.PEERS if m in frame['anchors']},
               'scores': {mode: [ORIG.score(t, target, y) for t, y in zip(ts, observed, strict=True)]
                          for mode, ts in panels.items()},
               'unreachable': {mode: not any(target in t for t in ts) for mode, ts in panels.items()},
               'evidence': {mode: {'claims': len(proposals[mode]),
                                   'conflicts': sum(int(e.value != grid[target, e.slot]) for e in proposals[mode]),
                                   'changed_responses': int(np.count_nonzero(panels[mode][chosen] != current[chosen]))}
                            for mode in modes}}
    if original or composed:
        raise ValueError('The frozen SGD roster changed')


def summarize(batch, mode):
    clean = booking.values(batch, mode, 'clean') - booking.values(batch, BASE, 'clean')
    read_deltas = [np.asarray(r['scores'][mode]) - r['scores'][BASE] for r in batch]
    address_clean = np.concatenate(read_deltas)[:, 0]
    noisy = booking.values(batch, mode, 'iid25') - booking.values(batch, BASE, 'iid25')
    summary = {'frames': len(batch), 'clean_repairs': int((clean > 0).sum()),
               'clean_regressions': int((clean < 0).sum()),
               'all_address_clean_regressions': int((address_clean < 0).sum()),
               'iid25_gain_pp': 100*float(noisy.mean()), 'unreachable': sum(r['unreachable'][mode] for r in batch)}
    if mode != BASE:
        summary.update({f: sum(int(r['evidence'][mode][f]) for r in batch)
                        for f in ('claims', 'conflicts', 'changed_responses')})
    return summary


def comparisons(batch, family):
    rules = {'metrics': ['state'], 'controls': CONTROLS}
    results = {mode: {} for mode in ARMS}
    for noise in SCOPE.SCENARIOS:
        orig = booking.values(batch, BASE, noise)
        old_peers = [booking.values(batch, BASE, noise, m) for m in ORIG.PEERS]
        before = gate.comparisons(batch, np.column_stack([orig, orig, *old_peers])[:, :, None], rules, family)['state']
        results[BASE][noise] = before
        for mode in policy.MODES:
            amended = booking.values(batch, mode, noise)
            peers = [booking.values(batch, mode, noise, m) for m in ORIG.PEERS]
            points = np.column_stack([amended, orig, *peers])
            results[mode][noise] = gate.comparisons(batch, points[:, :, None], rules, family)['state']
    return results


def run(data, output):
    runtime = gate.pinned_protocol(sgd_candidate=BASE)['sgd_prediction']['quantity_revision']
    base, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    lock, archive = AUDIT.read(base), AUDIT.read(ROOT/'summary.json')
    if (sha(base) != runtime[BASE]['freeze'] or sha(ledger) != archive['development']
            or sha(base) != archive['freeze']):
        raise ValueError('The published booking decoder or its replay changed')
    cuts = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', runtime, policy.MODES))
    if len(train) != 5629 or any(abs(100*booking.values(train, BASE, cond).mean()
                                    -lock['training'][lock['selected']][stat]) > SCOPE.EPS
                                     for cond, stat in [('clean', 'clean_pct'), ('iid25', 'iid25_pct')]):
        raise ValueError('The original training roster or scores changed')
    training = {m: summarize(train, m) for m in ARMS}
    folds = []
    for cut in cuts['folds']:
        batch = [r for r in train if r['key'][1] in cut['services']]
        if len(batch) != cut['original_frames']:
            raise ValueError('A frozen training fold changed')
        folds.append({'services': cut['services'], 'scores': {m: summarize(batch, m) for m in ARMS}})
    admitted = [m for m in policy.MODES if training[m]['iid25_gain_pp'] > SCOPE.EPS
                and not training[m]['all_address_clean_regressions']
                and all(f['scores'][m]['iid25_gain_pp'] >= -SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: training[m]['iid25_gain_pp'], default=BASE)
    print('training', selected, training, flush=True)
    output.mkdir()
    manifest = output/'freeze.json'
    atomic_json(manifest, {'stage': 'public_carrier_training_screen', 'source': sha(__file__), 'policy': sha(policy.__file__),
                           'parent': sha(base), 'read_budget': 1, 'selected': selected, 'admitted': admitted,
                           'training': training, 'folds': folds})
    # Report all declared screens on the historical development roster while
    # preserving the training-selected identity in the receipt.
    dev = list(rows(data, 'development', runtime, policy.MODES))
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    for row in dev:
        prior = expected.pop(tuple(row['key']))
        for field in ('history', 'chosen', 'peers'):
            if row[field] != prior[field]:
                raise ValueError(f'The published address changed at {row["key"]}')
        if row['scores'][BASE] != prior['scores'][lock['selected']]:
            raise ValueError(f'The published response scores changed at {row["key"]}')
    if expected or len(dev) != 758:
        raise ValueError('The historical development roster changed')
    seen = set(cuts['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen],
             'unseen': [r for r in dev if r['key'][1] not in seen]}
    family = archive['family'] + len(views)*len(SCOPE.SCENARIOS)*len(CONTROLS)*len(ARMS)
    report = {}
    for name, batch in views.items():
        scores = comparisons(batch, family)
        report[name] = {m: {'summary': summarize(batch, m), 'scores': scores[m]} for m in ARMS}
        print(name, {m: values['summary'] for m, values in report[name].items()}, flush=True)
    trace = output/'development.jsonl.gz'
    ORIG.dump(trace, dev)
    atomic_json(output/'summary.json', {'stage': 'public_carrier_historical_development', 'freeze': sha(manifest),
                                        'parent_ledger': sha(ledger), 'development': sha(trace),
                                        'family': family, 'views': report})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
