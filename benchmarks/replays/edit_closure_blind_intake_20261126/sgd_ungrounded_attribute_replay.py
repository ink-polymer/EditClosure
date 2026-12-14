"""Audit evidence for blank attributes and replay the unchanged single-read routes."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_ungrounded_attributes as policy
from experiments.io import atomic_json, sha
from . import sgd_quantity_receipt_replay as prior


BOOKING, CARRIER = prior.BOOKING, prior.carrier
AUDIT, ORIG, SCOPE = prior.AUDIT, prior.ORIG, prior.SCOPE
ROOT = Path(prior.__file__).with_name('sgd-quantity-receipt-route')
BASE = 'quantity_receipt_route'


def rows(data, part, booking, carrier, selector, modes):
    parent = BOOKING.parent.parent
    frozen = parent.parent.previous.freeze_inputs()
    cabin = AUDIT.read(parent.parent.SOURCE/'freeze.json')
    public = AUDIT.read(parent.ROOT/'freeze.json')
    _, _, (_, anchors, composed) = SCOPE.read_input(part)
    respond = BOOKING.parent.policy.responses
    for d, frame, grid, tables, old in BOOKING.compile_rows(data, part, frozen, cabin, public):
        key, history = tuple(frame['key']), frame['history']
        initial, packet = anchors.pop(key), composed.pop(key)
        previous = BOOKING.policy.evidence(d, key[-1], history)[booking['selected']]
        selected = BOOKING.policy.decide(tables, grid, history, old, booking['margin'], *previous)
        prior_edits = CARRIER.policy.proposals(d, key[-1], history)[carrier['selected']]
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        before = [np.asarray(initial['decoded'][str(q)][SCOPE.parent.ANCHOR]) for q in range(len(history))]
        paid_slots = [slot for slot, _ in history]
        first = [respond(a, b, grid, paid, protected, prior_edits)
                 for a, b, paid in zip(before, tables, paid_slots, strict=True)]
        facts = prior.policy.evidence(d, key[-1], history)[selector['selected']]
        chosen, _, _ = prior.policy.route(first, grid, history, selected, selector['margin'], facts, previous)
        offers = policy.proposals(d, key[-1], history)
        panels = {BASE: first, **{m: [respond(a, b, grid, paid, protected, offers[m])
                                     for a, b, paid in zip(before, first, paid_slots, strict=True)] for m in modes}}
        target, observed = frame['label'], frame['reads']
        yield {'key': list(key), 'history': history, 'chosen': chosen, 'endpoints': 0,
               'peers': {m: frame['anchors'][m] for m in ORIG.PEERS if m in frame['anchors']},
               'scores': {m: [ORIG.score(t, target, y) for t, y in zip(ts, observed, strict=True)] for m, ts in panels.items()},
               'evidence': {m: {'claims': len(offers[m]), 'conflicts': sum(int(grid[target, e.slot] != e.value) for e in offers[m]),
                                'changed_at_selected': int(np.count_nonzero(panels[m][chosen] != first[chosen]))}
                            for m in modes}}
    if anchors or composed:
        raise ValueError('A frozen SGD frame was omitted')


def values(batch, decoder, noise, peer=None):
    return CARRIER.scores(batch, decoder, noise, peer)


def effects(batch, mode):
    clean = values(batch, mode, 'clean')
    delta = clean-values(batch, BASE, 'clean')
    noisy = values(batch, mode, 'iid25')
    evidence = [r['evidence'][mode] for r in batch] if mode != BASE else []
    oracle = [max(s[0] for s in r['scores'][mode]) for r in batch]
    return {'frames': len(batch), 'clean_pct': 100*float(clean.mean()), 'iid25_pct': 100*float(noisy.mean()),
            'clean_repairs': int((delta > 0).sum()), 'clean_regressions': int((delta < 0).sum()),
            'clean_oracle_repairs': int(np.count_nonzero(np.asarray(oracle) > clean)),
            'all_responses_unreachable': sum(not any(t[1] for t in r['scores'][mode]) for r in batch),
            'gain_iid25_pp': 100*float((noisy-values(batch, BASE, 'iid25')).mean()),
            **{k: sum(e[k] for e in evidence) for k in ('claims', 'conflicts', 'changed_at_selected')}}


def run(data, output):
    path, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    parent, summary = AUDIT.read(path), AUDIT.read(ROOT/'summary.json')
    carrier_path = prior.ROOT/'freeze.json'
    carrier = AUDIT.read(carrier_path)
    booking = AUDIT.read(CARRIER.ROOT/'freeze.json')
    if (parent['source'] != sha(prior.__file__) or parent['policy'] != sha(prior.policy.__file__)
            or parent['parent'] != sha(carrier_path) or parent['read_budget'] != 1
            or summary['freeze'] != sha(path) or summary['development'] != sha(ledger)):
        raise ValueError('The frozen quantity-receipt route changed')
    cuts = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', booking, carrier, parent, policy.MODES))
    modes = (BASE, *policy.MODES)
    training = {m: effects(train, m) for m in modes}
    folds = [{'services': f['services'], 'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m)
                                                    for m in modes}} for f in cuts['folds']]
    if (len(train) != 5629 or abs(training[BASE]['iid25_pct']-parent['training'][parent['selected']]['iid25_pct']) > SCOPE.EPS
            or any(f['effects'][BASE]['frames'] != r['original_frames'] for f, r in zip(folds, cuts['folds'], strict=True))):
        raise ValueError('The original carrier training score or roster changed')
    admitted = [m for m in policy.MODES if training[m]['claims'] and not training[m]['conflicts']
                and not training[m]['clean_regressions']
                and all(f['effects'][m]['gain_iid25_pp'] >= -SCOPE.EPS for f in folds)]
    # The combined evidence must also pass separately for both components.
    selected = 'both' if len(admitted) == len(policy.MODES) else next((m for m in policy.MODES[:2] if m in admitted), BASE)
    print('training', selected, training, flush=True)
    output.mkdir()
    seal = output/'freeze.json'
    atomic_json(seal, {'source': sha(__file__), 'policy': sha(policy.__file__), 'cabin': sha(policy.cabin.__file__),
                       'boolean': sha(policy.boolean.__file__), 'parent': sha(path), 'read_budget': 1,
                       'selected': selected, 'admitted': admitted, 'training': training, 'folds': folds})
    samples = list(rows(data, 'development', booking, carrier, parent, () if selected == BASE else (selected,)))
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    for r in samples:
        old = expected.pop(tuple(r['key']))
        if (r['history'], r['chosen'], r['scores'][BASE], r['peers']) != (old['history'], old['choices'][parent['selected']],
                                                                        old['scores'], old['peers']):
            raise ValueError('The frozen development response score or route changed')
    if expected or len(samples) != 758:
        raise ValueError('The frozen development roster changed')
    seen = set(cuts['seen_services'])
    views = {'all': samples, 'seen': [r for r in samples if r['key'][1] in seen],
             'unseen': [r for r in samples if r['key'][1] not in seen]}
    controls = (BASE, *ORIG.PEERS)
    family = summary['family'] + len(views)*len(SCOPE.SCENARIOS)*len(controls)
    report = {}
    for name, batch in views.items():
        scenarios = {}
        for noise in SCOPE.SCENARIOS:
            points = np.column_stack([values(batch, selected, noise), values(batch, BASE, noise),
                                      *(values(batch, selected, noise, m) for m in ORIG.PEERS)])
            scenarios[noise] = gate.comparisons(batch, points[:, :, None], {'metrics': ['state'], 'controls': controls}, family)['state']
        report[name] = {'before': effects(batch, BASE), 'after': effects(batch, selected), 'scenarios': scenarios}
        print(name, report[name]['after'], flush=True)
    trace = output/'development.jsonl.gz'
    ORIG.dump(trace, samples)
    atomic_json(output/'summary.json', {'stage': 'sgd_ungrounded_attribute_development', 'freeze': sha(seal),
                                        'development': sha(trace), 'family': family, 'views': report})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
