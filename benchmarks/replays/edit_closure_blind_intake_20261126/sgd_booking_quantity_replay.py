"""Screen public booking-count updates with the frozen composed decoder and addresses."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_booking_quantities as policy
from experiments.io import atomic_json, sha
from . import sgd_carrier_composition_replay as prior


BOOKING, AUDIT, ORIG, SCOPE = prior.BOOKING, prior.AUDIT, prior.ORIG, prior.SCOPE
ROOT = Path(prior.__file__).with_name('sgd-carrier-composition')
BASE = prior.MODE


def rows(data, part, booking, carrier, selector, attribute, modes):
    inherited = BOOKING.parent.parent
    frozen = inherited.parent.previous.freeze_inputs()
    cabin = AUDIT.read(inherited.parent.SOURCE/'freeze.json')
    receipt = AUDIT.read(inherited.ROOT/'freeze.json')
    _, _, (_, anchors, composed) = SCOPE.read_input(part)
    respond = BOOKING.parent.policy.responses
    for d, r, grid, tables, old in BOOKING.compile_rows(data, part, frozen, cabin, receipt):
        key, history = tuple(r['key']), r['history']
        initial, packet = anchors.pop(key), composed.pop(key)
        previous = BOOKING.policy.evidence(d, key[-1], history)[booking['selected']]
        selected = BOOKING.policy.decide(tables, grid, history, old, booking['margin'], *previous)
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        before = [np.asarray(initial['decoded'][str(q)][SCOPE.parent.ANCHOR]) for q in range(len(history))]
        paid = [i for i, _ in history]
        carrier_edits = prior.CARRIER.policy.proposals(d, key[-1], history)[carrier['selected']]
        first = [respond(a, b, grid, i, protected, carrier_edits) for a, b, i in zip(before, tables, paid, strict=True)]
        facts = prior.prior.prior.policy.evidence(d, key[-1], history)[selector['selected']]
        chosen, _, _ = prior.prior.prior.policy.route(first, grid, history, selected, selector['margin'], facts, previous)
        removed = prior.prior.policy.proposals(d, key[-1], history)[attribute['selected']]
        filtered = [respond(a, b, grid, i, protected, removed) for a, b, i in zip(before, first, paid, strict=True)]
        accepted = prior.policy.proposals(d, key[-1], history)
        base = [prior.policy.compose(a, b, grid, i, protected, accepted)
                for a, b, i in zip(before, filtered, paid, strict=True)]
        proposed = policy.proposals(d, key[-1], history)
        panels = {BASE: base, **{m: [policy.apply(a, b, grid, i, protected, proposed[m])
                                    for a, b, i in zip(before, base, paid, strict=True)] for m in modes}}
        target, observed = r['label'], r['reads']
        yield {'key': list(key), 'history': history, 'chosen': chosen, 'endpoints': 0,
               'peers': {m: r['anchors'][m] for m in ORIG.PEERS if m in r['anchors']},
               'scores': {m: [ORIG.score(t, target, y) for t, y in zip(ts, observed, strict=True)]
                          for m, ts in panels.items()},
               'unreachable': {m: not any(target in t for t in ts) for m, ts in panels.items()},
               'evidence': {m: {'claims': len(proposed[m]),
                                'conflicts': sum(int(grid[target, e.slot] != e.value) for e in proposed[m]),
                                'changed_responses': int(np.count_nonzero(panels[m][chosen] != base[chosen]))}
                            for m in modes}}
    if anchors or composed:
        raise ValueError('The frozen SGD roster changed')


def values(batch, decoder, noise, peer=None):
    return prior.prior.values(batch, decoder, noise, peer)


def effects(batch, mode):
    clean = values(batch, mode, 'clean')
    change = clean-values(batch, BASE, 'clean')
    noisy = values(batch, mode, 'iid25')
    evidence = [r['evidence'][mode] for r in batch] if mode != BASE else []
    return {'frames': len(batch), 'clean_pct': 100*float(clean.mean()), 'iid25_pct': 100*float(noisy.mean()),
            'clean_repairs': int((change > 0).sum()), 'clean_regressions': int((change < 0).sum()),
            'iid25_gain_pp': 100*float((noisy-values(batch, BASE, 'iid25')).mean()),
            'unreachable': sum(r['unreachable'][mode] for r in batch),
            **{k: sum(e[k] for e in evidence) for k in ('claims', 'conflicts', 'changed_responses')}}


def run(data, output):
    base, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    comp, summary = AUDIT.read(base), AUDIT.read(ROOT/'summary.json')
    attribute_path, selector_path = prior.ROOT/'freeze.json', prior.prior.ROOT/'freeze.json'
    attribute, selector = AUDIT.read(attribute_path), AUDIT.read(selector_path)
    carrier = AUDIT.read(prior.prior.prior.ROOT/'freeze.json')
    booking = AUDIT.read(prior.CARRIER.ROOT/'freeze.json')
    if (comp['source'] != sha(prior.__file__) or comp['policy'] != sha(prior.policy.__file__)
            or comp['parent'] != sha(attribute_path) or comp['selected'] != BASE or comp['read_budget'] != 1
            or summary['freeze'] != sha(base) or summary['development'] != sha(ledger)):
        raise ValueError('The frozen carrier composition changed')
    cuts = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', booking, carrier, selector, attribute, policy.MODES))
    modes = (BASE, *policy.MODES)
    training = {m: effects(train, m) for m in modes}
    folds = [{'services': f['services'], 'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m)
                                                    for m in modes}} for f in cuts['folds']]
    if (len(train) != 5629 or abs(training[BASE]['iid25_pct']-comp['training']['iid25_after_pct']) > SCOPE.EPS
            or any(f['effects'][BASE]['frames'] != r['original_frames'] for f, r in zip(folds, cuts['folds'], strict=True))):
        raise ValueError('The original training score or roster changed')
    admitted = [m for m in policy.MODES if training[m]['claims'] and not training[m]['conflicts']
                and not training[m]['clean_regressions']
                and all(f['effects'][m]['iid25_gain_pp'] >= -SCOPE.EPS for f in folds)]
    selected = 'both' if len(admitted) == len(policy.MODES) else next((m for m in policy.MODES[:2] if m in admitted), BASE)
    print('training', selected, training, flush=True)
    output.mkdir()
    freeze = output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'parent': sha(base),
                         'dependencies': {m.__name__: sha(m.__file__) for m in (policy.revisions, policy.quantity, policy.unread)},
                         'read_budget': 1, 'selected': selected, 'admitted': admitted, 'training': training, 'folds': folds})
    samples = list(rows(data, 'development', booking, carrier, selector, attribute, () if selected == BASE else (selected,)))
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    for r in samples:
        previous = expected.pop(tuple(r['key']))
        if (r['history'], r['chosen'], r['scores'][BASE], r['peers']) != (
                previous['history'], previous['chosen'], previous['scores'][BASE], previous['peers']):
            raise ValueError('The frozen development address or score changed')
    if expected or len(samples) != 758:
        raise ValueError('The original development roster changed')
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
    atomic_json(output/'summary.json', {'stage': 'sgd_booking_quantity_development', 'freeze': sha(freeze),
                                        'development': sha(trace), 'family': family, 'views': report})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
