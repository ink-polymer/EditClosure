"""Verify independent flight edits compose on the original single-read response tables."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_fresh_dialogue_gate as gate
from benchmarks import edit_closure_sgd_carrier_composition as policy
from experiments.io import atomic_json, sha
from . import sgd_ungrounded_attribute_replay as prior


BOOKING, CARRIER = prior.BOOKING, prior.CARRIER
AUDIT, ORIG, SCOPE = prior.AUDIT, prior.ORIG, prior.SCOPE
ROOT = Path(prior.__file__).with_name('sgd-ungrounded-attributes')
BASE, MODE = 'ungrounded_attributes', 'carrier_composition'


def rows(data, part, booking, carrier, selector, attribute):
    recipe = BOOKING.parent.parent
    frozen = recipe.parent.previous.freeze_inputs()
    cabin = AUDIT.read(recipe.parent.SOURCE/'freeze.json')
    receipt = AUDIT.read(recipe.ROOT/'freeze.json')
    _, _, (_, anchors, composed) = SCOPE.read_input(part)
    respond = BOOKING.parent.policy.responses
    for dialogue, frame, grid, tables, old in BOOKING.compile_rows(data, part, frozen, cabin, receipt):
        key, history = tuple(frame['key']), frame['history']
        initial, packet = anchors.pop(key), composed.pop(key)
        prior_evidence = BOOKING.policy.evidence(dialogue, key[-1], history)[booking['selected']]
        selected = BOOKING.policy.decide(tables, grid, history, old, booking['margin'], *prior_evidence)
        prior_edits = CARRIER.policy.proposals(dialogue, key[-1], history)[carrier['selected']]
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        before = [np.asarray(initial['decoded'][str(q)][SCOPE.parent.ANCHOR]) for q in range(len(history))]
        paid = [slot for slot, _ in history]
        first = [respond(a, b, grid, i, protected, prior_edits) for a, b, i in zip(before, tables, paid, strict=True)]
        facts = prior.prior.policy.evidence(dialogue, key[-1], history)[selector['selected']]
        chosen, _, _ = prior.prior.policy.route(first, grid, history, selected, selector['margin'], facts, prior_evidence)
        attribute_edits = prior.policy.proposals(dialogue, key[-1], history)[attribute['selected']]
        base = [respond(a, b, grid, i, protected, attribute_edits) for a, b, i in zip(before, first, paid, strict=True)]
        edits = policy.proposals(dialogue, key[-1], history)
        new = [policy.compose(a, b, grid, i, protected, edits) for a, b, i in zip(before, base, paid, strict=True)]
        target, observed = frame['label'], frame['reads']
        yield {'key': list(key), 'history': history, 'chosen': chosen, 'endpoints': 0,
               'peers': {m: frame['anchors'][m] for m in ORIG.PEERS if m in frame['anchors']},
               'scores': {m: [ORIG.score(t, target, y) for t, y in zip(ts, observed, strict=True)]
                          for m, ts in ((BASE, base), (MODE, new))},
               'claim': bool(edits), 'claim_conflict': any(e.value != grid[target, e.slot] for e in edits),
               'paired_writes': int(np.count_nonzero(new[chosen] != base[chosen])),
               'all_responses_unreachable': {m: not any(target in t for t in panel)
                                             for m, panel in ((BASE, base), (MODE, new))}}
    if anchors or composed:
        raise ValueError('The frozen SGD roster changed')


def effects(batch):
    values = prior.values
    old, new = (values(batch, mode, 'clean') for mode in (BASE, MODE))
    old_iid, new_iid = (values(batch, mode, 'iid25') for mode in (BASE, MODE))
    return {'frames': len(batch), 'clean_before_pct': 100*float(old.mean()), 'clean_after_pct': 100*float(new.mean()),
            'iid25_before_pct': 100*float(old_iid.mean()), 'iid25_after_pct': 100*float(new_iid.mean()),
            'iid25_gain_pp': 100*float((new_iid-old_iid).mean()), 'clean_repairs': int((new > old).sum()),
            'clean_regressions': int((new < old).sum()), 'claims': sum(r['claim'] for r in batch),
            'claim_conflicts': sum(r['claim_conflict'] for r in batch),
            'paired_writes': sum(r['paired_writes'] for r in batch),
            'unreachable': {m: sum(r['all_responses_unreachable'][m] for r in batch) for m in (BASE, MODE)}}


def run(data, output):
    base, ledger = ROOT/'freeze.json', ROOT/'development.jsonl.gz'
    attribute, summary = AUDIT.read(base), AUDIT.read(ROOT/'summary.json')
    selector_path = prior.ROOT/'freeze.json'
    selector = AUDIT.read(selector_path)
    carrier = AUDIT.read(prior.prior.ROOT/'freeze.json')
    booking = AUDIT.read(CARRIER.ROOT/'freeze.json')
    if (attribute['source'] != sha(prior.__file__) or attribute['policy'] != sha(prior.policy.__file__)
            or attribute['parent'] != sha(selector_path) or attribute['read_budget'] != 1
            or summary['freeze'] != sha(base) or summary['development'] != sha(ledger)):
        raise ValueError('The frozen attribute rule changed')
    cuts = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', booking, carrier, selector, attribute))
    training = effects(train)
    folds = [{'services': f['services'], 'effects': effects([r for r in train if r['key'][1] in f['services']])}
             for f in cuts['folds']]
    if (len(train) != 5629 or abs(training['iid25_before_pct']-attribute['training'][attribute['selected']]['iid25_pct']) > SCOPE.EPS
            or any(f['effects']['frames'] != r['original_frames'] for f, r in zip(folds, cuts['folds'], strict=True))):
        raise ValueError('The frozen training roster or accuracy changed')
    admitted = (training['claims'] > 0 and not training['claim_conflicts'] and not training['clean_regressions']
                and all(f['effects']['iid25_gain_pp'] >= -SCOPE.EPS for f in folds))
    selected = MODE if admitted else BASE
    print('training', selected, training, flush=True)
    output.mkdir()
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'policy': sha(policy.__file__), 'parent': sha(base),
                       'dependencies': {m.__name__: sha(m.__file__) for m in (policy.requests, policy.carrier, policy.unread)},
                       'read_budget': 1, 'selected': selected, 'admitted': admitted, 'training': training, 'folds': folds})
    dev = list(rows(data, 'development', booking, carrier, selector, attribute))
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    for r in dev:
        old = expected.pop(tuple(r['key']))
        if (r['history'], r['chosen'], r['scores'][BASE], r['peers']) != (
                old['history'], old['chosen'], old['scores'][attribute['selected']], old['peers']):
            raise ValueError('The frozen old development response or address changed')
    if expected or len(dev) != 758:
        raise ValueError('The development roster changed')
    seen = set(cuts['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    controls = (BASE, *ORIG.PEERS)
    family = summary['family'] + len(views)*len(SCOPE.SCENARIOS)*len(controls)
    report = {}
    for name, batch in views.items():
        scenarios = {}
        for noise in SCOPE.SCENARIOS:
            points = np.column_stack([prior.values(batch, selected, noise), prior.values(batch, BASE, noise),
                                      *(prior.values(batch, selected, noise, peer) for peer in ORIG.PEERS)])
            scenarios[noise] = gate.comparisons(batch, points[:, :, None], {'metrics': ['state'], 'controls': controls}, family)['state']
        report[name] = {'effects': effects(batch), 'scenarios': scenarios}
        print(name, report[name]['effects'], flush=True)
    trace = output/'development.jsonl.gz'
    ORIG.dump(trace, dev)
    atomic_json(output/'summary.json', {'stage': 'sgd_carrier_composition_development', 'freeze': sha(lock),
                                        'development': sha(trace), 'family': family, 'views': report})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
