"""Screen public SGD read certificates against the frozen cabin-inquiry decoder."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_sgd_public_receipt_route as route
from experiments.io import atomic_json, sha
from . import sgd_cabin_inquiry_replay as previous


ORIG, AUDIT, SCOPE = previous.ORIG, previous.AUDIT, previous.SCOPE
WITNESS = previous.previous
BASE = 'cabin_inquiry'
ARMS = (BASE, *route.MODES)
SOURCE = artifact_path(__file__).with_name('sgd-cabin-inquiry')


def rows(data, part, frozen, cabin):
    scope, summary, act, witness, _ = frozen
    split, _, (_, initial, composed) = SCOPE.read_input(part)
    path = WITNESS.former.prior.ROOT/f'{part}.jsonl.gz'
    expected = scope['training_sha256'] if split == 'train' else summary['development_sha256']
    if sha(path) != expected:
        raise ValueError('The original SGD response tables changed')
    raw, _, receipt = AUDIT.RANK.read_split(data/split)
    if receipt != AUDIT.read(AUDIT.INPUTS['reader_freeze'])['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The original raw SGD split changed')
    original = {(d.cluster, d.service): d for d in raw}
    for row in SCOPE.parent.load(path):
        key = tuple(row['key'])
        turn = key[-1]
        visible = ORIG.SCAN.shared.masked(original[key[:2]], turn)
        old, source = initial.pop(key), composed.pop(key)
        history = row['history']
        if not history or history != source['history'] or history != old['history']:
            raise ValueError('The legal read menu changed')
        grid = WITNESS.former.state_grid(tuple(map(len, visible.domains)))
        protected = ORIG.previous.cue(source, 'carrier') | ORIG.previous.cue(source, 'preference')
        quantities = WITNESS.former.prior.provenance.proposals(visible, turn, history)[WITNESS.former.BASE]
        acts = WITNESS.former.act.proposals(visible, turn, history)[act['selected']]
        inquiries = previous.cabin.proposals(visible, turn, history)[cabin['selected']]
        before_cabin, tables = [], []
        for q, (slot, _) in enumerate(history):
            before = np.asarray(old['decoded'][str(q)][SCOPE.parent.ANCHOR])
            scoped = np.asarray(row['tables'][q][scope['selected']])
            provenance = SCOPE.scope.responses(before, scoped, grid, slot, protected, quantities)
            updated = SCOPE.scope.responses(before, provenance, grid, slot, protected, acts)
            before_cabin.append(updated)
            tables.append(SCOPE.scope.responses(before, updated, grid, slot, protected, inquiries))
        reference = WITNESS.route.choose(before_cabin, grid, row['anchors'][scope['route']], WITNESS.route.constraints(visible, turn),
                                         scope['route_margin'])[witness['picked']]
        claims, support = route.evidence(visible, turn, history)
        selected = {BASE: reference, **route.choose(tables, grid, history, reference, claims, support, scope['route_margin'])}
        # The factual labels and readings enter only after the public choices.
        target = row['label']
        readings = row['reads']
        scores = [ORIG.score(t, target, y) for t, y in zip(tables, readings, strict=True)]
        covered = {}
        for mode, q in selected.items():
            old_and_new = np.union1d(tables[reference], tables[q])
            state_ok = target not in old_and_new or all(grid[target, i] == v for i, v in claims.items())
            receipt_ok = mode != 'uniform_and_rotation' or all(
                support.get(tuple(history[i]), readings[i]+2) == readings[i]+2 for i in (reference, q))
            covered[mode] = q == reference or bool(state_ok and receipt_ok)
            delta = np.asarray(scores[q])-scores[reference]
            if covered[mode] and any(ORIG.expect(delta, noise) < -SCOPE.EPS for noise in SCOPE.SCENARIOS):
                raise ValueError(f'A covered certificate lost at {key}/{mode}')
        yield {'key': row['key'], 'history': history, 'choices': selected, 'covered': covered, 'scores': scores,
               'peers': {m: row['anchors'][m] for m in ORIG.PEERS if m in row['anchors']},
               'claims': sorted(claims.items()), 'receipt_support': [[*q, value] for q, value in sorted(support.items())]}
    if initial or composed:
        raise ValueError('Some original frames were omitted')


def values(rows, method, noise):
    return WITNESS.values(rows, method, noise)


def effects(rows, method):
    clean, noisy = [values(rows, method, s)-values(rows, BASE, s) for s in ('clean', 'iid25')]
    switched = [r for r in rows if r['choices'][method] != r['choices'][BASE]]
    return {'frames': len(rows), 'switches': len(switched), 'switch_dialogues': len({r['key'][0] for r in switched}),
            'iid25_pct': 100*float(values(rows, method, 'iid25').mean()), 'gain_pp': 100*float(noisy.mean()),
            'clean_regressions': int((clean < -SCOPE.EPS).sum()), 'uncovered_switches': sum(not r['covered'][method] for r in switched)}


def run(data, output):
    frozen = previous.freeze_inputs()
    lock, summary = (AUDIT.read(SOURCE/f'{f}.json') for f in ('freeze', 'summary'))
    ledger = SOURCE/'development.jsonl.gz'
    if (lock['source'] != sha(previous.__file__) or lock['rule'] != sha(previous.cabin.__file__)
            or summary['freeze'] != sha(SOURCE/'freeze.json') or summary['development'] != sha(ledger)
            or lock['selected'] not in previous.cabin.MODES):
        raise ValueError('The cabin-inquiry decoder or ledger changed')
    split = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(rows(data, 'training', frozen, lock))
    full = {m: effects(train, m) for m in ARMS}
    folds = [{'services': f['services'], 'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m) for m in ARMS}}
             for f in split['folds']]
    if len(train) != 5629 or abs(full[BASE]['iid25_pct']-lock['training'][lock['selected']]['iid25_pct']) > SCOPE.EPS:
        raise ValueError('The original training baseline changed')
    admitted = [m for m in route.MODES if full[m]['gain_pp'] > SCOPE.EPS and not full[m]['clean_regressions']
                and not full[m]['uncovered_switches'] and all(f['effects'][m]['gain_pp'] >= -SCOPE.EPS for f in folds)]
    chosen = max(admitted, key=lambda m: full[m]['gain_pp'], default=BASE)
    output.mkdir()
    freeze = output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(route.__file__), 'parent': sha(SOURCE/'freeze.json'),
                         'selected': chosen, 'admitted': admitted, 'effects': full, 'folds': folds,
                         'margin': frozen[0]['route_margin'], 'read_budget': 1})
    print('Training', chosen, full, flush=True)
    expected = ORIG.indexed(SCOPE.parent.load(ledger))
    dev = list(rows(data, 'development', frozen, lock))
    for item in dev:
        base = expected.pop(tuple(item['key']))
        if (item['history'], item['choices'][BASE], item['scores'], item['peers']) != (
                base['history'], base['selected'], base['scores'][lock['selected']], base['peers']):
            raise ValueError('The frozen development scores or addresses changed')
    if expected or len(dev) != 758:
        raise ValueError('The development frame set changed')
    seen = set(split['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    tests = [(m, s, p) for m in ARMS for s in SCOPE.SCENARIOS for p in (BASE, *ORIG.PEERS) if m != BASE or p != BASE]
    family = summary['family'] + len(views)*len(tests)
    reports = {}
    for group, frames in views.items():
        deltas = np.column_stack([values(frames, m, s)-values(frames, p, s) for m, s, p in tests])
        deltas[np.abs(deltas) < SCOPE.EPS] = 0.
        bands, dialogues = AUDIT.REPLAY.archive.intervals(frames, deltas, family)
        reports[group] = {'dialogues': dialogues, 'effects': {m: effects(frames, m) for m in ARMS},
                          'paired_pp': {'/'.join(k): b.tolist() for k, b in zip(tests, bands, strict=True)}}
        print(group, reports[group]['effects'], flush=True)
    scores = output/'development.jsonl.gz'
    ORIG.dump(scores, dev)
    atomic_json(output/'summary.json', {'stage': 'sgd_public_receipt_route_development', 'freeze': sha(freeze),
                                         'family': family, 'development': sha(scores), 'views': reports})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
