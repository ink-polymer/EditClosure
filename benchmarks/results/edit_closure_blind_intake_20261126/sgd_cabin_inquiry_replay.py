"""Screen public cabin provenance against the last frozen SGD decoder."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_cabin_inquiry as cabin
from benchmarks.results.edit_closure_sgd_witness_route_20261127 import replay as previous
from experiments.io import atomic_json, sha


ORIG, AUDIT, SCOPE = previous.ORIG, previous.AUDIT, previous.SCOPE
ROUTE = Path(previous.__file__).with_name('final')
BASE = 'request_witness'
ARMS = (BASE, *cabin.MODES)


def freeze_inputs():
    root = previous.former.prior.ROOT
    scope, summary = (AUDIT.read(root/f'{x}.json') for x in ('freeze', 'summary'))
    act = AUDIT.read(previous.ROOT/'freeze.json')
    witness, recorded = (AUDIT.read(ROUTE/f'{x}.json') for x in ('freeze', 'summary'))
    if (witness['before'] != sha(previous.ROOT/'freeze.json') or recorded['freeze'] != sha(ROUTE/'freeze.json')
            or recorded['development'] != sha(ROUTE/'development.jsonl.gz') or witness['source'] != sha(previous.__file__)
            or witness['policy'] != sha(previous.route.__file__) or witness['picked'] not in previous.route.MODES):
        raise ValueError('Expected the frozen request-witness decoder')
    return scope, summary, act, witness, recorded


def compile_rows(data, part, frozen):
    scope, summary, act, witness, _ = frozen
    split, _, (_, initial, composed) = SCOPE.read_input(part)
    root = previous.former.prior.ROOT
    file = root/f'{part}.jsonl.gz'
    expected = scope['training_sha256'] if split == 'train' else summary['development_sha256']
    if sha(file) != expected:
        raise ValueError('A frozen response table changed')
    raw, _, receipt = AUDIT.RANK.read_split(data/split)
    if receipt != AUDIT.read(AUDIT.INPUTS['reader_freeze'])['datasets'][0 if split == 'train' else 1]:
        raise ValueError('The original SGD split changed')
    dialogues = {(d.cluster, d.service): d for d in raw}
    for row in SCOPE.parent.load(file):
        key = tuple(row['key'])
        turn = key[-1]
        visible = ORIG.SCAN.shared.masked(dialogues[key[:2]], turn)
        old, packet = initial.pop(key), composed.pop(key)
        history = row['history']
        if not history or history != old['history'] or history != packet['history']:
            raise ValueError('The original legal read menu changed')
        grid = previous.former.state_grid(tuple(map(len, visible.domains)))
        protected = ORIG.previous.cue(packet, 'carrier') | ORIG.previous.cue(packet, 'preference')
        inherited = previous.former.prior.provenance.proposals(visible, turn, history)[previous.former.BASE]
        acts = previous.former.act.proposals(visible, turn, history)[act['selected']]
        proposals = cabin.proposals(visible, turn, history)
        tables = {m: [] for m in ARMS}
        for q, (slot, _) in enumerate(history):
            before = np.asarray(old['decoded'][str(q)][SCOPE.parent.ANCHOR])
            scoped = np.asarray(row['tables'][q][scope['selected']])
            provenance = SCOPE.scope.responses(before, scoped, grid, slot, protected, inherited)
            updated = SCOPE.scope.responses(before, provenance, grid, slot, protected, acts)
            tables[BASE].append(updated)
            for mode, rules in proposals.items():
                amended = SCOPE.scope.responses(before, updated, grid, slot, protected, rules)
                diff = grid[amended] != grid[before]
                if diff[:, slot].any() or (diff.sum(axis=1) > 1).any():
                    raise ValueError('The amendment changed the paid field or more than one unread slot')
                tables[mode].append(amended)
        reference = row['anchors'][scope['route']]
        routed = previous.route.choose(tables[BASE], grid, reference, previous.route.constraints(visible, turn), scope['route_margin'])
        scores = {m: [ORIG.score(table, row['label'], y) for table, y in zip(arms, row['reads'], strict=True)]
                  for m, arms in tables.items()}
        missing = {m: not any(np.any(t == row['label']) for t in arms) for m, arms in tables.items()}
        yield {'key': row['key'], 'selected': routed[witness['picked']], 'history': history,
               'peers': {m: row['anchors'][m] for m in ORIG.PEERS if m in row['anchors']}, 'scores': scores, 'missing': missing}
    if initial or composed:
        raise ValueError('Some original rows were omitted')


def values(rows, method, scenario, peer=None):
    score = np.asarray([r['scores'][method][r['selected'] if peer is None else r['peers'][peer]] for r in rows])
    return ORIG.expect(score, scenario)


def effects(rows, method):
    before, after = (values(rows, m, 'iid25') for m in (BASE, method))
    clean = values(rows, method, 'clean')-values(rows, BASE, 'clean')
    return {'frames': len(rows), 'iid25_pct': 100*float(after.mean()), 'gain_pp': 100*float((after-before).mean()),
            'clean_repairs': int((clean > 0).sum()), 'clean_regressions': int((clean < 0).sum()),
            'missing': sum(r['missing'][method] for r in rows)}


def run(data, out):
    frozen = freeze_inputs()
    witness, previous_summary = frozen[-2:]
    split = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(compile_rows(data, 'training', frozen))
    train_effects = {m: effects(train, m) for m in ARMS}
    folds = [{'services': f['services'], 'effects': {m: effects([r for r in train if r['key'][1] in f['services']], m) for m in ARMS}}
             for f in split['folds']]
    if len(train) != 5629 or any(next(iter(r['effects'].values()))['frames'] != f['original_frames']
                                 for r, f in zip(folds, split['folds'], strict=True)):
        raise ValueError('An original held-service fold changed')
    admitted = [m for m in cabin.MODES if train_effects[m]['gain_pp'] > SCOPE.EPS and not train_effects[m]['clean_regressions']
                and all(f['effects'][m]['gain_pp'] >= -SCOPE.EPS for f in folds)]
    selected = max(admitted, key=lambda m: train_effects[m]['gain_pp'], default=BASE)
    out.mkdir()
    lock = out/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'rule': sha(cabin.__file__), 'parent': sha(ROUTE/'freeze.json'),
                       'training': train_effects, 'folds': folds, 'selected': selected, 'admitted': admitted, 'read_budget': 1})
    print('Training', selected, train_effects, flush=True)
    dev = list(compile_rows(data, 'development', frozen))
    previous_rows = ORIG.indexed(SCOPE.parent.load(ROUTE/'development.jsonl.gz'))
    for r in dev:
        old = previous_rows.pop(tuple(r['key']))
        if (r['history'], r['selected'], r['scores'][BASE], r['peers']) != (old['history'], old['choices'][witness['picked']], old['scores'], old['peers']):
            raise ValueError('The original development response scores or routes changed')
    if previous_rows or len(dev) != 758:
        raise ValueError('The original development roster changed')
    seen = set(split['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    comparisons = [(m, scenario, p) for m in ARMS for scenario in SCOPE.SCENARIOS for p in ('previous', *ORIG.PEERS)
                   if m != BASE or p != 'previous']
    family = previous_summary['family'] + len(views)*len(comparisons)
    report = {}
    for name, rows in views.items():
        diffs = np.column_stack([values(rows, m, s) - (values(rows, BASE, s) if p == 'previous' else values(rows, m, s, p))
                                 for m, s, p in comparisons])
        diffs[np.abs(diffs) < SCOPE.EPS] = 0.
        bands, groups = AUDIT.REPLAY.archive.intervals(rows, diffs, family)
        report[name] = {'dialogues': groups, 'effects': {m: effects(rows, m) for m in ARMS},
                        'paired_pp': {'/'.join(k): b.tolist() for k, b in zip(comparisons, bands, strict=True)}}
        print(name, report[name]['effects'], flush=True)
    ledger = out/'development.jsonl.gz'
    ORIG.dump(ledger, dev)
    atomic_json(out/'summary.json', {'stage': 'sgd_cabin_inquiry_development', 'freeze': sha(lock), 'family': family,
                                     'development': sha(ledger), 'views': report})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
