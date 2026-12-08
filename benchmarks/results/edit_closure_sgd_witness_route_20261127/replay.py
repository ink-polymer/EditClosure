"""Screen an all-noise address certificate on the frozen SGD response tables."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_witness_route as route
from benchmarks.results.edit_closure_sgd_request_act_20261127 import replay as former
from experiments.io import atomic_json, sha


ORIG, AUDIT, SCOPE = former.ORIG, former.AUDIT, former.SCOPE
BASE = 'frozen_route'
ARMS = (BASE, *route.MODES)
ROOT = Path(former.__file__).parent/'run'


def decompose(data, part, scope_lock, summary, locked):
    split, _, (_, initial, composed) = SCOPE.read_input(part)
    archive = former.prior.ROOT/f'{part}.jsonl.gz'
    expected = scope_lock['training_sha256'] if split == 'train' else summary['development_sha256']
    if sha(archive) != expected:
        raise ValueError('The original scoped tables changed')
    raw, _, release = AUDIT.RANK.read_split(data/split)
    expected_release = AUDIT.read(AUDIT.INPUTS['reader_freeze'])['datasets'][0 if split == 'train' else 1]
    if release != expected_release:
        raise ValueError('The raw dialogue release changed')
    dialogues = {(d.cluster, d.service): d for d in raw}
    for row in SCOPE.parent.load(archive):
        key = tuple(row['key'])
        turn = key[-1]
        dialogue = dialogues[key[:2]]
        visible = ORIG.SCAN.shared.masked(dialogue, turn)
        before, prior = initial.pop(key), composed.pop(key)
        history = row['history']
        if not history or history != before['history'] or history != prior['history']:
            raise ValueError(f'A legal read menu changed at {key}')
        protected = ORIG.previous.cue(prior, 'carrier') | ORIG.previous.cue(prior, 'preference')
        first = former.prior.provenance.proposals(visible, turn, history)[former.BASE]
        second = former.act.proposals(visible, turn, history)[locked['selected']]
        grid = former.state_grid(tuple(map(len, dialogue.domains)))
        tables = []
        for q, (slot, stamp) in enumerate(history):
            old = np.asarray(before['decoded'][str(q)][SCOPE.parent.ANCHOR])
            scoped = np.asarray(row['tables'][q][scope_lock['selected']])
            fixed = SCOPE.scope.responses(old, scoped, grid, slot, protected, first)
            table = SCOPE.scope.responses(old, fixed, grid, slot, protected, second)
            if not 0 <= stamp <= turn or len(table) != len(dialogue.domains[slot])-2:
                raise ValueError(f'An illegal response alphabet at {key}')
            tables.append(table)
        base = row['anchors'][scope_lock['route']]
        constraints = route.constraints(visible, turn)
        choices = {BASE: base, **route.choose(tables, grid, base, constraints, scope_lock['route_margin'])}

        # The truth and actual response index are used only after all selectors have acted.
        scores = [ORIG.score(table, row['label'], y) for table, y in zip(tables, row['reads'], strict=True)]
        covered = {BASE: True}
        for m, (claims, exact) in constraints.items():
            q = choices[m]
            reachable = np.isin(row['label'], np.union1d(tables[q], tables[base]))
            label_ok = route.allowed_states(grid[[row['label']]], claims, exact=exact)[0]
            covered[m] = bool(q == base or not reachable or label_ok)
        for m, q in choices.items():
            delta = np.asarray(scores[q])-scores[base]
            if covered[m] and any(ORIG.expect(delta, noise) < -SCOPE.EPS for noise in SCOPE.SCENARIOS):
                raise ValueError(f'A verified address lost on a covered state at {key}/{m}')
        yield {'key': row['key'], 'history': history, 'choices': choices, 'covered': covered,
               'claims': {m: sorted(claims.items()) for m, (claims, _) in constraints.items()}, 'scores': scores,
               'peers': {m: row['anchors'][m] for m in ORIG.PEERS if m in row['anchors']}}
    if initial or composed:
        raise ValueError('Some frozen frames were omitted')


def values(rows, method, scenario):
    scores = np.asarray([r['scores'][(r['choices'] | r['peers'])[method]] for r in rows])
    return ORIG.expect(scores, scenario)


def effects(rows, method):
    changed = [r for r in rows if r['choices'][method] != r['choices'][BASE]]
    clean = values(rows, method, 'clean')-values(rows, BASE, 'clean')
    noisy = values(rows, method, 'iid25')-values(rows, BASE, 'iid25')
    return {'frames': len(rows), 'switches': len(changed), 'switch_dialogues': len({r['key'][0] for r in changed}),
            'clean_regressions': int((clean < -SCOPE.EPS).sum()), 'uncovered_switches': sum(not r['covered'][method] for r in changed),
            'iid25_accuracy_pct': 100*float(values(rows, method, 'iid25').mean()),
            'iid25_gain_pp': 100*float(noisy.mean()), 'switch_services': dict(Counter(r['key'][1] for r in changed))}


def summarize(rows, family):
    tests = [(m, s, b) for m in ARMS for s in SCOPE.SCENARIOS for b in (BASE, *ORIG.PEERS) if m != BASE or b != BASE]
    diffs = np.column_stack([values(rows, m, s)-values(rows, b, s) for m, s, b in tests])
    diffs[np.abs(diffs) < SCOPE.EPS] = 0
    intervals, groups = AUDIT.REPLAY.archive.intervals(rows, diffs, family)
    return {'dialogues': groups, 'effects': {m: effects(rows, m) for m in ARMS},
            'paired_pp': {'/'.join(t): r.tolist() for t, r in zip(tests, intervals, strict=True)}}


def run(data, out):
    out.mkdir()
    scope_lock, summary = (AUDIT.read(former.prior.ROOT/f'{name}.json') for name in ('freeze', 'summary'))
    lock, last = (AUDIT.read(ROOT/f'{name}.json') for name in ('freeze', 'summary'))
    ledger = ROOT/'development.jsonl.gz'
    if (lock['rule'], lock['source'], last['freeze'], last['development_sha256']) != (
            sha(former.act.__file__), sha(former.__file__), sha(ROOT/'freeze.json'), sha(ledger)):
        raise ValueError('The parent request policy was changed')
    if lock['selected'] not in former.act.MODES:
        raise ValueError('An unrecognized request policy was frozen')
    split = AUDIT.read(AUDIT.INPUTS['calibrated'])
    train = list(decompose(data, 'training', scope_lock, summary, lock))
    full = {m: effects(train, m) for m in ARMS}
    if abs(full[BASE]['iid25_accuracy_pct']-lock['training'][lock['selected']]['iid25_accuracy_pct']) >= SCOPE.EPS:
        raise ValueError('The frozen training comparator changed')
    folds = []
    for f in split['folds']:
        held = [r for r in train if r['key'][1] in f['services']]
        if len(held) != f['original_frames']:
            raise ValueError('A held-service split changed')
        folds.append({'services': f['services'], 'effects': {m: effects(held, m) for m in ARMS}})
    admitted = [m for m in route.MODES if full[m]['iid25_gain_pp'] > SCOPE.EPS and not full[m]['clean_regressions']
                and not full[m]['uncovered_switches'] and all(f['effects'][m]['iid25_gain_pp'] >= -SCOPE.EPS for f in folds)]
    chosen = max(admitted, key=lambda m: full[m]['iid25_gain_pp'], default=BASE)
    freeze = out/'freeze.json'
    atomic_json(freeze, {'picked': chosen, 'admitted': admitted, 'effects': full, 'folds': folds,
                         'source': sha(__file__), 'policy': sha(route.__file__), 'before': sha(ROOT/'freeze.json'),
                         'margin': scope_lock['route_margin'], 'read_budget': 1})
    print('Train selection', chosen, full, flush=True)
    dev = list(decompose(data, 'development', scope_lock, summary, lock))
    old = ORIG.indexed(SCOPE.parent.load(ledger))
    for r in dev:
        expected = old.pop(tuple(r['key']))
        if (r['choices'][BASE], r['scores'], r['peers']) != (expected['anchor'], expected['scores'][lock['selected']], expected['peers']):
            raise ValueError('The former development scores or addresses changed')
    if old or len(dev) != 758:
        raise ValueError('The original development rows were omitted')
    seen = set(split['seen_services'])
    views = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    family = last['family']+len(views)*len(SCOPE.SCENARIOS)*(len(ARMS)*(1+len(ORIG.PEERS))-1)
    scores = out/'development.jsonl.gz'
    ORIG.dump(scores, dev)
    atomic_json(out/'summary.json', {'stage': 'archived_development_diagnostic', 'freeze': sha(freeze), 'family': family,
                                     'development': sha(scores), 'views': {g: summarize(rows, family) for g, rows in views.items()}})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
