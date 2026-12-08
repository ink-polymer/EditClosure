"""Screen scoped quantity writes on frozen legal SGD responses."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_quantity_scope as scope
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_count_revisions_20261127 import replay as parent
from experiments.io import atomic_json, sha


BASE = 'confirmed_overwrite'
METHODS = (BASE, parent.BASE, 'scoped_overwrite', *scope.MODES)
SCENARIOS = tuple(parent.ORIG.noise.SCENARIOS)
EPS = parent.ORIG.EPS


def read_input(part):
    case = 'train' if part == 'training' else 'dev'
    roots = [Path(m.__file__).parent/d for m, d in ((parent, 'run'), (parent.before, 'final'), (parent.ORIG, 'run'))]
    files = [root/f'{part}.jsonl.gz' for root in roots]
    locks = [root/'freeze.json' for root in roots]
    receipts = [parent.AUDIT.read(path) for path in locks]
    expected = [receipt['training'] for receipt in receipts]
    if part == 'development':
        expected = [parent.AUDIT.read(root/'summary.json')[key] for root, key in zip(
            roots, ('development', 'dev', 'development'), strict=True)]
    if [sha(path) for path in files] != expected or receipts[0]['selected'] != BASE:
        raise ValueError(f'An original quantity input changed in {part}')
    return case, expected, [parent.ORIG.indexed(parent.load(path)) for path in files]


def public(dialogue, turn, original, tables, old):
    states = state_grid(tuple(map(len, dialogue.domains)))
    proposals = scope.supports(dialogue, turn)
    protected = parent.ORIG.previous.cue(original, 'carrier') | parent.ORIG.previous.cue(original, 'preference')
    result = []
    for q, (slot, at) in enumerate(original['history']):
        before = np.asarray(old['decoded'][str(q)][parent.ANCHOR])
        current = np.asarray(tables[str(q)][BASE])
        if not 0 <= at <= turn or len(before) != len(dialogue.domains[slot])-2:
            raise ValueError('The legal one-read alphabet changed')
        revised = {m: scope.responses(before, current, states, slot, protected, rules)
                   for m, rules in proposals.items()}
        for cells in revised.values():
            delta = states[cells] != states[before]
            if np.any(delta[:, slot]) or np.any(delta.sum(axis=1) > 1):
                raise ValueError('An extra quantity write changed a paid slot or wrote two unread slots')
        result.append({**{m: tables[str(q)][m] for m in METHODS if m in tables[str(q)]},
                       **{m: arr.tolist() for m, arr in revised.items()}})
    return result, {m: [(edit.slot, edit.value) for edit in edits] for m, edits in proposals.items()}


def collect(data, part):
    case, digests, (current, past, composition) = read_input(part)
    dialogues, _, release = parent.AUDIT.RANK.read_split(data/case)
    reader = parent.AUDIT.read(parent.AUDIT.INPUTS['reader_freeze'])
    if release != reader['datasets'][0 if part == 'training' else 1]:
        raise ValueError('The original training or development release changed')
    native = {(d.cluster, d.service): d for d in dialogues}
    rows = []
    for key, frame in current.items():
        original, old = composition.pop(key), past.pop(key)
        if frame['history'] != original['history'] or frame['history'] != old['history']:
            raise ValueError(f'The legal address menu changed at {key}')
        d, turn = native[key[:2]], key[2]
        safe = parent.ORIG.SCAN.shared.masked(d, turn)
        compiled = public(safe, turn, original, frame['tables'], old)
        tables, scopes = compiled
        if len(rows) < 8:
            blank = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call))
                                          for t in d.turns))
            if compiled != public(parent.ORIG.SCAN.shared.masked(blank, turn), turn, original, frame['tables'], old):
                raise ValueError('A public quantity write depended on a hidden value')
        # Only the scoring half reads labels and factual history values.
        dimensions = tuple(map(len, d.domains))
        target = int(np.ravel_multi_index(d.turns[turn].reference, dimensions))
        reads = [d.domains[slot].index(d.turns[at].earlier_call[d.slots[slot]])-2 for slot, at in frame['history']]
        if target != frame['label'] or reads != frame['readings']:
            raise ValueError('Original labels or factual historical responses changed')
        scores = {m: [parent.ORIG.score(t[m], target, y) for t, y in zip(tables, reads, strict=True)] for m in METHODS}
        if any(scores[m] != frame['score'][m] for m in (BASE, parent.BASE, 'scoped_overwrite')):
            raise ValueError('An original one-read comparator changed')
        rows.append({'key': list(key), 'history': frame['history'], 'anchors': frame['anchors'], 'reads': reads,
                     'label': target, 'tables': tables, 'scores': scores, 'dimensions': dimensions, 'scopes': scopes})
    if past or composition:
        raise ValueError('Some original response tables were omitted')
    return rows, {'tables_from': digests, 'dataset': release}


def effects(rows):
    def delta(r, method):
        return np.asarray(r['scores'][method])-r['scores'][BASE]

    by_method = {}
    for method in METHODS[1:]:
        values = [delta(r, method) for r in rows]
        chosen = np.asarray([v[r['anchors'][parent.ANCHOR]] for r, v in zip(rows, values, strict=True)])
        all_addresses = np.concatenate(values)
        by_method[method] = {'iid25_gain_pp': float(100*parent.ORIG.expect(chosen, 'iid25').mean()),
                             'clean_repairs': int((chosen[:, 0] > 0).sum()),
                             'clean_regressions': int((chosen[:, 0] < 0).sum()),
                             'all_address_repairs': int((all_addresses[:, 0] > 0).sum()),
                             'all_address_regressions': int((all_addresses[:, 0] < 0).sum())}
    return by_method


def vector(rows, method, scenario, route=parent.ANCHOR):
    values = np.asarray([r['scores'][method][r['anchors'][route]] for r in rows])
    return parent.ORIG.expect(values, scenario)


def add_routes(rows, decoder):
    for r in rows:
        ref = r['anchors'][parent.ANCHOR]
        tables = [np.asarray(t[decoder]) for t in r['tables']]
        choices = scope.choose_routes(tables, r['dimensions'], ref, r['scopes'], parent.ORIG.MARGIN)
        # Check the certificate using the private target after selecting addresses.
        state = np.unravel_index(r['label'], r['dimensions'])
        constraints = dict(zip(scope.ROUTES, ((), r['scopes']['default_one'], r['scopes']['later_corroboration']), strict=True))
        r['outside_scope'] = {}
        for method, q in choices.items():
            valid = all(state[i] == v for i, v in constraints[method])
            r['outside_scope'][method] = q != ref and not valid
            delta = np.asarray(r['scores'][decoder][q])-r['scores'][decoder][ref]
            if valid and any(parent.ORIG.expect(delta, label) < -EPS for label in SCENARIOS):
                raise ValueError('A covered state violated the finite-alphabet read certificate')
        r['anchors'].update(choices)


def route_effects(rows, decoder):
    iid25 = vector(rows, decoder, 'iid25')
    clean = vector(rows, decoder, 'clean')
    return {m: {'switches': sum(r['anchors'][m] != r['anchors'][parent.ANCHOR] for r in rows),
                'outside_scope': sum(r['outside_scope'][m] for r in rows),
                'iid25_gain_pp': float(100*(vector(rows, decoder, 'iid25', m)-iid25).mean()),
                'clean_repairs': int((vector(rows, decoder, 'clean', m) > clean).sum()),
                'clean_regressions': int((vector(rows, decoder, 'clean', m) < clean).sum())}
            for m in scope.ROUTES}


def screen(training, folds):
    full = effects(training)
    held = []
    for fold in folds:
        rows = [r for r in training if r['key'][1] in fold['services']]
        if len(rows) != fold['original_frames']:
            raise ValueError('The original held-service partition changed')
        held.append({'services': fold['services'], 'effects': effects(rows)})
    admitted = [m for m in scope.MODES if full[m]['iid25_gain_pp'] > EPS and not full[m]['clean_regressions']
                and all(f['effects'][m]['iid25_gain_pp'] >= -EPS for f in held)]
    selected = max(admitted, key=lambda m: full[m]['iid25_gain_pp'], default=BASE)
    add_routes(training, selected)
    route = route_effects(training, selected)
    for fold in held:
        fold['route_effects'] = route_effects([r for r in training if r['key'][1] in fold['services']], selected)
    eligible = [m for m, item in route.items() if item['iid25_gain_pp'] > EPS and not item['clean_regressions']
                and not item['outside_scope'] and all(f['route_effects'][m]['iid25_gain_pp'] >= -EPS for f in held)]
    picked = max(eligible, key=lambda m: route[m]['iid25_gain_pp'], default=parent.ANCHOR)
    return {'selected': selected, 'admitted': admitted, 'training': full, 'folds': held, 'read_budget': 1,
            'route': picked, 'route_admitted': eligible, 'route_training': route, 'route_margin': parent.ORIG.MARGIN}


def summarize(rows, selected, route, family):
    probes = [(m, s, BASE) for m in METHODS[1:] for s in SCENARIOS]
    probes.extend((selected, s, peer) for s in SCENARIOS for peer in parent.ORIG.PEERS)
    differences = [vector(rows, m, s)-vector(rows, m if peer != BASE else BASE, s, parent.ANCHOR if peer == BASE else peer)
                   for m, s, peer in probes]
    route_probes = [(m, s, parent.ANCHOR) for m in scope.ROUTES for s in SCENARIOS]
    route_probes.extend((route, s, peer) for s in SCENARIOS for peer in parent.ORIG.PEERS)
    differences.extend(vector(rows, selected, s, m)-vector(rows, selected, s, peer) for m, s, peer in route_probes)
    contrasts = np.column_stack(differences)
    contrasts[np.abs(contrasts) < EPS] = 0.
    ranges, units = parent.AUDIT.REPLAY.archive.intervals(rows, contrasts, family)
    return {'frames': len(rows), 'dialogues': units, 'effects': effects(rows),
            'iid25_accuracy_pct': {m: float(100*vector(rows, m, 'iid25').mean()) for m in METHODS},
            'route_iid25_accuracy_pct': {m: float(100*vector(rows, selected, 'iid25', m).mean())
                                         for m in (*scope.ROUTES, parent.ANCHOR, *parent.ORIG.PEERS)},
            'route_effects': route_effects(rows, selected),
            'paired_pp': {'/'.join(k): v.tolist() for k, v in zip((*probes, *route_probes), ranges, strict=True)}}


def run(data, out):
    out.mkdir()
    training, train_input = collect(data, 'training')
    split = parent.AUDIT.read(parent.AUDIT.INPUTS['calibrated'])
    locked = screen(training, split['folds'])
    output = out/'training.jsonl.gz'
    parent.ORIG.dump(output, training)
    freeze_path = out/'freeze.json'
    atomic_json(freeze_path, {**locked, 'source': sha(__file__), 'rules': sha(scope.__file__),
                             'inputs': train_input, 'training_sha256': sha(output)})
    print('Frozen training outcome', locked['selected'], locked['route'], locked['training'], locked['route_training'], flush=True)
    development, dev_input = collect(data, 'development')
    add_routes(development, locked['selected'])
    if {tuple(r['key']) for r in training} & {tuple(r['key']) for r in development}:
        raise ValueError('Training and development share a frame')
    seen = set(split['seen_services'])
    views = {'all': development, 'seen': [r for r in development if r['key'][1] in seen],
             'unseen': [r for r in development if r['key'][1] not in seen]}
    if [len(v) for v in views.values()] != [758, 413, 345]:
        raise ValueError('An archived development view changed')
    baseline = parent.AUDIT.read(Path(parent.__file__).parent/'run/summary.json')
    family = baseline['family']+len(views)*len(SCENARIOS)*(len(METHODS)-1+2*len(parent.ORIG.PEERS)+len(scope.ROUTES))
    saved = out/'development.jsonl.gz'
    parent.ORIG.dump(saved, development)
    atomic_json(out/'summary.json', {'stage': 'train_selected_archived_development', 'family': family,
                'freeze': sha(freeze_path), 'development_sha256': sha(saved), 'inputs': dev_input,
                'views': {g: summarize(rows, locked['selected'], locked['route'], family) for g, rows in views.items()}})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
