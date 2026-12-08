"""Screen cabin recaps and flight handoffs on the original SGD training views."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_flight_recap as recap
from benchmarks.benchmark_edit_closure_sgd_roster_audit import addresses
from experiments.io import atomic_json, sha
from . import sgd_flight_route_frontier as previous
from .verify_sgd_room_ownership import branches
from .verify_sgd_stage_route import payoff


BASE, FLIGHT = previous.BASE, previous.flight
TRAIN_AUDIT = FLIGHT.ROOT.parent / 'edit_closure_noisy_20261124' / 'final.json'
MODES = (*recap.MODES, 'linked_handoff', 'correction_with_handoff', 'purchase_with_handoff')
EXTENDED = 'extension_fixed_read'
EPS = 1e-12


def evidence(dialogue, visible, turn, menu, configuration):
    _, selection, answer, defer, mode = configuration
    facts = dict(zip((FLIGHT.DIRECT, *FLIGHT.MODES),
                     FLIGHT.facts(dialogue, visible, turn, menu, selection, answer, defer), strict=True))[mode]
    public = recap.proposals(visible, turn)
    linked = BASE.policy.carrier.proposals(visible, turn, menu)['linked_handoff']
    if public != recap.proposals(dialogue, turn) or linked != BASE.policy.carrier.proposals(dialogue, turn, menu)['linked_handoff']:
        raise ValueError('A cabin or carrier candidate depended on hidden annotations')
    correction, purchase = (public[m] for m in recap.MODES)
    edits = (correction, purchase, linked, (*correction, *linked), (*purchase, *linked))
    return facts, {m: replace(facts, edits=FLIGHT.addition(facts.edits, edit))
                   for m, edit in zip(MODES, edits, strict=True)}


def scores(tables, d, prefix, menu):
    dims = tuple(map(len, d.domains))
    target = d.turns[prefix.turn].reference
    observed = [d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in menu]
    points = [payoff(branches(t, address, dims), value, target)
              for t, address, value in zip(tables, menu, observed, strict=True)]
    return [[c, n/width, s] for c, n, s, width in points]


def summarize(rows, mode, denominator):
    improvements, regressions, other_losses = 0, 0, 0
    differences, per_dialogue = Counter(), Counter()
    for row in rows:
        original, revised = (np.asarray(row['scores'][m]) for m in (EXTENDED, mode))
        q = row['incumbent']
        per_address = revised[:, 0]-original[:, 0]
        improvements += per_address[q] > 0
        regressions += per_address[q] < 0
        other_losses += int((per_address < 0).sum())
        per_dialogue[row['key'][0]] += int(per_address[q])
        for scenario in previous.SCENARIOS:
            before, after = (BASE.STUDY.ORIG.expect(x[q], scenario) for x in (original, revised))
            differences[scenario] += after-before
    return {'frames': denominator, 'clean_repairs': int(improvements), 'clean_regressions': int(regressions),
            'all_address_clean_regressions': other_losses,
            'positive_clean_dialogues': sum(v > 0 for v in per_dialogue.values()),
            'delta_pp': {s: 100.*differences[s]/denominator for s in previous.SCENARIOS}}


def train_single(data, configuration):
    runtime, selection, _, _, baseline = configuration
    _, fixed, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
    split, _, (_, anchors, composed) = BASE.STUDY.SCOPE.read_input('training')
    trace = previous.SOURCE / 'training.jsonl.gz'
    if FLIGHT.READ(previous.SOURCE / 'freeze.json')['training']['trace'] != sha(trace):
        raise ValueError('The selected training baseline ledger changed')
    source = {tuple(row['key']): row for row in BASE.carrier.load(trace)}
    rows = []
    for d, prefix in BASE.REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        archived = source.pop(key)
        if not d.service.startswith('Flights_'):
            continue
        history = archived['history']
        if history != [[i, a[0]] for i, a in prefix.anchors]:
            raise ValueError('The earlier legal training menu changed')
        visible = BASE.STUDY.ORIG.SCAN.shared.masked(d, prefix.turn)
        anchor, variants = evidence(d, visible, prefix.turn, history, configuration)
        if all(fact == anchor for fact in variants.values()):
            continue
        q, original = BASE.REPLAY.parent.response_tables(visible, replace(prefix, fields=(), reference=()),
                                                       fixed, runtime, history)
        dims = tuple(map(len, visible.domains))
        grid = BASE.state_grid(dims)
        raw = [np.ravel_multi_index(tab.T, dims) for tab in original]
        before = [np.asarray(anchors[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
        protected = (BASE.STUDY.ORIG.previous.cue(composed[key], 'carrier')
                     | BASE.STUDY.ORIG.previous.cue(composed[key], 'preference'))
        tables = {}
        for mode, fact in {EXTENDED: anchor, **variants}.items():
            chosen, codes = BASE.policy.compose(visible, prefix.turn, history, grid, raw, before,
                                                 protected, q, selection, fact)
            if chosen != archived['choices'][baseline]:
                raise ValueError('The additional closure changed the original single-read address')
            tables[mode] = codes
        target, observed = BASE.STUDY.AUDIT.RANK.factual(d, prefix)
        gold = np.ravel_multi_index(target, dims)
        points = {m: [BASE.STUDY.ORIG.score(t, gold, y-2) for t, y in zip(ts, observed, strict=True)]
                  for m, ts in tables.items()}
        if points[EXTENDED] != archived['scores'][baseline]:
            raise ValueError('The selected original training decoder did not reproduce')
        rows.append({'key': key, 'incumbent': chosen, 'scores': points, 'addresses': len(history)})
    if source:
        raise ValueError('An original training frame was skipped')
    return rows, cuts['folds']


def audit_menu(data):
    prior = FLIGHT.READ(TRAIN_AUDIT)
    dialogues, _, release = BASE.NATIVE.SCREEN.read_split(data / 'train', multi=True)
    if release != prior['datasets']['audit_multi']:
        raise ValueError('The published SGD training split changed')
    nominated = {tuple(row['id']) for row in prior['results']['iid25']['audit_records']}
    identities = {key[:2] for key in nominated if key[1].startswith('Flights_')}
    flights = [d for d in dialogues if (d.cluster, d.service) in identities]
    menu = addresses(flights)
    if menu.keys() != {k for k in nominated if k[:2] in identities}:
        raise ValueError('The pre-existing audited training roster changed')
    return menu, flights, {'all_audit_frames': len(nominated), 'flight_frames': len(menu),
                           'release': release, 'audit': sha(TRAIN_AUDIT)}


def native_frame(d, prefix, menu, models, runtime, selection, facts):
    visible = BASE.NATIVE.witness.shared.previous.masked(d, prefix.turn)
    public = replace(prefix, fields=(), reference=())
    q, raw = BASE.REPLAY.parent.response_tables(visible, public, models.request, runtime, menu)
    plan, grid, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, models.request, None)
    if plan['history'] != menu:
        raise ValueError('The native frame changed the legal read menu')
    dims = tuple(map(len, d.domains))
    initial = [np.ravel_multi_index(s.T, dims) for s in raw]
    forced = dict(enumerate(range(len(menu))))
    anchors, _ = BASE.UPDATES.unread.compile_tables(visible, {**plan, 'anchors': forced}, prefix.turn)
    before = [np.asarray(anchors[i][runtime['unread_mode']]) for i in forced]
    protected = plan['carrier'] | plan['preference']
    result = {}
    for mode, evidence in facts.items():
        chosen, codes = BASE.policy.compose(visible, prefix.turn, menu, grid, initial, before,
                                             protected, q, selection, evidence)
        if q != chosen:
            raise ValueError('Cabin and carrier use the original read address')
        result[mode] = [BASE.NATIVE.pack(address, grid[t]) for address, t in zip(menu, codes, strict=True)]
    return q, result


def replay_native(menu, dialogues, models, configuration, modes):
    runtime, selection, *_ = configuration
    touched, candidates = [], {}
    for d in dialogues:
        visible = BASE.NATIVE.witness.shared.previous.masked(d, len(d.turns)-1)
        new = {}
        for t in range(len(d.turns)):
            key = d.cluster, d.service, t
            if key not in menu:
                continue
            anchor, variants = evidence(d, visible, t, menu[key], configuration)
            if any(anchor != variants[m] for m in modes):
                new[key] = {EXTENDED: anchor, **{m: variants[m] for m in modes}}
        if new:
            candidates.update(new)
            touched.append(d)
    if not touched:
        return
    identities = {(d.cluster, d.service) for d in touched}
    pending = {k: {'history': v} for k, v in menu.items() if k[:2] in identities}
    for frame, _, _, prefix, _, _, d, _ in BASE.NATIVE.SCREEN.model_records(touched, pending, models.reader, models.calibration):
        key = frame.key
        if key not in candidates:
            continue
        chosen, tables = native_frame(d, prefix, menu[key], models, runtime, selection, candidates.pop(key))
        points = {m: scores(t, d, prefix, menu[key]) for m, t in tables.items()}
        yield {'key': key, 'incumbent': chosen, 'scores': points, 'addresses': len(menu[key])}, tables
    if pending or candidates:
        raise ValueError('A selected raw prefix was not evaluated')


def select(single, multi, cuts, audit):
    groups = {m: [summarize([r for r in single if r['key'][1] in fold['services']], m, fold['original_frames'])
                  for fold in cuts] for m in MODES}
    overall = {m: {'single': summarize(single, m, sum(f['original_frames'] for f in cuts)),
                   'multi': summarize(multi, m, audit['flight_frames']), 'single_folds': groups[m]} for m in MODES}
    admitted = []
    for m, values in overall.items():
        views = [values['single'], values['multi'], *values['single_folds']]
        if (sum(v['clean_repairs'] for v in views[:2]) and not any(v['all_address_clean_regressions'] for v in views)
                and all(min(v['delta_pp'].values()) >= -EPS for v in views)):
            admitted.append(m)
    chosen = max(admitted, key=lambda m: (overall[m]['multi']['delta_pp']['iid25'],
                                         overall[m]['single']['delta_pp']['iid25'], -MODES.index(m)), default=None)
    return {'metrics': overall, 'admitted': admitted, 'selected': chosen}


def development(data, output, models, configuration, selected):
    roster, dialogues, assets = BASE.carrier.native.menu(data)
    parent = FLIGHT.READ(BASE.carrier.PARENT/'development.json')
    report = FLIGHT.READ(previous.SOURCE/'development.json')
    updated_path, pair_path = (previous.SOURCE/f'{name}.jsonl.gz' for name in ('updated-predictions', 'paired'))
    if (parent['assets'] != assets or report['freeze'] != sha(previous.SOURCE/'freeze.json')
            or report['updated_predictions'] != sha(updated_path) or report['paired'] != sha(pair_path)):
        raise ValueError('The original old development release or selected decoder changed')
    strict_path = FLIGHT.STRICT_PATH/'predictions.jsonl.gz'
    if FLIGHT.READ(FLIGHT.STRICT_PATH/'development.json')['predictions'] != sha(strict_path):
        raise ValueError('The original method predictions changed')
    old = {tuple(r['key']): r['arms'] for r in BASE.carrier.load(strict_path)}
    updates = {tuple(r['key']): r['modes'] for r in BASE.carrier.load(updated_path)}
    menu = {k: v['addresses'] for k, v in roster.items() if k[1].startswith('Flights_')}
    flights = [d for d in dialogues if d.service.startswith('Flights_')]
    rows, predictions = {}, []
    for row, tables in replay_native(menu, flights, models, configuration, (selected,)):
        key = row['key']
        prior = updates.get(key, {}).get(configuration[-1], old[key])
        names = (BASE.CANDIDATE, BASE.FIXED, *BASE.SHARED.values())
        picks = {m: menu[key].index(prior[m]['reads'][0]) for m in names}
        if (picks[BASE.CANDIDATE] != row['incumbent']
                or any(prior[m] != tables[EXTENDED][i] for m, i in picks.items())):
            raise ValueError('A normal-entry baseline read or response changed')
        rows[key] = row, picks
        predictions.append({'key': key, 'scores': row['scores'], 'arms': {m: tables[selected][q] for m, q in picks.items()}})
    path = output/'development.jsonl.gz'
    FLIGHT.DUMP(path, predictions)
    blocks = list(BASE.carrier.load(pair_path))
    family = report['family'] + sum(2*len(b['methods']) for b in blocks)
    results = {}
    for block in blocks:
        channel = block['channel']
        controls = (EXTENDED, *block['methods'][1:])
        groups = {'all': [], 'Flights': []}
        for frame in block['values']:
            key = tuple(frame['key'])
            prior = list(frame['points'][configuration[-1]])
            anchor, candidate = prior[0], prior[0]
            if key in rows:
                row, picks = rows[key]
                for method, q in picks.items():
                    before = float(BASE.STUDY.ORIG.expect(np.asarray(row['scores'][EXTENDED][q]), channel))
                    after = float(BASE.STUDY.ORIG.expect(np.asarray(row['scores'][selected][q]), channel))
                    if method == BASE.CANDIDATE:
                        if abs(before-anchor) > EPS:
                            raise ValueError('The candidate did not reproduce the archived expected score')
                        candidate = after
                    else:
                        i = block['methods'].index(method)
                        if abs(prior[i]-before) > EPS:
                            raise ValueError('A matched control did not reproduce the archived score')
                        prior[i] = after
            packed = key, [candidate, anchor, *prior[1:]]
            groups['all'].append(packed)
            if key in menu:
                groups['Flights'].append(packed)
        summaries = {}
        for group, items in groups.items():
            keys, points = zip(*items, strict=True)
            summaries[group] = BASE.carrier.native.contrast(keys, points, controls, family)
        results[channel] = summaries
    return {'family': family, 'touched_frames': len(rows), 'predictions': sha(path), 'comparisons': results}


def run(data, output, training_only):
    output.mkdir()
    configuration = previous.load_configuration()
    single, cuts = train_single(data, configuration)
    print('Single-service nominations:', len(single), flush=True)
    menu, flights, assets = audit_menu(data)
    models = BASE.NATIVE.load_models(data)
    multi = [r for r, _ in replay_native(menu, flights, models, configuration, MODES)]
    report = select(single, multi, cuts, assets)
    receipts = {}
    for name, rows in (('single', single), ('multi', multi)):
        path = output/f'training-{name}.jsonl.gz'
        FLIGHT.DUMP(path, rows)
        receipts[name] = sha(path)
    freeze = output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(recap.__file__), 'read_budget': 1,
                         'base': sha(previous.SOURCE/'freeze.json'), 'training': receipts,
                         'historical_audit': assets, **report})
    print('Training selected:', report['selected'], 'multi-service nominations:', len(multi), flush=True)
    if report['selected'] and not training_only:
        result = development(data, output, models, configuration, report['selected'])
        atomic_json(output/'development.json', {'freeze': sha(freeze), 'stage': 'archived_development', **result})
        print('Development:', {k: v['candidate_pct'] for k, v in result['comparisons']['iid25'].items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--training-only', action='store_true')
    args = parser.parse_args()
    run(args.data, args.output, args.training_only)
