"""Re-screen prior public SGD repairs on the latest one-read closed decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_confirmed_repairs as policy
from benchmarks.replays import replay_source
from experiments.io import atomic_json, sha
from . import sgd_address_support_replay as replay
from .verify_sgd_room_ownership import expected


BASE, FLIGHT, ANCHOR = replay.BASE, replay.FLIGHT, replay.ANCHOR
JOINT = replay.joint
MODES = policy.MODES
PRIOR = FLIGHT.ROOT/'sgd-address-support-20261202'
SCOPES = ('all', 'flights', 'banks')


def component_receipts():
    checks = [
        ('clear_recipient', 'sgd-bank-phase/freeze.json', 'sgd_bank_phase_replay.py',
         policy.bank_phase, 'policy', 'reader_agreement', 'admitted', 'bank_training', 'bank-training.jsonl.gz'),
        ('restore_recipient', 'sgd-bank-recipient-20261201/training.json', 'sgd_bank_recipient_replay.py',
         policy.bank_recipient, 'policy', 'reader_agreement', 'passed', None, None),
        ('explicit_ticket', 'sgd-ticket-class-20261201/freeze.json', 'sgd_ticket_class_replay.py',
         policy.ticket, 'rule', 'explicit_subtype', 'admitted', 'trace', 'training.jsonl.gz'),
        ('flexible_cabin', 'sgd-cabin-flexibility/freeze.json', 'sgd_cabin_flexibility_replay.py',
         policy.cabin, 'rule', 'retain_flexible_cabin', 'admitted', 'trace', 'training.jsonl.gz'),
        ('manifest', 'sgd-flight-counts/freeze.json', 'sgd_flight_counts_replay.py',
         policy.manifest, 'policy', 'accepted_manifest', 'admitted', 'train', 'flight-training.jsonl.gz'),
        ('offer_reference', 'sgd-offer-reference-20261201/freeze.json', 'sgd_offer_reference_replay.py',
         policy.offer, 'policy', 'deferral_with_offer_references', 'passed', 'trace', 'training.jsonl.gz'),
    ]
    receipts = {}
    for name, file, driver, module, key, selected, gate, digest, trace in checks:
        path = FLIGHT.ROOT/file
        row = FLIGHT.READ(path)
        if (row['source'] != sha(replay_source(FLIGHT.ROOT/driver)) or row[key] != sha(module.__file__) or row['read_budget'] != 1
                or row['selected'] != selected or selected not in row[gate]
                or (trace is not None and row[digest] != sha(path.with_name(trace)))):
            raise ValueError(f'An existing training-selected component changed: {name}')
        if name == 'manifest' and row['route'] != 'fixed':
            raise ValueError('The manifest was not screened with the original read')
        if name == 'offer_reference' and row['prior_policy'] != sha(policy.deferral.__file__):
            raise ValueError('The original deferral rule changed')
        receipts[name] = {'receipt': sha(path), 'selected': selected}
    return receipts


def actions(d, visible, prefix, history, configuration, recap_mode):
    edits = policy.proposals(visible, prefix, history)
    if not any(edits.values()):
        return None
    if edits != policy.proposals(d, prefix, history):
        raise ValueError('A component used a hidden value or future turn')
    return edits, JOINT.candidate_facts(d, visible, prefix.turn, history, configuration, recap_mode)


def points(panels, actual, gold):
    return [[int(table[y-2] == gold), int(np.count_nonzero(table == gold)),
             int(table[(y-1) % len(table)] == gold), len(table)]
            for table, y in zip(panels, actual, strict=True)]


def score_changed(row, proposals, closed, tables, conflicts, outcomes, actual, gold):
    base = points(closed, actual, gold)
    if base != row['payoffs'][ANCHOR]:
        raise ValueError(f'The frozen all-address response scores changed at {row["key"]}')
    row['conflicts'] = conflicts
    row['claim_outcomes'] = outcomes
    row['visible_claims'] = {m: [[e.slot, e.value, e.source, e.stamp] for e in values]
                             for m, values in proposals.items() if values}
    for mode, branches in tables.items():
        row['payoffs'][mode] = points(branches, actual, gold)
        row['edits'][mode] = [[q, int(y)+2, int(after[y])]
                              for q, (old, after) in enumerate(zip(closed, branches, strict=True))
                              for y in np.flatnonzero(old != after)]


def row_for(key, reference):
    old = [r['payoffs'][0] for r in reference['tables']]
    return {'key': key, 'history': reference['menu'], 'fold': reference['fold'],
            'picks': reference['picks'], 'payoffs': dict.fromkeys((ANCHOR, *MODES), old),
            'edits': {m: [] for m in MODES}, 'visible_claims': {}, 'claim_outcomes': {},
            'conflicts': {'conflicting_responses': 0, 'over_budget_responses': 0}}


def training(data, configuration, recap_mode):
    expected_rows = replay.checked_frontier('training')
    runtime, selection, *_ = configuration
    _, fixed, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
    split, _, (_, anchors, composed) = BASE.STUDY.SCOPE.read_input('training')
    fold_by_service = {s: i for i, f in enumerate(cuts['folds']) for s in f['services']}
    for d, prefix in BASE.REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = row_for(key, expected_rows.pop(key))
        history = row['history']
        if history != [[i, a[0]] for i, a in prefix.anchors] or row['fold'] != fold_by_service[key[1]]:
            raise ValueError(f'The frozen training menu or service fold changed at {key}')
        public = replace(prefix, fields=(), reference=())
        visible = BASE.STUDY.ORIG.SCAN.shared.masked(d, prefix.turn)
        evidence = actions(d, visible, public, history, configuration, recap_mode)
        if evidence is not None:
            q, original = BASE.REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
            dims = tuple(map(len, visible.domains))
            grid = BASE.state_grid(dims)
            codes = [np.ravel_multi_index(t.T, dims) for t in original]
            before = [np.asarray(anchors[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR])
                      for i in range(len(history))]
            protected = (BASE.STUDY.ORIG.previous.cue(composed[key], 'carrier') |
                         BASE.STUDY.ORIG.previous.cue(composed[key], 'preference'))
            chosen, closed = BASE.policy.compose(visible, public.turn, history, grid, codes, before,
                                                 protected, q, selection, evidence[1])
            if chosen != row['picks']['chosen']:
                raise ValueError(f'The original training selector changed at {key}')
            tables, conflicts, outcomes = policy.tables(
                grid, dims, history, before, closed, protected, evidence[1], evidence[0])
            target, actual = BASE.STUDY.AUDIT.RANK.factual(d, prefix)
            score_changed(row, evidence[0], closed, tables, conflicts, outcomes, actual, np.ravel_multi_index(target, dims))
        yield row
    if expected_rows:
        raise ValueError('The original training roster did not reproduce')


def development(data, configuration, recap_mode):
    expected_rows = replay.checked_frontier('development')
    runtime, selection, *_ = configuration
    roster, dialogues, assets = BASE.carrier.native.menu(data)
    if expected_rows.keys() != roster.keys() or assets != FLIGHT.READ(BASE.carrier.PARENT/'development.json')['assets']:
        raise ValueError('The old development roster or release changed')
    models = BASE.NATIVE.load_models(data)
    pending = {k: {'history': v['addresses']} for k, v in roster.items()}
    for frame, _, _, prefix, _, _, d, _ in BASE.NATIVE.SCREEN.model_records(
            dialogues, pending, models.reader, models.calibration):
        key, turn = frame.key, prefix.turn
        row = row_for(key, expected_rows.pop(key))
        history = row['history']
        if history != roster[key]['addresses']:
            raise ValueError(f'The old development address menu changed at {key}')
        visible = BASE.NATIVE.witness.shared.previous.masked(d, turn)
        public = replace(prefix, fields=(), reference=())
        evidence = actions(d, visible, public, history, configuration, recap_mode)
        if evidence is not None:
            q, original = BASE.REPLAY.parent.response_tables(visible, public, models.request, runtime, history)
            plan, grid, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, models.request, None)
            if plan['history'] != history:
                raise ValueError(f'The development response table changed its legal read menu at {key}')
            dims = tuple(map(len, visible.domains))
            codes = [np.ravel_multi_index(t.T, dims) for t in original]
            indices = dict(enumerate(range(len(history))))
            anchors, _ = BASE.UPDATES.unread.compile_tables(visible, {**plan, 'anchors': indices}, turn)
            before = [np.asarray(anchors[i][runtime['unread_mode']]) for i in indices]
            protected = plan['carrier'] | plan['preference']
            chosen, closed = BASE.policy.compose(visible, turn, history, grid, codes, before,
                                                 protected, q, selection, evidence[1])
            if chosen != row['picks']['chosen']:
                raise ValueError(f'The original development selector changed at {key}')
            tables, conflicts, outcomes = policy.tables(
                grid, dims, history, before, closed, protected, evidence[1], evidence[0])
            target = d.turns[turn].reference
            actual = [d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in history]
            score_changed(row, evidence[0], closed, tables, conflicts, outcomes, actual, np.ravel_multi_index(target, dims))
        yield row
    if expected_rows or pending:
        raise ValueError('The original development roster did not reproduce')


def compare(rows, mode):
    archive = PRIOR/'paired.jsonl.gz'
    report = FLIGHT.READ(PRIOR/'development.json')
    audit = FLIGHT.READ(PRIOR/'verification.json')
    if report['paired'] != sha(archive) or audit['development_sha256'] != sha(PRIOR/'development.json'):
        raise ValueError('Original matched controls or their receipt changed')
    source = list(BASE.carrier.load(archive))
    if tuple(block['channel'] for block in source) != replay.CHANNELS:
        raise ValueError('The archive does not cover all six noise laws')
    family = report['family'] + sum(len(SCOPES)*len(b['controls']) + len(b.get('official_controls', ())) for b in source)
    ledger = {tuple(r['key']): r for r in rows}
    output, points_by_channel = {}, []
    for block in source:
        channel = block['channel']
        points = {}
        names = block['controls']
        for item in block['scores']:
            key = tuple(item['key'])
            row = ledger[key]
            current, previous = row['payoffs'][mode], row['payoffs'][ANCHOR]
            q = row['picks']['chosen']
            base = float(expected(previous[q], channel))
            if item['points'][1] != base:
                raise ValueError(f'Frozen baseline did not reproduce at {key}')
            candidate = float(expected(current[q], channel))
            points[key] = [candidate, base, *(float(expected(current[row['picks'][name]], channel))
                            if name in JOINT.SAME_DECODER else value
                            for name, value in zip(names[1:], item['points'][2:], strict=True))]
        if points.keys() != ledger.keys():
            raise ValueError('A declared comparison changed its old evaluation roster')
        keys_by_scope = {'all': list(points), 'flights': [k for k in points if k[1].startswith('Flights_')],
                         'banks': [k for k in points if k[1].startswith('Banks_')]}
        output[channel] = {scope: BASE.carrier.native.contrast(keys, [points[k] for k in keys], names, family)
                           for scope, keys in keys_by_scope.items()}
        saved = {'channel': channel, 'controls': names, 'scores': [{'key': key, 'points': v} for key, v in points.items()]}
        if 'official_scores' in block:
            official = {tuple(r['key']): r['points'][1:] for r in block['official_scores']}
            if official.keys() != points.keys():
                raise ValueError('The original named controls differ in coverage')
            controls = block['official_controls']
            numbers = [[points[k][0], *official[k]] for k in points]
            output[channel]['all_official'] = BASE.carrier.native.contrast(list(points), numbers, controls, family)
            saved.update(official_controls=controls, official_scores=[
                {'key': k, 'points': v} for k, v in zip(points, numbers, strict=True)])
        points_by_channel.append(saved)
    return output, points_by_channel, family


def run(data, output, training_only):
    receipts = component_receipts()
    configuration = JOINT.route.load_configuration()
    source = JOINT.RECENT/'freeze.json'
    recap_mode = FLIGHT.READ(source)['selected']
    output.mkdir()
    rows = list(training(data, configuration, recap_mode))
    scores = {mode: replay.effects(rows, mode) for mode in MODES}
    folds = [{mode: replay.effects([r for r in rows if r['fold'] == i], mode) for mode in MODES} for i in range(4)]
    admitted = [mode for mode, s in scores.items() if s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and s['iid25_gain_pp'] > replay.EPS
        and all(f[mode]['iid25_gain_pp'] >= -replay.EPS for f in folds)]
    selected = max(admitted, key=lambda m: (scores[m]['iid25_gain_pp'], -MODES.index(m)), default=None)
    mode = selected or policy.MERGED
    training_trace = output/'training.jsonl.gz'
    FLIGHT.DUMP(training_trace, rows)
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'policy': sha(policy.__file__), 'original_decoder': sha(source),
                       'training_trace': sha(training_trace), 'read_budget': 1, 'components': receipts,
                       'scores': scores, 'folds': folds, 'selected': selected, 'admitted': admitted, 'development_mode': mode})
    print('Training selection:', selected, [(m, scores[m]['clean_repairs'], scores[m]['all_address_clean_regressions'],
                                              scores[m]['iid25_gain_pp']) for m in MODES], flush=True)
    if training_only:
        return
    rows = list(development(data, configuration, recap_mode))
    trace = output/'development.jsonl.gz'
    FLIGHT.DUMP(trace, rows)
    results, pairs, family = compare(rows, mode)
    paired = output/'paired.jsonl.gz'
    FLIGHT.DUMP(paired, pairs)
    counts = Counter(k for row in rows for k in row['visible_claims'])
    view = {'all': rows, 'flights': [r for r in rows if r['key'][1].startswith('Flights_')],
            'banks': [r for r in rows if r['key'][1].startswith('Banks_')]}
    effects = {scope: replay.effects(batch, mode) for scope, batch in view.items()}
    atomic_json(output/'development.json', {'stage': 'archived_development', 'freeze': sha(lock), 'trace': sha(trace),
                'paired': sha(paired), 'mode': mode, 'selected_by_training': selected is not None, 'family': family,
                'public_claim_frames': dict(counts), 'effects': effects, 'comparisons': results})
    print('Archived development:', effects, flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--training-only', action='store_true')
    run(**vars(p.parse_args()))
