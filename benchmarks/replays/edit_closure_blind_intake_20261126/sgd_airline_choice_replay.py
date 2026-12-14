"""Test offer resolution with the original fixed one-read arms."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_airline_choice as policy
from experiments.io import atomic_json, sha
from . import sgd_cabin_quote_history_replay as parent
from .verify_sgd_room_ownership import expected


BASE, FLIGHT, ANCHOR = parent.BASE, parent.FLIGHT, parent.ANCHOR
JOINT, CLOSED = parent.JOINT, parent.current.policy
LEGACY, COMBINED = 'legacy_linked_handoff', 'merged_linked_handoff'
MODES = (*policy.MODES, COMBINED, LEGACY)
NEXT = FLIGHT.ROOT/'sgd-cabin-quote-history-20261202'
CHANNELS = parent.CHANNELS


def proposals(dialogue, turn, history):
    claims = policy.proposals(dialogue, turn)
    legacy = policy.handoff.proposals(dialogue, turn, history)['linked_handoff']
    new = claims['answered_handoff']
    if new and legacy and new[0].value != legacy[0].value:
        combined = ()
    else:
        combined = new or legacy
    return {**claims, COMBINED: combined, LEGACY: legacy}


def prior_row(old, legal):
    if old['history'] != legal:
        raise ValueError(f'The original read menu changed at {old["key"]}')
    previous = old['payoffs'][CLOSED.MERGED]
    return {'key': old['key'], 'fold': old['fold'], 'history': legal, 'picks': old['picks'],
            'payoffs': dict.fromkeys((ANCHOR, *MODES), previous), 'edits': {m: [] for m in MODES},
            'claims': {}, 'claim_outcomes': {}}


def branches(visible, public, runtime, reader, selection, original_grid, before, protected, facts, row, claims):
    history = row['history']
    dims = tuple(map(len, visible.domains))
    q, raw = BASE.REPLAY.parent.response_tables(visible, public, reader, runtime, history)
    codes = [np.ravel_multi_index(t.T, dims) for t in raw]
    chosen, closed = BASE.policy.compose(visible, public.turn, history, original_grid, codes, before,
                                         protected, q, selection, facts)
    if chosen != row['picks']['chosen']:
        raise ValueError(f'The original selected address changed at {row["key"]}')
    prior_edits = CLOSED.proposals(visible, public, history)
    prior_tables, _, _ = CLOSED.tables(original_grid, dims, history, before, closed, protected, facts, prior_edits)
    baseline = prior_tables[CLOSED.MERGED]
    guards = {**{e.slot: e.value for e in facts.edits}, **protected}
    revised = {m: [] for m in MODES}
    audited = {m: Counter() for m in MODES if claims[m]}
    for address, ((paid, _), initial, original) in enumerate(zip(history, before, baseline, strict=True)):
        emitted = original_grid[original]
        anchor = original_grid[initial].copy()
        anchor[:, paid] = emitted[:, paid]
        anchor_codes = np.ravel_multi_index(anchor.T, dims)
        for mode, edits in claims.items():
            output = CLOSED.closure.apply(anchor_codes, original, original_grid, paid, guards, edits)
            after = original_grid[output]
            change = emitted != after
            if (change[:, paid].any() or ((after != anchor).sum(axis=1) > 2).any()
                    or any(np.any(change[:, i] & (after[:, i] != value)) for i, value in guards.items())):
                raise ValueError('The airline table escaped its closed update constraints')
            if edits:
                claim, = edits
                if set(np.flatnonzero(change.any(axis=0))) - {claim.slot}:
                    raise ValueError('An airline choice changed another slot')
                audited[mode].update(CLOSED.claim_outcomes(emitted, anchor, after, paid, guards, claim))
            revised[mode].append(output)
            row['edits'][mode].extend([address, int(i)+2, int(output[i])] for i in np.flatnonzero(output != original))
    row['claim_outcomes'] = audited
    return dims, baseline, revised


def score(row, prepared, claims, gold, reads):
    dims, old, revised = prepared
    expected_code = np.ravel_multi_index(gold, dims)
    if parent.current.points(old, reads, expected_code) != row['payoffs'][ANCHOR]:
        raise ValueError(f'The parent closed response scores changed at {row["key"]}')
    for mode, e in claims.items():
        if e:
            edit, = e
            row['payoffs'][mode] = parent.current.points(revised[mode], reads, expected_code)
            row['claims'][mode] = {'slot': edit.slot, 'offer_turn': edit.stamp, 'value': edit.value,
                                   'matches_reference': bool(gold[edit.slot] == edit.value)}


def shared_inputs(raw, prefix, visible, row, configuration, recap):
    claims = proposals(visible, prefix.turn, row['history'])
    if not any(claims.values()):
        return None
    if claims != proposals(raw, prefix.turn, row['history']):
        raise ValueError('A proposed airline used hidden values or later turns')
    public = replace(prefix, fields=(), reference=())
    facts = JOINT.candidate_facts(raw, visible, prefix.turn, row['history'], configuration, recap)
    return public, facts, claims


def training(data, configuration, recap):
    locked = {tuple(r['key']): r for r in BASE.carrier.load(parent.PARENT/'training.jsonl.gz')}
    runtime, selection, *_ = configuration
    _, reader, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
    split, _, (_, anchors, composed) = BASE.STUDY.SCOPE.read_input('training')
    folds = {s: i for i, f in enumerate(cuts['folds']) for s in f['services']}
    for d, prefix in BASE.REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = prior_row(locked.pop(key), [[i, a[0]] for i, a in prefix.anchors])
        if row['fold'] != folds[key[1]]:
            raise ValueError(f'The original training fold changed at {key}')
        if key[1].startswith('Flights_'):
            visible = BASE.STUDY.ORIG.SCAN.shared.masked(d, prefix.turn)
            inputs = shared_inputs(d, prefix, visible, row, configuration, recap)
            if inputs:
                public, facts, claims = inputs
                grid = BASE.state_grid(tuple(map(len, visible.domains)))
                before = [np.asarray(anchors[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR])
                          for i in range(len(row['history']))]
                guard = (BASE.STUDY.ORIG.previous.cue(composed[key], 'carrier') |
                         BASE.STUDY.ORIG.previous.cue(composed[key], 'preference'))
                prepared = branches(visible, public, runtime, reader, selection, grid, before, guard, facts, row, claims)
                truth, actual = BASE.STUDY.AUDIT.RANK.factual(d, prefix)
                score(row, prepared, claims, truth, actual)
        yield row
    if locked:
        raise ValueError('Some original training frames were omitted')


def development(data, configuration, recap):
    locked = {tuple(r['key']): r for r in BASE.carrier.load(parent.PARENT/'development.jsonl.gz')}
    runtime, selection, *_ = configuration
    roster, documents, assets = BASE.carrier.native.menu(data)
    if roster.keys() != locked.keys() or assets != FLIGHT.READ(BASE.carrier.PARENT/'development.json')['assets']:
        raise ValueError('The original development sources changed')
    models = BASE.NATIVE.load_models(data)
    docs = [d for d in documents if d.service.startswith('Flights_')]
    pending = {k: {'history': r['addresses']} for k, r in roster.items() if k[1].startswith('Flights_')}
    relevant = set(pending)
    output = {k: prior_row(r, roster[k]['addresses']) for k, r in locked.items()}
    for frame, _, _, prefix, _, _, d, _ in BASE.NATIVE.SCREEN.model_records(
            docs, pending, models.reader, models.calibration):
        key, turn = frame.key, prefix.turn
        relevant.remove(key)
        row, legal = output[key], output[key]['history']
        visible = BASE.NATIVE.witness.shared.previous.masked(d, turn)
        inputs = shared_inputs(d, prefix, visible, row, configuration, recap)
        if not inputs:
            continue
        public, facts, claims = inputs
        plan, grid, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, models.request, None)
        if plan['history'] != legal:
            raise ValueError(f'The native one-read response menu changed at {key}')
        addresses = dict(enumerate(range(len(legal))))
        anchor, _ = BASE.UPDATES.unread.compile_tables(visible, {**plan, 'anchors': addresses}, turn)
        before = [np.asarray(anchor[i][runtime['unread_mode']]) for i in addresses]
        guard = plan['carrier'] | plan['preference']
        prepared = branches(visible, public, runtime, models.request, selection, grid, before, guard, facts, row, claims)
        truth = d.turns[turn].reference
        reads = [d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in legal]
        score(row, prepared, claims, truth, reads)
    if pending or relevant:
        raise ValueError('Some original development flight frames were omitted')
    return list(output.values())


def training_multiservice(data):
    """Audit exposure to the same public events in the fixed earlier multiserver training roster."""
    menu, documents, receipt = JOINT.recap.audit_menu(data)
    raw = {(d.cluster, d.service): d for d in documents}
    claims = {m: Counter() for m in MODES}
    for key, history in menu.items():
        d = raw[key[:2]]
        visible = BASE.NATIVE.witness.shared.previous.masked(d, key[2])
        updates = proposals(visible, key[2], history)
        if updates != proposals(d, key[2], history):
            raise ValueError('The training exposure scan would need hidden state')
        for mode, edits in updates.items():
            if edits:
                edit, = edits
                claims[mode]['proposed'] += 1
                claims[mode]['matches_reference'] += int(d.turns[key[2]].reference[edit.slot] == edit.value)
    return {**receipt, 'evidence': {m: dict(count) for m, count in claims.items()}}


def compare(rows, mode, prior):
    archive = list(BASE.carrier.load(parent.PARENT/'paired.jsonl.gz'))
    later = FLIGHT.READ(NEXT/'development.json')
    verified = FLIGHT.READ(NEXT/'verification.json')
    if verified['verified_run'] != sha(NEXT/'development.json') or tuple(b['channel'] for b in archive) != CHANNELS:
        raise ValueError('The prior development comparison family changed')
    family = max(later['family'], prior['family']) + sum(
        2*(len(b['controls'])+1) + len(b.get('official_controls', ())) for b in archive)
    by_key = {tuple(r['key']): r for r in rows}
    reports, pairs = {}, []
    for block in archive:
        channel = block['channel']
        names = ['previous_confirmed_merge', LEGACY, *block['controls'][1:]]
        scores = {}
        for item in block['scores']:
            key = tuple(item['key'])
            r = by_key[key]
            q, points = r['picks']['chosen'], r['payoffs']
            before = float(expected(points[ANCHOR][q], channel))
            if before != item['points'][0]:
                raise ValueError('The previous merged candidate changed its score')
            scores[key] = [float(expected(points[mode][q], channel)), before,
                           float(expected(points[LEGACY][q], channel)), *(
                float(expected(points[mode][r['picks'][m]], channel)) if m in JOINT.SAME_DECODER else value
                for m, value in zip(names[2:], item['points'][2:], strict=True))]
        if scores.keys() != by_key.keys():
            raise ValueError('A paired comparison omitted native development inputs')
        views = {'all': list(scores), 'flights': [k for k in scores if k[1].startswith('Flights_')]}
        reports[channel] = {n: BASE.carrier.native.contrast(keys, [scores[k] for k in keys], names, family)
                            for n, keys in views.items()}
        panel = {'channel': channel, 'controls': names, 'scores': [{'key': k, 'points': v} for k, v in scores.items()]}
        if 'official_controls' in block:
            formal_names = block['official_controls']
            originals = {tuple(r['key']): r['points'][1:] for r in block['official_scores']}
            points = [[scores[k][0], *originals[k]] for k in scores]
            reports[channel]['all_official'] = BASE.carrier.native.contrast(list(scores), points, formal_names, family)
            panel.update(official_controls=formal_names, official_scores=[
                {'key': k, 'points': v} for k, v in zip(scores, points, strict=True)])
        pairs.append(panel)
    return reports, pairs, family


def effects(rows):
    return {m: parent.current.replay.effects(rows, m) for m in MODES}


def run(data, output, training_only):
    frozen, archived = parent.locked_parent()
    configuration = JOINT.route.load_configuration()
    recap = FLIGHT.READ(JOINT.RECENT/'freeze.json')['selected']
    output.mkdir()
    train = list(training(data, configuration, recap))
    summary = effects(train)
    folds = [effects([r for r in train if r['fold'] == i]) for i in range(4)]
    multi = training_multiservice(data)
    admitted = [m for m, s in summary.items() if m != LEGACY and s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and s['iid25_gain_pp'] > parent.current.replay.EPS
        and all(f[m]['iid25_gain_pp'] >= -parent.current.replay.EPS for f in folds)]
    selected = max(admitted, key=lambda m: (summary[m]['iid25_gain_pp'], -MODES.index(m)), default=None)
    mode = selected or COMBINED
    trace = output/'training.jsonl.gz'
    FLIGHT.DUMP(trace, train)
    lock = output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'rule': sha(policy.__file__), 'legacy': sha(policy.handoff.__file__),
                       'parent': archived['freeze'], 'parent_training': frozen['training_trace'],
                       'trace': sha(trace), 'read_budget': 1, 'modes': MODES, 'training': summary,
                       'folds': folds, 'multiservice_training_evidence': multi,
                       'admitted': admitted, 'selected': selected, 'development_mode': mode})
    print('Training selection:', selected, 'extra training evidence:', multi['evidence'], flush=True)
    if training_only:
        return
    dev = development(data, configuration, recap)
    devfile = output/'development.jsonl.gz'
    FLIGHT.DUMP(devfile, dev)
    reports, packets, family = compare(dev, mode, archived)
    pairs = output/'paired.jsonl.gz'
    FLIGHT.DUMP(pairs, packets)
    views = {'all': effects(dev), 'flights': effects([r for r in dev if r['key'][1].startswith('Flights_')])}
    atomic_json(output/'development.json', {'stage': 'archived_development', 'freeze': sha(lock),
                'trace': sha(devfile), 'paired': sha(pairs), 'family': family, 'mode': mode,
                'training_admitted': selected is not None, 'effects': views, 'comparisons': reports})
    print('Development:', views['all'], flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--training-only', action='store_true')
    run(**vars(p.parse_args()))
