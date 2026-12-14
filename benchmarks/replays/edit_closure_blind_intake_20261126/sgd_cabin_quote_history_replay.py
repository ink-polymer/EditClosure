"""Re-screen stale-cabin retraction on the original one-read rosters."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_cabin_quote_history as policy
from experiments.io import atomic_json, sha
from . import sgd_confirmed_repairs_replay as current
from .verify_sgd_room_ownership import expected


BASE, FLIGHT, ANCHOR, JOINT = current.BASE, current.FLIGHT, current.ANCHOR, current.JOINT
PARENT = FLIGHT.ROOT/'sgd-confirmed-repairs-20261202'
CHANNELS = current.replay.CHANNELS
MODES = policy.MODES
CONTROL = 'previous_confirmed_merge'


def locked_parent():
    freeze = FLIGHT.READ(PARENT/'freeze.json')
    report = FLIGHT.READ(PARENT/'development.json')
    proof = FLIGHT.READ(PARENT/'verification.json')
    if (freeze['selected'] != current.policy.MERGED or freeze['selected'] not in freeze['admitted']
            or report['mode'] != freeze['selected'] or not report['selected_by_training']
            or proof['frozen_training_sha256'] != sha(PARENT/'freeze.json')
            or report['freeze'] != proof['frozen_training_sha256']
            or freeze['source'] != sha(current.__file__) or freeze['policy'] != sha(current.policy.__file__)
            or freeze['training_trace'] != sha(PARENT/'training.jsonl.gz')
            or report['trace'] != sha(PARENT/'development.jsonl.gz')
            or report['paired'] != sha(PARENT/'paired.jsonl.gz')):
        raise ValueError('The preceding training-selected decoder or its archived scores changed')
    return freeze, report


def row_for(old):
    base = old['payoffs'][current.policy.MERGED]
    return {'key': old['key'], 'fold': old['fold'], 'picks': old['picks'], 'history': old['history'],
            'payoffs': dict.fromkeys((ANCHOR, *MODES), base), 'edits': {m: [] for m in MODES},
            'claims': {}, 'claim_outcomes': {}}


def public_edits(raw, visible, turn):
    changes = policy.proposals(visible, turn)
    if changes != policy.proposals(raw, turn):
        raise ValueError('A quote history depended on hidden state or future text')
    return changes


def compile_revisions(raw, visible, public, row, changes, fitted, configuration, recap, anchors):
    runtime, selection, *_ = configuration
    history = row['history']
    q, original = BASE.REPLAY.parent.response_tables(visible, public, fitted, runtime, history)
    dims = tuple(map(len, visible.domains))
    codes = [np.ravel_multi_index(t.T, dims) for t in original]
    grid, before, protected = anchors(dims)
    facts = JOINT.candidate_facts(raw, visible, public.turn, history, configuration, recap)
    chosen, closed = BASE.policy.compose(visible, public.turn, history, grid, codes, before,
                                         protected, q, selection, facts)
    if row['picks']['chosen'] != chosen:
        raise ValueError(f'The existing single-read selector changed at {row["key"]}')
    previous_claims = current.policy.proposals(visible, public, history)
    earlier, _, _ = current.policy.tables(grid, dims, history, before, closed, protected, facts, previous_claims)
    baseline = earlier[current.policy.MERGED]
    established = {**{e.slot: e.value for e in facts.edits}, **protected}
    revised = {m: [] for m in MODES}
    coverage = {m: Counter() for m in MODES if changes[m]}
    for i, ((paid, _), original, merged) in enumerate(zip(history, before, baseline, strict=True)):
        decoded = grid[merged]
        aligned = grid[original].copy()
        aligned[:, paid] = decoded[:, paid]
        anchor = np.ravel_multi_index(aligned.T, dims)
        for mode, edits in changes.items():
            proposal = current.policy.closure.apply(anchor, merged, grid, paid, established, edits)
            updated = grid[proposal]
            diff = updated != decoded
            if (diff[:, paid].any() or not set(np.flatnonzero(diff.any(axis=0))) <= {e.slot for e in edits}
                    or ((updated != aligned).sum(axis=1) > 2).any()
                    or any(np.any(diff[:, slot] & (updated[:, slot] != value)) for slot, value in established.items())):
                raise ValueError('The new overlay modified an unpaid budget or a protected slot')
            if edits:
                edit, = edits
                coverage[mode].update(current.policy.claim_outcomes(decoded, aligned, updated, paid, established, edit))
            revised[mode].append(proposal)
            row['edits'][mode].extend([i, int(y)+2, int(proposal[y])] for y in np.flatnonzero(proposal != merged))
    row['claim_outcomes'] = coverage
    return dims, baseline, revised


def score(row, compiled, claims, target, actual):
    dims, baseline, revised = compiled
    gold = np.ravel_multi_index(target, dims)
    if current.points(baseline, actual, gold) != row['payoffs'][ANCHOR]:
        raise ValueError(f'The previous merged response table did not reproduce at {row["key"]}')
    for mode, edits in claims.items():
        if edits:
            edit, = edits
            row['claims'][mode] = {'slot': edit.slot, 'stamp': edit.stamp, 'value': edit.value,
                                  'previous_values': edit.prior, 'matches_reference': bool(target[edit.slot] == edit.value)}
            row['payoffs'][mode] = current.points(revised[mode], actual, gold)


def training(data, configuration, recap):
    originals = {tuple(r['key']): r for r in BASE.carrier.load(PARENT/'training.jsonl.gz')}
    _, fixed, cuts, *_ = BASE.STUDY.AUDIT.load_run(data)
    split, _, (_, before, evidence) = BASE.STUDY.SCOPE.read_input('training')
    folds = {s: i for i, f in enumerate(cuts['folds']) for s in f['services']}
    for d, prefix in BASE.REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = row_for(originals.pop(key))
        legal = row['history']
        if row['fold'] != folds[key[1]] or legal != [[i, x[0]] for i, x in prefix.anchors]:
            raise ValueError(f'The original training menu or service fold changed at {key}')
        visible = BASE.STUDY.ORIG.SCAN.shared.masked(d, prefix.turn)
        claims = public_edits(d, visible, prefix.turn)
        if any(claims.values()):
            public = replace(prefix, fields=(), reference=())

            def anchors(dimensions):
                original = [np.asarray(before[key]['decoded'][str(i)][BASE.STUDY.SCOPE.parent.ANCHOR])
                            for i in range(len(legal))]
                protected = (BASE.STUDY.ORIG.previous.cue(evidence[key], 'carrier') |
                             BASE.STUDY.ORIG.previous.cue(evidence[key], 'preference'))
                return BASE.state_grid(dimensions), original, protected

            compiled = compile_revisions(d, visible, public, row, claims, fixed, configuration, recap, anchors)
            target, actual = BASE.STUDY.AUDIT.RANK.factual(d, prefix)
            score(row, compiled, claims, target, actual)
        yield row
    if originals:
        raise ValueError('The original training roster did not reproduce')


def development(data, configuration, recap):
    originals = {tuple(row['key']): row for row in BASE.carrier.load(PARENT/'development.jsonl.gz')}
    roster, dialogues, assets = BASE.carrier.native.menu(data)
    if originals.keys() != roster.keys() or assets != FLIGHT.READ(BASE.carrier.PARENT/'development.json')['assets']:
        raise ValueError('The old development roster or release changed')
    models = BASE.NATIVE.load_models(data)
    pending = {k: {'history': v['addresses']} for k, v in roster.items()}
    for frame, _, _, prefix, _, _, d, _ in BASE.NATIVE.SCREEN.model_records(
            dialogues, pending, models.reader, models.calibration):
        key, turn = frame.key, prefix.turn
        row = row_for(originals.pop(key))
        legal = row['history']
        if legal != roster[key]['addresses']:
            raise ValueError(f'The original development read menu changed at {key}')
        visible = BASE.NATIVE.witness.shared.previous.masked(d, turn)
        claims = public_edits(d, visible, turn)
        if any(claims.values()):
            public = replace(prefix, fields=(), reference=())

            def anchors(_):
                plan, grid, *_ = BASE.UPDATES.COMPOSITION.public(visible, public, models.request, None)
                if plan['history'] != legal:
                    raise ValueError(f'The native response menu changed at {key}')
                indices = dict(enumerate(range(len(legal))))
                pre, _ = BASE.UPDATES.unread.compile_tables(visible, {**plan, 'anchors': indices}, turn)
                original = [np.asarray(pre[i][configuration[0]['unread_mode']]) for i in indices]
                return grid, original, plan['carrier'] | plan['preference']

            compiled = compile_revisions(d, visible, public, row, claims, models.request, configuration, recap, anchors)
            target = d.turns[turn].reference
            actual = [d.domains[i].index(d.turns[t].earlier_call[d.slots[i]]) for i, t in legal]
            score(row, compiled, claims, target, actual)
        yield row
    if originals or pending:
        raise ValueError('The original development roster did not reproduce')


def compare(rows, mode, parent):
    archived = list(BASE.carrier.load(PARENT/'paired.jsonl.gz'))
    if tuple(b['channel'] for b in archived) != CHANNELS:
        raise ValueError('The preceding development ledger omitted a noise law')
    family = parent['family'] + sum(2*len(b['controls']) + len(b.get('official_controls', ())) for b in archived)
    lookup = {tuple(r['key']): r for r in rows}
    output, ledger = {}, []
    for block in archived:
        channel = block['channel']
        names = [CONTROL, *block['controls'][1:]]
        points = {}
        for item in block['scores']:
            key = tuple(item['key'])
            row = lookup[key]
            previous, revised = (row['payoffs'][m] for m in (ANCHOR, mode))
            q = row['picks']['chosen']
            if float(expected(previous[q], channel)) != item['points'][0]:
                raise ValueError(f'The previous merged decoder score changed at {key}')
            points[key] = [float(expected(revised[q], channel)), item['points'][0], *(
                float(expected(revised[row['picks'][name]], channel)) if name in JOINT.SAME_DECODER else value
                for name, value in zip(names[1:], item['points'][2:], strict=True))]
        if points.keys() != lookup.keys():
            raise ValueError('The previous comparison did not cover the native development roster')
        scopes = {'all': list(points), 'flights': [k for k in points if k[1].startswith('Flights_')]}
        output[channel] = {scope: BASE.carrier.native.contrast(keys, [points[k] for k in keys], names, family)
                           for scope, keys in scopes.items()}
        stored = {'channel': channel, 'controls': names, 'scores': [{'key': k, 'points': v} for k, v in points.items()]}
        if 'official_controls' in block:
            original = {tuple(r['key']): r['points'][1:] for r in block['official_scores']}
            names = block['official_controls']
            values = [[points[k][0], *original[k]] for k in points]
            output[channel]['all_official'] = BASE.carrier.native.contrast(list(points), values, names, family)
            stored.update(official_controls=names, official_scores=[
                {'key': k, 'points': v} for k, v in zip(points, values, strict=True)])
        ledger.append(stored)
    return output, ledger, family


def scopes(rows):
    return {name: {m: current.replay.effects(view, m) for m in MODES}
            for name, view in (('all', rows), ('flights', [r for r in rows if r['key'][1].startswith('Flights_')]))}


def run(data, output, training_only):
    frozen_parent, report_parent = locked_parent()
    config = JOINT.route.load_configuration()
    recap = FLIGHT.READ(JOINT.RECENT/'freeze.json')['selected']
    output.mkdir()
    train = list(training(data, config, recap))
    results = scopes(train)
    folds = [{m: current.replay.effects([r for r in train if r['fold'] == i], m) for m in MODES} for i in range(4)]
    admitted = [m for m, s in results['all'].items() if s['clean_repairs'] and not (
        s['clean_regressions'] or s['all_address_clean_regressions']) and s['iid25_gain_pp'] > current.replay.EPS
        and all(f[m]['iid25_gain_pp'] >= -current.replay.EPS for f in folds)]
    selected = max(admitted, key=lambda m: (results['all'][m]['iid25_gain_pp'], -MODES.index(m)), default=None)
    mode = selected or MODES[0]
    trace = output/'training.jsonl.gz'
    FLIGHT.DUMP(trace, train)
    freeze = output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(policy.__file__), 'parent': report_parent['freeze'],
                         'parent_training': frozen_parent['training_trace'], 'read_budget': 1,
                         'trace': sha(trace), 'effects': results, 'folds': folds,
                         'admitted': admitted, 'selected': selected, 'development_mode': mode})
    print('Training:', selected, results['all'], flush=True)
    if training_only:
        return
    dev = list(development(data, config, recap))
    trace = output/'development.jsonl.gz'
    FLIGHT.DUMP(trace, dev)
    compared, ledger, family = compare(dev, mode, report_parent)
    pairs = output/'paired.jsonl.gz'
    FLIGHT.DUMP(pairs, ledger)
    effects = scopes(dev)
    atomic_json(output/'development.json', {'stage': 'archived_development', 'freeze': sha(freeze), 'trace': sha(trace),
                'paired': sha(pairs), 'mode': mode, 'training_admitted': selected is not None,
                'family': family, 'effects': effects, 'comparisons': compared})
    print('Archived development:', effects['all'], flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--training-only', action='store_true')
    run(**vars(p.parse_args()))
