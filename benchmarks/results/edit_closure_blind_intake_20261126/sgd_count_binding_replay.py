"""Screen request-owned quantities and reconstruct the remaining old SGD errors."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_count_binding as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_flight_count_ownership_replay as previous


STUDY, REPLAY, ROOT = previous.STUDY, previous.REPLAY, previous.ROOT
PARENT = ROOT/'sgd-flight-count-ownership'
MODE = 'combined_persistent'
BASE = previous.BASE
ARMS = (*policy.MODES, 'combined')


def rebuild(visible, public, history, fixed, runtime, anchors, composed):
    _, states = REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
    dims = tuple(map(len, visible.domains))
    grid = state_grid(dims)
    core = [np.ravel_multi_index(t.T, dims) for t in states]
    frozen = [np.asarray(anchors['decoded'][str(q)][STUDY.SCOPE.parent.ANCHOR]) for q in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    proposals = previous.prior.proposals(visible, public, history)[previous.prior.TENTATIVE]
    scoped, _ = previous.prior.joint.repaired_tables(core, frozen, grid, history, protected, proposals)
    bags, quote, _ = previous.policy.proposals(visible, public.turn, history)
    current = [previous.policy.compose(a, b, c, grid, paid, protected, (*bags, *quote))
               for a, b, c, (paid, _) in zip(frozen, core, scoped, history, strict=True)]
    return grid, dims, frozen, core, current, protected


def public_preference_events(visible):
    preference = policy.unread.preference
    typed = {i: label for i, label in preference.schema(visible).items()
             if visible.slots[i] in policy.unread.PREFERENCE_SLOTS}
    slots = set()
    for line in visible.turns:
        user, system = map(preference.normalize, (line.user, line.system))
        slots.update(visible.slots[i] for i in preference.turn_events(user, system, typed))
    return sorted(slots)


def measure(dialogue, prefix, visible, history, edits, original, baseline, explain):
    grid, dims, frozen, core, current, protected = original
    tables = {BASE: current}
    for mode in ARMS:
        rules = edits[mode]
        revised = [previous.policy.compose(a, b, c, grid, paid, protected, rules)
                   for a, b, c, (paid, _) in zip(frozen, core, current, history, strict=True)]
        for anchor, before, after, (paid, _) in zip(frozen, current, revised, history, strict=True):
            changed = grid[before] != grid[after]
            if (changed[:, paid].any() or (changed.sum(axis=1) > 1).any()
                    or ((grid[anchor] != grid[after]).sum(axis=1) > 2).any()
                    or not set(np.flatnonzero(changed.any(axis=0))) <= {e.slot for e in rules}):
                raise ValueError('A quantity edit violated the original closed single-read update')
        tables[mode] = revised
    target, payloads = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    truth = np.ravel_multi_index(target, dims)
    scores = {m: [STUDY.ORIG.score(x, truth, v-2) for x, v in zip(states, payloads, strict=True)]
              for m, states in tables.items()}
    if scores[BASE] != baseline:
        raise ValueError('Reconstructed base scores differ from the verified archive')
    diagnostics = {}
    if explain:
        details = []
        for q, ((paid, stamp), response) in enumerate(zip(history, payloads, strict=True)):
            old = grid[current[q][response-2]]
            new = grid[tables['combined'][q][response-2]]
            details.append({'read_slot': dialogue.slots[paid], 'read_turn': stamp,
                            'errors': [{'slot': dialogue.slots[i], 'expected': dialogue.domains[i][v],
                                        'old': dialogue.domains[i][old[i]], 'new': dialogue.domains[i][new[i]]}
                                       for i, v in enumerate(target) if old[i] != v or new[i] != v]})
        diagnostics = {'addresses': details, 'public_preference_events': public_preference_events(visible)}
    return scores, diagnostics


def sweep(data, phase, reference, fixed, runtime, explain):
    split, _, (_, original, composed) = STUDY.SCOPE.read_input(phase)
    pending = {tuple(r['key']): r for r in reference}
    rows = []
    cabin_labels = defaultdict(list)
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old = pending.pop(key)
        history = old['history']
        if history != [[i, anchor[0]] for i, anchor in prefix.anchors]:
            raise ValueError('The legal history address menu changed')
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        public = replace(prefix, fields=(), reference=())
        edits = policy.proposals(visible, prefix.turn, history)
        if edits != policy.proposals(dialogue, prefix.turn, history):
            raise ValueError('A quantity claim depends on hidden inputs')
        edits['combined'] = tuple(edit for arm in policy.MODES for edit in edits[arm])
        base = old['scores'][MODE]
        points, diagnostic = dict.fromkeys((BASE, *ARMS), base), {}
        if any(edits.values()) or key in explain:
            reconstructed = rebuild(visible, public, history, fixed, runtime, original[key], composed[key])
            points, diagnostic = measure(dialogue, prefix, visible, history, edits, reconstructed, base, key in explain)
        if phase == 'development' and dialogue.service.startswith('Flights_') and 'flight_class' in dialogue.slots:
            i = dialogue.slots.index('flight_class')
            if (i in policy.unread.preference.schema(visible) and not any(q == i for q, _ in history)
                    and not any('flight_class' in t.earlier_call for t in visible.turns)
                    and 'flight_class' not in public_preference_events(visible)):
                reference_value = dialogue.domains[i][dialogue.turns[prefix.turn].reference[i]]
                cabin_labels[reference_value].append(key)
        rows.append({'key': key, 'history': history, 'scores': points, 'peers': old['peers'],
                     'choices': dict.fromkeys((BASE, *ARMS), old['choices'][MODE]), 'endpoints': 0,
                     'claims': {arm: [e.source for e in edits[arm]] for arm in policy.MODES}, 'diagnostic': diagnostic})
    if pending or len(rows) != len(reference):
        raise ValueError('The frozen SGD roster changed')
    return rows, cabin_labels


def summarize(rows):
    score = REPLAY.parent.effects
    return {m: {**score(rows, m),
                'claim_frames': sum(bool(r['claims'][m]) if m in policy.MODES else any(r['claims'].values()) for r in rows),
                'new_reachable_frames': [r['key'] for r in rows if not any(p[0] for p in r['scores'][BASE])
                                         and any(p[0] for p in r['scores'][m])]} for m in ARMS}


def run(data, output):
    gate = previous.prior.BUDGET.gate
    protocol = gate.pinned_protocol(sgd_candidate='offer_binding')['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, original_dev = STUDY.AUDIT.load_run(data)
    read = STUDY.AUDIT.read
    train_stamp, dev_stamp = (read(PARENT/name) for name in ('freeze.json', 'development.json'))
    train_src, dev_src = (PARENT/f'{phase}.jsonl.gz' for phase in ('training', 'development'))
    if (train_stamp['trace'] != sha(train_src) or dev_stamp['trace'] != sha(dev_src)
            or train_stamp['selected'] != 'retained' or train_stamp['read_budget'] != 1):
        raise ValueError('The parent training trace or its one-read selection changed')
    output.mkdir()
    train, _ = sweep(data, 'training', previous.checks.load(train_src), fixed, runtime, set())
    overall = summarize(train)
    folds = []
    for fold in cuts['folds']:
        subset = [r for r in train if r['key'][1] in fold['services']]
        if len(subset) != fold['original_frames']:
            raise ValueError('The original training service folds changed')
        folds.append(summarize(subset))
    passing = [m for m, score in overall.items() if score['clean_repairs'] and not score['all_address_clean_regressions']
               and score['delta_pp']['iid25'] > 1e-12 and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    selected = max(passing, key=lambda m: overall[m]['delta_pp']['iid25'], default='retained')
    train_path, freeze = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(train_path, train)
    atomic_json(freeze, {'source': sha(__file__), 'rule': sha(policy.__file__), 'trace': sha(train_path),
                         'read_budget': 1, 'parent_training': sha(train_src), 'summary': overall, 'folds': folds,
                         'selected': selected, 'assets': assets})
    print('training', selected, {m: (s['claim_frames'], s['clean_repairs'], s['all_address_clean_regressions'])
                                 for m, s in overall.items()}, flush=True)

    old_support = PARENT/'clean-dialogue-support-20261201.json'
    support = json.loads(old_support.read_bytes())
    if support['trace'] != sha(dev_src):
        raise ValueError('The prior nine-frame diagnostic refers to a different trace')
    explain = {tuple(key) for key in support['unreachable_clean_frames_by_source_service_and_turn']}
    dev, cabin_labels = sweep(data, 'development', previous.checks.load(dev_src), fixed, runtime, explain)
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, dev)
    views = {'all': dev, 'unseen': [r for r in dev if r['key'][1] not in cuts['seen_services']]}
    family = read(PARENT/'verification.json')['family'] + len(views)*len(ARMS)*len(previous.SCENARIOS)*(1+len(previous.PEERS))
    summaries = {v: summarize(rows) for v, rows in views.items()}
    diagnoses = [{'key': r['key'], 'claims': r['claims'], 'scores': r['scores'], **r['diagnostic']}
                 for r in dev if r['diagnostic']]
    if {tuple(r['key']) for r in diagnoses} != explain:
        raise ValueError('The nine previously identified errors were not all reconstructed')
    atomic_json(output/'development.json', {
        'stage': 'previously_used_development', 'freeze': sha(freeze), 'trace': sha(trace),
        'old_support': sha(old_support), 'original_dev': original_dev, 'family': family, 'selected': selected,
        'summary': summaries, 'diagnoses': diagnoses,
        'cabin_labels_without_detected_public_cue_or_legal_read': [
            {'label': value, 'frames': len(keys), 'dialogues': len({k[0] for k in keys}), 'keys': keys}
            for value, keys in sorted(cabin_labels.items())],
        'comparisons': {v: {m: previous.prior.joint.compare(rows, m, family) for m in ARMS} for v, rows in views.items()}})
    print('unseen', {m: (s['claim_frames'], s['clean_repairs'], s['clean_regressions'], len(s['new_reachable_frames']))
                     for m, s in summaries['unseen'].items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
