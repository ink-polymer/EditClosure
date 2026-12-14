"""Test purchase-only deferrals on the frozen SGD one-read rosters."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_purchase_deferral as policy
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_price_persistence_replay as budget


STUDY, BASE, PEERS, SCENARIOS = budget.STUDY, budget.BASE, budget.PEERS, budget.SCENARIOS
transport = budget.parent


def compile_frame(dialogue, prefix, row, anchor, composed, fixed, runtime, active):
    visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
    public = replace(prefix, fields=(), reference=())
    history = row['history']
    evidence = policy.proposals(visible, prefix.turn, history)
    if evidence != policy.proposals(dialogue, prefix.turn, history):
        raise ValueError('A flight offer relied on a hidden payload or future turn')
    incumbent, tables = transport.response_tables(visible, public, fixed, runtime, history)
    if incumbent != row['choices'][BASE] or history != [[slot, info[0]] for slot, info in public.anchors]:
        raise ValueError('A frozen one-read address changed')
    dims = tuple(map(len, dialogue.domains))
    grid = state_grid(dims)
    current = [np.ravel_multi_index(t.T, dims) for t in tables]
    original = [np.asarray(anchor['decoded'][str(i)][STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    panels = {BASE: current}
    for mode in active:
        edits = evidence[mode]
        received = [apply(a, b, grid, paid, protected, edits)
                    for a, b, (paid, _) in zip(original, current, history, strict=True)]
        for a, b, after, (paid, _) in zip(original, current, received, history, strict=True):
            touched = grid[b] != grid[after]
            if (touched[:, paid].any() or (touched.sum(axis=1) > 1).any()
                    or not set(np.flatnonzero(touched.any(axis=0))) <= {e.slot for e in edits}
                    or ((grid[a] != grid[after]).sum(axis=1) > 2).any()):
                raise ValueError('An offer update exceeded the frozen closed-write budget')
        panels[mode] = received
    target, payloads = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    label = np.ravel_multi_index(target, dims)
    scores = {mode: [STUDY.ORIG.score(a, label, y-2) for a, y in zip(tables, payloads, strict=True)]
              for mode, tables in panels.items()}
    expected = row.get('expected', dict(enumerate(row.get('scores', {}).get(BASE, ()))))
    if any(scores[BASE][q] != v for q, v in expected.items()):
        raise ValueError('A frozen response score changed')
    claims = {mode: [{'source': edit.source, 'stamp': edit.stamp, 'correct': int(target[edit.slot] == edit.value),
                      'branches_changed': int(sum(np.count_nonzero(a != b)
                                              for a, b in zip(current, panels[mode], strict=True)))}
                     for edit in evidence[mode]] for mode in active}
    return scores, claims


def replay(data, phase, roster, fixed, runtime, modes):
    split, _, (_, initial, composed) = STUDY.SCOPE.read_input(phase)
    pending = {tuple(r['key']): r for r in roster}
    replayed = []
    for dialogue, prefix in transport.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = pending.pop(key)
        if dialogue.service.startswith('Flights_'):
            scores, claims = compile_frame(dialogue, prefix, row, initial[key], composed[key], fixed, runtime, modes)
        else:
            base = ([row['expected'].get(q) for q in range(len(row['history']))] if phase == 'development'
                    else row['scores'][BASE])
            scores, claims = dict.fromkeys((BASE, *modes), base), {}
        replayed.append({'key': row['key'], 'history': row['history'],
                         'choices': dict.fromkeys((BASE, *modes), row['choices'][BASE]),
                         'scores': scores, 'peers': row.get('matched', {}), 'claims': claims, 'endpoints': 0})
    if pending or len(replayed) != len(roster):
        raise ValueError('Frozen flight frame roster changed')
    return replayed


def screening(rows, mode):
    result = transport.effects(rows, mode)
    claims = [p for r in rows for p in r['claims'].get(mode, ())]
    result['claims'] = {'total': len(claims), 'correct': sum(p['correct'] for p in claims),
                        'branches_changed': sum(p['branches_changed'] for p in claims),
                        'sources': dict(Counter(p['source'] for p in claims))}
    return result


def compare(rows, mode, family):
    controls = [BASE, *PEERS]
    result = {}
    for scenario in SCENARIOS:
        columns = [transport.scores(rows, mode, scenario), transport.scores(rows, BASE, scenario)]
        columns.extend(transport.scores(rows, mode, scenario, m) for m in PEERS)
        result[scenario] = transport.frozen.gate.comparisons(
            rows, np.column_stack(columns)[:, :, None], {'metrics': ['state'], 'controls': controls}, family)['state']
    return result


def run(data, output):
    mode = transport.frozen.UPDATE.OFFER_BINDING_MODE
    protocol = transport.frozen.gate.pinned_protocol(sgd_candidate=mode)['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, receipts, _ = STUDY.AUDIT.load_run(data)
    roster, provenance = budget.training_roster(protocol)
    rows = replay(data, 'training', roster, fixed, runtime, policy.MODES)
    trials = {m: screening(rows, m) for m in policy.MODES}
    folds = []
    for fold in cuts['folds']:
        panel = [r for r in rows if r['key'][1] in fold['services']]
        if len(panel) != fold['original_frames']:
            raise ValueError('An original service fold changed')
        folds.append({m: screening(panel, m) for m in policy.MODES})
    admitted = [m for m, result in trials.items() if result['clean_repairs'] and not result['all_address_clean_regressions']
                and result['delta_pp']['iid25'] > transport.policy.EPS
                and all(f[m]['delta_pp']['iid25'] >= -transport.policy.EPS for f in folds)]
    selected = max(admitted, key=lambda m: trials[m]['delta_pp']['iid25'], default=None)
    output.mkdir()
    trace = output/'training.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    freeze = output/'freeze.json'
    atomic_json(freeze, {'phase': 'training', 'runner': sha(__file__), 'policy': sha(policy.__file__), 'read_budget': 1,
                         'inherited': provenance, 'assets': receipts, 'runtime': protocol, 'training': trials,
                         'folds': folds, 'admitted': admitted, 'selected': selected, 'trace': sha(trace)})
    print('training', selected, trials, flush=True)
    if not selected:
        return
    roster, prior_family, parent_trace = budget.development_roster(runtime)
    dev = replay(data, 'development', roster, fixed, runtime, (selected,))
    panels = {'all': dev, 'unseen': [r for r in dev if r['key'][1] not in cuts['seen_services']],
              'flights': [r for r in dev if r['key'][1].startswith('Flights_')]}
    comparisons = {}
    last_budget = budget.ROOT/'sgd-price-persistence'/'development.json'
    family = max(prior_family, STUDY.AUDIT.read(last_budget)['family'])+len(panels)*len(SCENARIOS)*(len(PEERS)+1)
    for name, panel in panels.items():
        comparisons[name] = compare(panel, selected, family)
    ledger = output/'development.jsonl.gz'
    STUDY.ORIG.dump(ledger, dev)
    atomic_json(output/'development.json', {'phase': 'old_development', 'freeze': sha(freeze), 'inherited': parent_trace,
                'selected': selected, 'read_budget': 1, 'family': family, 'trace': sha(ledger), 'comparisons': comparisons})
    print('development', {k: r['iid25'] for k, r in comparisons.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
