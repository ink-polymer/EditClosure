"""Screen restaurant budget persistence with the frozen single-read SGD decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_price_persistence as policy
from benchmarks import edit_closure_sgd_public_receipt_route as route
from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_quantity_transport_replay as parent


ROOT, STUDY, BASE, PEERS = parent.ROOT, parent.STUDY, parent.BASE, parent.PEERS
SCENARIOS = tuple(name for name, _, _ in parent.policy.SCENARIOS)


def training_roster(protocol):
    source = ROOT/'sgd-quantity-transport'/'training.json.gz'
    check = STUDY.AUDIT.read(source.with_name('summary.json'))
    if check['full_training_replay'] != sha(source) or check['runtime'] != protocol:
        raise ValueError('The original SGD training outcomes changed')
    return json.loads(gzip.decompress(source.read_bytes()))['records'], check['full_training_replay']


def development_roster(runtime):
    info = STUDY.AUDIT.read(ROOT/'sgd-offer-binding'/'development.json')
    source = parent.frozen.archived.PARENT/'development.jsonl.gz'
    peers = STUDY.ROOT/'development.jsonl.gz'
    if (sha(source) != info['baseline_sha256']
            or info['training_sha256'] != runtime[parent.frozen.UPDATE.OFFER_BINDING_MODE]['freeze']
            or STUDY.AUDIT.read(STUDY.ROOT/'summary.json')['development'] != sha(peers)):
        raise ValueError('The frozen development comparisons changed')
    matches = {tuple(r['key']): r['peers'] for r in STUDY.SCOPE.parent.load(peers)}
    revised = {tuple(r['key']): r['modes'][info['selected']]['after'] for r in info['changes'] if r['modes']}
    result = []
    for r in STUDY.SCOPE.parent.load(source):
        key = tuple(r['key'])
        mode_reads = {BASE: r['address'], **matches.pop(key)}
        known = revised.pop(key, None)
        scores = {q: known[q] if known is not None else r['expectations']['candidate' if m == BASE else m]
                  for m, q in mode_reads.items()}
        result.append({'key': r['key'], 'history': r['history'], 'choices': {BASE: r['address']},
                       'matched': {m: i for m, i in mode_reads.items() if m != BASE}, 'expected': scores})
    if revised or matches or len(result) != 758:
        raise ValueError('The original matched development ledger changed')
    return result, info['family'], sha(source)


def compile_frame(dialogue, prefix, row, archived, composed, fixed, runtime, modes):
    turn = prefix.turn
    visible = STUDY.ORIG.SCAN.shared.masked(dialogue, turn)
    claims = policy.proposals(visible, turn)
    if claims != policy.proposals(dialogue, turn):
        raise ValueError('Restaurant budget evidence depends on unobservable inputs')
    public = replace(prefix, fields=(), reference=())
    history = row['history']
    incumbent, states = parent.response_tables(visible, public, fixed, runtime, history)
    if (incumbent != row['choices'][BASE]
            or history != [[slot, anchor[0]] for slot, anchor in public.anchors]):
        raise ValueError('The recipe changed a frozen read address')
    dims = tuple(map(len, visible.domains))
    grid = state_grid(dims)
    before = [np.asarray(archived['decoded'][str(q)][STUDY.SCOPE.parent.ANCHOR]) for q in range(len(history))]
    current = [np.ravel_multi_index(table.T, dims) for table in states]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    panels = {BASE: current}
    choices = dict.fromkeys((BASE, *modes), incumbent)
    for mode in modes:
        claim = claims[mode]
        if claim is None:
            panels[mode] = current
            continue
        edit = claim.edit
        output = [apply(a, b, grid, paid, protected, (edit,))
                  for a, b, (paid, _) in zip(before, current, history, strict=True)]
        for a, b, after, (paid, _) in zip(before, current, output, history, strict=True):
            touched = grid[b] != grid[after]
            if (touched[:, paid].any() or not set(np.flatnonzero(touched.any(axis=0))) <= {edit.slot}
                    or ((grid[after] != grid[a]).sum(axis=1) > 2).any()):
                raise ValueError('A budget update exceeded the frozen write budget')
        panels[mode] = output
        if (mode in policy.ROUTED and edit.source == 'scoped_expensive' and history[incumbent][0] == edit.slot
                and protected.get(edit.slot, edit.value) == edit.value):
            receipts = {tuple(addr): edit.value for addr in history if tuple(addr) in claim.receipts}
            choices[mode] = route.choose(output, grid, history, incumbent, {edit.slot: edit.value}, receipts,
                                         runtime['booking_receipt_route']['margin'])['uniform_and_rotation']
    # Read payloads and labels first become accessible at scoring.
    target, payloads = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    gold = np.ravel_multi_index(target, dims)
    scores = {mode: [STUDY.ORIG.score(table, gold, v-2) for table, v in zip(panel, payloads, strict=True)]
              for mode, panel in panels.items()}
    if 'expected' in row:
        if any(scores[BASE][q] != expected for q, expected in row['expected'].items()):
            raise ValueError('A matched frozen development score changed')
    elif scores[BASE] != row['scores'][BASE]:
        raise ValueError('The frozen training outcomes did not reproduce')
    evidence = {}
    for mode in modes:
        if claim := claims[mode]:
            historical = [(addr, v) for addr, v in zip(history, payloads, strict=True)
                          if tuple(addr) in claim.receipts]
            evidence[mode] = {'type': claim.edit.source, 'correct_terminal': int(target[claim.edit.slot] == claim.edit.value),
                              'historical_matches': int(sum(v == claim.edit.value for _, v in historical)),
                              'checked_receipts': len(historical),
                              'changed_branches': int(sum(np.count_nonzero(a != b) for a, b in zip(panels[mode], current, strict=True)))}
    return {'key': row['key'], 'history': history, 'choices': choices, 'scores': scores,
            'peers': row.get('matched', {}), 'evidence': evidence}


def replay(data, phase, rows, fixed, runtime, modes):
    split, _, (_, original, composed) = STUDY.SCOPE.read_input(phase)
    expected = {tuple(r['key']): r for r in rows}
    output = []
    for dialogue, prefix in parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = expected.pop(key)
        if dialogue.service.startswith('Restaurants_'):
            revised = compile_frame(dialogue, prefix, row, original[key], composed[key], fixed, runtime, modes)
        elif phase == 'development':
            base = [row['expected'].get(q) for q in range(len(row['history']))]
            revised = {**row, 'scores': dict.fromkeys((BASE, *modes), base), 'peers': row['matched'], 'evidence': {}}
        else:
            revised = {**row, 'scores': dict.fromkeys((BASE, *modes), row['scores'][BASE]), 'evidence': {}}
        revised['choices'] = {**dict.fromkeys(modes, row['choices'][BASE]), **revised['choices']}
        revised['endpoints'] = 0
        output.append(revised)
    if expected or len(output) != len(rows):
        raise ValueError('A budget replay missed a locked dialogue frame')
    return output


def screening(rows, mode):
    report = parent.effects(rows, mode)
    claims = [r['evidence'][mode] for r in rows if mode in r['evidence']]
    report['evidence'] = {'claims': len(claims), 'modes': dict(Counter(r['type'] for r in claims)),
                          **{f: sum(r[f] for r in claims) for f in
                             ('correct_terminal', 'historical_matches', 'checked_receipts', 'changed_branches')}}
    return report


def train(data, output, protocol, fixed, cuts, runtime):
    source, provenance = training_roster(protocol)
    rows = replay(data, 'training', source, fixed, runtime, policy.MODES)
    overall = {m: screening(rows, m) for m in policy.MODES}
    folds = []
    for fold in cuts['folds']:
        panel = [r for r in rows if r['key'][1] in fold['services']]
        if len(panel) != fold['original_frames']:
            raise ValueError('The original SGD service fold changed')
        folds.append({m: screening(panel, m) for m in policy.MODES})
    admitted = [m for m, s in overall.items()
                if s['delta_pp']['iid25'] > parent.policy.EPS and s['clean_repairs']
                and not s['all_address_clean_regressions']
                and all(f[m]['delta_pp']['iid25'] >= -parent.policy.EPS for f in folds)]
    selected = max(admitted, key=lambda m: overall[m]['delta_pp']['iid25'], default=None)
    trace = output/'training.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    report = {'phase': 'training', 'runner': sha(__file__), 'policy': sha(policy.__file__),
              'parent': provenance, 'runtime': protocol, 'read_budget': 1, 'selected': selected,
              'admitted': admitted, 'overall': overall, 'folds': folds, 'trace': sha(trace)}
    atomic_json(output/'freeze.json', report)
    print('training', selected, overall, flush=True)
    return selected


def develop(data, output, runtime, fixed, cuts, selected):
    source, prior_family, provenance = development_roster(runtime)
    rows = replay(data, 'development', source, fixed, runtime, (selected,))
    views = {'all': rows, 'unseen': [r for r in rows if r['key'][1] not in cuts['seen_services']],
             'restaurant': [r for r in rows if r['key'][1].startswith('Restaurants_')]}
    controls = [BASE, *PEERS]
    family = prior_family+len(views)*len(SCENARIOS)*len(controls)
    gate = parent.frozen.gate
    comparisons = {}
    for view, panel in views.items():
        comparisons[view] = {}
        for scenario in SCENARIOS:
            columns = [parent.scores(panel, selected, scenario), parent.scores(panel, BASE, scenario)]
            columns.extend(parent.scores(panel, selected, scenario, m) for m in PEERS)
            comparisons[view][scenario] = gate.comparisons(
                panel, np.column_stack(columns)[:, :, None], {'metrics': ['state'], 'controls': controls}, family)['state']
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, rows)
    atomic_json(output/'development.json', {'phase': 'old_development', 'selected': selected,
                'freeze': sha(output/'freeze.json'), 'parent': provenance, 'read_budget': 1,
                'family': family, 'trace': sha(trace), 'comparisons': comparisons})
    print('development', {g: r['iid25'] for g, r in comparisons.items()}, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    model = parent.frozen.UPDATE.OFFER_BINDING_MODE
    protocol = parent.frozen.gate.pinned_protocol(sgd_candidate=model)['sgd_prediction']
    _, fixed, cuts, *_ = STUDY.AUDIT.load_run(args.data)
    args.output.mkdir()
    runtime = protocol['quantity_revision']
    selected = train(args.data, args.output, protocol, fixed, cuts, runtime)
    if selected:
        develop(args.data, args.output, runtime, fixed, cuts, selected)
