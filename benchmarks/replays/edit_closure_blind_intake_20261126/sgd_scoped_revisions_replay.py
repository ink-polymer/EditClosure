"""Replay scoped revisions and witnessed read selection on the pinned SGD rosters."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_public_receipt_route as route
from benchmarks import edit_closure_sgd_scoped_revisions as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_joint_evidence_replay as joint


ROOT, STUDY, BASE, PEERS, CHANNELS = joint.ROOT, joint.STUDY, joint.BASE, joint.PEERS, joint.CHANNELS
REPLAY, BUDGET = joint.REPLAY, joint.budget
SHARED, ROUTED_SHARED = 'shared', 'shared_routed'
EXPLICIT, TENTATIVE = 'explicit_revision', 'tentative_revision'
NEW = (EXPLICIT, TENTATIVE, 'without_receipts', 'with_receipts')
MODES = (SHARED, ROUTED_SHARED, *NEW)


def proposals(dialogue, prefix, history):
    original = joint.claims(dialogue, prefix, history)['extended_carrier']
    direct, contrast = policy.category_requests(dialogue, prefix.turn)
    flight = policy.flight_revision(dialogue, prefix.turn)
    return {SHARED: original, EXPLICIT: (*original, *direct, *flight), TENTATIVE: (*original, *contrast, *flight)}


def frame(dialogue, visible, public, prefix, row, anchors, composed, fixed, runtime, claims, archived):
    history = row['history']
    incumbent, states = REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
    if incumbent != row['choices'][BASE] or history != [[i, meta[0]] for i, meta in public.anchors]:
        raise ValueError('The baseline selection or legal read menu changed')
    dims = tuple(map(len, dialogue.domains))
    grid = state_grid(dims)
    anchor = [np.asarray(anchors['decoded'][str(i)][STUDY.SCOPE.parent.ANCHOR]) for i in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    current = [np.ravel_multi_index(table.T, dims) for table in states]
    tables, choices = {BASE: current}, dict.fromkeys((BASE, *MODES), incumbent)
    margin = runtime['booking_receipt_route']['margin']
    for arm, edits in claims.items():
        tables[arm], terminal = joint.repaired_tables(current, anchor, grid, history, protected, edits)
        if arm == SHARED:
            tables[ROUTED_SHARED] = tables[arm]
            choices[ROUTED_SHARED] = route.choose(tables[arm], grid, history, incumbent, terminal, {},
                                                 margin)['uniform_and_rotation']
        if arm != TENTATIVE:
            continue
        receipts = policy.receipts(visible, prefix.turn, history, allow_tentative=False)
        if receipts != policy.receipts(dialogue, prefix.turn, history, allow_tentative=False):
            raise ValueError('The read selector used hidden data in a receipt')
        for name, supported in (('without_receipts', {}), ('with_receipts', receipts)):
            tables[name] = tables[arm]
            choices[name] = route.choose(tables[arm], grid, history, incumbent, terminal, supported, margin)['uniform_and_rotation']
    target, values = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    truth = np.ravel_multi_index(target, dims)
    scores = {name: [STUDY.ORIG.score(v, truth, actual-2) for v, actual in zip(tab, values, strict=True)]
              for name, tab in tables.items()}
    baseline = [a['scores'] for a in archived['addresses']] if archived else row['scores'][BASE]
    if scores[BASE] != baseline:
        raise ValueError('The original decoder scores changed on a legal address')
    cues = {m: [{'slot': dialogue.slots[e.slot], 'source': e.source, 'correct': bool(target[e.slot] == e.value)}
                for e in edits] for m, edits in claims.items()}
    receipt_trace = [{'address': a, 'correct': values[list(map(tuple, history)).index(a)] == v} for a, v in receipts.items()]
    return choices, scores, cues, receipt_trace


def sweep(data, phase, roster, fixed, runtime, frontier):
    split, _, (_, original, composed) = STUDY.SCOPE.read_input(phase)
    pending = {tuple(r['key']): r for r in roster}
    rows = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        row = pending.pop(key)
        public = replace(prefix, fields=(), reference=())
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        claims = proposals(visible, public, row['history'])
        if claims != proposals(dialogue, public, row['history']):
            raise ValueError('A proposed revision used future text or hidden labels')
        archived = frontier.get(key)
        if archived or any(claims.values()):
            choices, scores, cues, receipts = frame(dialogue, visible, public, prefix, row, original[key], composed[key],
                                                     fixed, runtime, claims, archived)
        else:
            choices = dict.fromkeys((BASE, *MODES), row['choices'][BASE])
            scores = dict.fromkeys((BASE, *MODES), row['scores'][BASE])
            cues, receipts = {}, []
        rows.append({'key': key, 'history': row['history'], 'choices': choices, 'scores': scores, 'peers': row.get('matched', {}),
                     'cues': cues, 'receipts': receipts, 'endpoints': 0})
    if pending or len(rows) != len(roster):
        raise ValueError('The complete frozen roster must be replayed')
    return rows


def effects(rows, mode):
    score = REPLAY.parent.effects(rows, mode)
    selected = REPLAY.parent.scores
    against = {noise: selected(rows, mode, noise)-selected(rows, SHARED, noise) for noise in CHANNELS}
    acquisition_matched = {noise: selected(rows, mode, noise)-selected(rows, ROUTED_SHARED, noise) for noise in CHANNELS}
    clean = against['clean']
    return {**score, 'relative_to_shared': {noise: 100.*float(vals.mean()) for noise, vals in against.items()},
            'relative_to_shared_routed': {noise: 100.*float(vals.mean()) for noise, vals in acquisition_matched.items()},
            'new_clean_repairs': int((clean > 0).sum()), 'new_clean_regressions': int((clean < 0).sum()),
            'clean_repairs_vs_shared_routed': int((acquisition_matched['clean'] > 0).sum()),
            'clean_regressions_vs_shared_routed': int((acquisition_matched['clean'] < 0).sum())}


def compare(rows, mode, family):
    results = {}
    score = REPLAY.parent.scores
    for scenario in CHANNELS:
        controls = (BASE, SHARED, ROUTED_SHARED, *PEERS)
        points = [score(rows, m, scenario) for m in (mode, BASE, SHARED, ROUTED_SHARED)]
        points.extend(score(rows, mode, scenario, m) for m in PEERS)
        rule = {'metrics': ('state',), 'controls': controls}
        results[scenario] = BUDGET.gate.comparisons(rows, np.column_stack(points)[:, :, None], rule, family)['state']
    return results


def match(stage, rows, trace_hash):
    trace = ROOT/'sgd-joint-evidence'/f'{stage}.jsonl.gz'
    if sha(trace) != trace_hash:
        raise ValueError('Original routed shared decoder report changed')
    previous = {tuple(r['key']): r for r in STUDY.SCOPE.parent.load(trace)}
    for row in rows:
        saved = previous.pop(tuple(row['key']))
        for arm, old in ((SHARED, 'extended_carrier'), (ROUTED_SHARED, 'extended_carrier_routed')):
            if row['choices'][arm] != saved['choices'][old] or row['scores'][arm] != saved['scores'][old]:
                raise ValueError(f'The original routed repair did not reproduce at {row["key"]}')
    if previous:
        raise ValueError('The archived repair roster changed')


def run(data, output):
    protocol = BUDGET.gate.pinned_protocol(sgd_candidate=REPLAY.parent.frozen.UPDATE.OFFER_BINDING_MODE)['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, _ = STUDY.AUDIT.load_run(data)
    roster, source = REPLAY.training_roster(protocol)
    train = sweep(data, 'training', roster, fixed, runtime, {})
    prior = ROOT/'sgd-joint-evidence'
    match('training', train, STUDY.AUDIT.read(prior/'freeze.json')['trace'])
    scope = [{m: effects([r for r in train if r['key'][1] in fold['services']], m) for m in MODES}
             for fold in cuts['folds']]
    overall = {m: effects(train, m) for m in MODES}
    trained = [m for m in NEW if overall[m]['clean_repairs_vs_shared_routed']
               and not overall[m]['clean_regressions_vs_shared_routed'] and not overall[m]['all_address_clean_regressions']
               and overall[m]['relative_to_shared_routed']['iid25'] > 1e-12
               and all(f[m]['relative_to_shared_routed']['iid25'] >= -1e-12 for f in scope)]
    selected = max(trained, key=lambda m: overall[m]['relative_to_shared_routed']['iid25'], default='retained')
    output.mkdir()
    trace, freeze = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(trace, train)
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'trace': sha(trace),
                         'reader_assets': assets, 'training_source': source, 'read_budget': 1,
                         'summary': overall, 'training_service_folds': scope, 'selected': selected})
    print('train', selected, {m: (s['clean_repairs_vs_shared_routed'], s['clean_regressions_vs_shared_routed'],
                                  s['relative_to_shared_routed']['iid25'])
                             for m, s in overall.items()}, flush=True)

    roster, _, source = REPLAY.development_roster(runtime)
    frontier = STUDY.AUDIT.read(BUDGET.FRONTIER)
    if frontier['parent'] != source or STUDY.AUDIT.read(BUDGET.VERIFY)['frontier'] != sha(BUDGET.FRONTIER):
        raise ValueError('The original all-address archive changed')
    indexed = {tuple(r['key']): r for r in frontier['records']}
    for row in roster:
        saved = indexed[tuple(row['key'])]
        if row['history'] != [a['paid'] for a in saved['addresses']] or saved['indices'] != {
                'candidate': row['choices'][BASE], **row['matched']}:
            raise ValueError('A baseline acquired a different field')
    dev = sweep(data, 'development', roster, fixed, runtime, indexed)
    match('development', dev, STUDY.AUDIT.read(prior/'development.json')['trace'])
    trace = output/'development.jsonl.gz'
    STUDY.ORIG.dump(trace, dev)
    views = {'all': dev, 'unseen_service': [r for r in dev if r['key'][1] not in cuts['seen_services']]}
    previous = ROOT/'sgd-joint-noise-frontier'/'verification.json'
    family = STUDY.AUDIT.read(previous)['seeded_family']+len(views)*len(CHANNELS)*len(MODES)*(len(PEERS)+3)
    summary = {v: {m: effects(rows, m) for m in MODES} for v, rows in views.items()}
    results = {v: {m: compare(rows, m, family) for m in MODES} for v, rows in views.items()}
    atomic_json(output/'development.json', {'source': sha(__file__), 'freeze': sha(freeze), 'trace': sha(trace),
                'stage': 'previously_used_development', 'selected_on_training': selected, 'read_budget': 1,
                'family': family, 'summary': summary, 'results': results})
    print('development unseen', {m: (s['new_clean_repairs'], s['new_clean_regressions'], s['switched_reads'],
                                     s['relative_to_shared']['iid25']) for m, s in summary['unseen_service'].items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
