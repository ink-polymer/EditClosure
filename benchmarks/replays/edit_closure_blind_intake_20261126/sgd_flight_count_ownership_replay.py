"""Replay flight-count ownership with shared one-read updates on pinned train and dev."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_flight_count_ownership as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from experiments.io import atomic_json, sha
from . import sgd_scoped_revisions_replay as prior
from . import verify_sgd_scoped_revisions as checks


STUDY, REPLAY, ROOT = prior.STUDY, prior.REPLAY, prior.ROOT
BASE, PEERS, SCENARIOS = 'previous', prior.PEERS, prior.CHANNELS
ARMS = ('companions', 'quote_after_reopen', 'combined_scoped', 'combined_persistent')
ORIGINAL = ROOT/'sgd-scoped-revisions'


def solve_frame(dialogue, prefix, visible, public, roster, archive, anchors, composed, fixed, runtime, controls):
    history = roster['history']
    chosen, states = REPLAY.parent.response_tables(visible, public, fixed, runtime, history)
    if chosen != roster['choices'][prior.BASE] or history != [[i, r[0]] for i, r in public.anchors]:
        raise ValueError('The pinned native read menu changed')
    dims = tuple(map(len, dialogue.domains))
    grid = state_grid(dims)
    core = [np.ravel_multi_index(t.T, dims) for t in states]
    frozen = [np.asarray(anchors['decoded'][str(q)][STUDY.SCOPE.parent.ANCHOR]) for q in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    prior_edits = prior.proposals(visible, public, history)[prior.TENTATIVE]
    initial, terminal = prior.joint.repaired_tables(core, frozen, grid, history, protected, prior_edits)
    receipts = prior.policy.receipts(visible, prefix.turn, history, allow_tentative=False)
    margin = runtime['booking_receipt_route']['margin']
    q = prior.route.choose(initial, grid, history, chosen, terminal, receipts, margin)['uniform_and_rotation']
    menus = {BASE: initial}
    selections = dict.fromkeys((BASE, *ARMS), q)
    for name, edits in controls.items():
        revised = [policy.compose(a, core[i], initial[i], grid, paid, protected, edits)
                   for i, (a, (paid, _)) in enumerate(zip(frozen, history, strict=True))]
        targets = dict(terminal)
        for old, new, a, (paid, _) in zip(initial, revised, frozen, history, strict=True):
            before, after = grid[old], grid[new]
            changed = before != after
            if (changed[:, paid].any() or (changed.sum(axis=1)>1).any() or ((grid[a] != after).sum(axis=1)>2).any()
                    or any(np.any(changed[:, i] & (after[:, i] != value)) for i, value in protected.items())):
                raise ValueError('Composing the count update violated the original one-read closure')
        for e in edits:
            if e.slot in targets and e.value != targets[e.slot]:
                raise ValueError('The new evidence contradicts a pinned target')
            if any(np.any(grid[a][:, e.slot] != grid[b][:, e.slot]) for a, b in zip(initial, revised, strict=True)):
                targets[e.slot] = e.value
        menus[name] = revised
        if any(not np.array_equal(a, b) for a, b in zip(initial, revised, strict=True)):
            selections[name] = prior.route.choose(revised, grid, history, q, targets, receipts, margin)['uniform_and_rotation']
    target, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    gold = np.ravel_multi_index(target, dims)
    points = {name: [STUDY.ORIG.score(a, gold, y-2) for a, y in zip(menu, actual, strict=True)]
              for name, menu in menus.items()}
    if selections[BASE] != archive['choices']['with_receipts'] or points[BASE] != archive['scores']['with_receipts']:
        raise ValueError('The prior revision with routing failed to reproduce on an edited frame')
    cues = {name: [{'slot': dialogue.slots[e.slot], 'source': e.source, 'correct': bool(e.value == target[e.slot])}
                   for e in edits] for name, edits in controls.items()}
    return selections, points, cues


def sweep(data, phase, roster, fixed, runtime, receipt):
    p = ORIGINAL/f'{phase}.jsonl.gz'
    if sha(p) != receipt:
        raise ValueError('The prior run or matched read trace changed')
    inherited = {tuple(r['key']): r for r in checks.load(p)}
    split, _, (_, base, composed) = STUDY.SCOPE.read_input(phase)
    pending = {tuple(r['key']): r for r in roster}
    result = []
    for dialogue, prefix in REPLAY.parent.inputs.stream(data, split):
        key = prefix.cluster, prefix.service, prefix.turn
        old, row = inherited.pop(key), pending.pop(key)
        if old['history'] != row['history'] or old['peers'] != row.get('matched', {}):
            raise ValueError('The original history or peer lookups changed')
        visible = STUDY.ORIG.SCAN.shared.masked(dialogue, prefix.turn)
        public = replace(prefix, fields=(), reference=())
        bags, quoted, rescoped = policy.proposals(visible, prefix.turn, row['history'])
        if (bags, quoted, rescoped) != policy.proposals(dialogue, prefix.turn, row['history']):
            raise ValueError('A quantity claim depends on held-out values')
        claims = dict(zip(ARMS, (bags, rescoped, (*bags, *rescoped), (*bags, *quoted)), strict=True))
        if any(claims.values()):
            choices, scores, cues = solve_frame(dialogue, prefix, visible, public, row, old, base[key], composed[key],
                                               fixed, runtime, claims)
        else:
            choices = dict.fromkeys((BASE, *ARMS), old['choices']['with_receipts'])
            scores = dict.fromkeys((BASE, *ARMS), old['scores']['with_receipts'])
            cues = {}
        result.append({'key': key, 'history': row['history'], 'peers': old['peers'], 'choices': choices,
                       'scores': scores, 'cues': cues, 'endpoints': 0})
    if inherited or pending or len(result) != len(roster):
        raise ValueError('Frozen roster must be reproduced in full')
    return result


def effects(rows, m):
    stats = REPLAY.parent.effects(rows, m)
    cues = Counter((c['slot'], c['correct']) for r in rows for c in r['cues'].get(m, ()))
    return {**stats, 'evidence': [{'slot': s, 'correct': b, 'claims': n} for (s,b), n in sorted(cues.items())]}


def run(data, output):
    gate = prior.BUDGET.gate
    protocol = gate.pinned_protocol(sgd_candidate=REPLAY.parent.frozen.UPDATE.OFFER_BINDING_MODE)['sgd_prediction']
    runtime = protocol['quantity_revision']
    _, fixed, cuts, _, assets, _ = STUDY.AUDIT.load_run(data)
    parent_train, parent_dev = map(STUDY.AUDIT.read, (ORIGINAL/'freeze.json', ORIGINAL/'development.json'))
    if (parent_train['source'] != sha(prior.__file__) or parent_train['policy'] != sha(prior.policy.__file__)
            or parent_dev['freeze'] != sha(ORIGINAL/'freeze.json')):
        raise ValueError('Original scoped revision sources changed')
    snap, trace = REPLAY.training_roster(protocol)
    train = sweep(data, 'training', snap, fixed, runtime, parent_train['trace'])
    folds = [[r for r in train if r['key'][1] in fold['services']] for fold in cuts['folds']]
    if any(len(r) != f['original_frames'] for r, f in zip(folds, cuts['folds'], strict=True)):
        raise ValueError('Original four training folds changed')
    folds = [{m: effects(r, m) for m in ARMS} for r in folds]
    fit = {m: effects(train, m) for m in ARMS}
    passing = [m for m in ARMS if fit[m]['clean_repairs'] and not fit[m]['all_address_clean_regressions']
               and not fit[m]['clean_regressions'] and fit[m]['delta_pp']['iid25'] > 1e-12
               and all(f[m]['delta_pp']['iid25'] >= -1e-12 for f in folds)]
    chosen = max(passing, key=lambda m: fit[m]['delta_pp']['iid25'], default='retained')
    output.mkdir()
    train_path, freeze = output/'training.jsonl.gz', output/'freeze.json'
    STUDY.ORIG.dump(train_path, train)
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'trace': sha(train_path),
                         'parent': sha(ORIGINAL/'freeze.json'), 'training': trace, 'assets': assets, 'read_budget': 1,
                         'modes': fit, 'folds': folds, 'selected': chosen})
    print('train', chosen, {m: (s['clean_repairs'], s['clean_regressions'], s['delta_pp']['iid25'], s['evidence'])
                            for m,s in fit.items()}, flush=True)

    snap, _, _ = REPLAY.development_roster(runtime)
    dev = sweep(data, 'development', snap, fixed, runtime, parent_dev['trace'])
    dev_path = output/'development.jsonl.gz'
    STUDY.ORIG.dump(dev_path, dev)
    views = {'all': dev, 'unseen': [r for r in dev if r['key'][1] not in cuts['seen_services']]}
    family = parent_dev['family']+len(views)*len(ARMS)*len(SCENARIOS)*(len(PEERS)+1)
    stats = {v: {m: effects(r, m) for m in ARMS} for v, r in views.items()}
    comparisons = {v: {m: prior.joint.compare(r, m, family) for m in ARMS} for v, r in views.items()}
    atomic_json(output/'development.json', {'source': sha(__file__), 'freeze': sha(freeze), 'trace': sha(dev_path),
                'parent': sha(ORIGINAL/'development.json'), 'stage': 'previously_used_development',
                'family': family, 'read_budget': 1, 'summary': stats, 'comparisons': comparisons, 'selected': chosen})
    print('unseen', {m: (s['clean_repairs'], s['clean_regressions'], s['delta_pp']['iid25'], s['evidence'])
                     for m,s in stats['unseen'].items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    run(args.data, args.output)
