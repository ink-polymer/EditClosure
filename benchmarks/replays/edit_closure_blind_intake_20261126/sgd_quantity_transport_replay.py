"""Screen repairs and predictive read utility using the original SGD reader."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from benchmarks.edit_closure_sgd_booking_quantities import apply
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha
from . import sgd_argument_ownership_replay as inputs
from . import sgd_quantity_transport as policy
from . import verify_sgd_offer_binding as frozen


STUDY = inputs.study
ROOT = artifact_path(__file__).parent
PEERS = frozen.UPDATE.PEERS
FORECAST = 'forecast_only'
MODES = (*policy.MODES, *(m+'_joint' for m in policy.MODES), FORECAST)
BASE = 'previous'


def response_tables(visible, prefix, fixed, runtime, history):
    selected, panels = None, []
    reads = frozen.UPDATE.PEER_READS
    for start in range(0, len(history), len(reads)):
        indices = list(range(start, min(start+len(reads), len(history))))
        given = dict(zip(reads, indices+[indices[-1]]*(len(reads)-len(indices)), strict=True))
        rows = frozen.UPDATE.response_states(visible, prefix, fixed, runtime, given)
        q, _ = rows['candidate']
        if selected is not None and selected != q:
            raise ValueError('A matched peer changed the frozen candidate read')
        selected = q
        for i, name in zip(indices, PEERS):
            address, emitted = rows[name]
            if history[i] != address:
                raise ValueError('The peer read differs from its locked address')
            panels.append(emitted)
    return history.index(selected), panels


def compile_frame(dialogue, prefix, fixed, runtime, margin, original, composed):
    turn = prefix.turn
    visible = STUDY.ORIG.SCAN.shared.masked(dialogue, turn)
    public = replace(prefix, fields=(), reference=())
    history = [[slot, anchor[0]] for slot, anchor in public.anchors]
    if any(t > turn for _, t in history):
        raise ValueError('The one-read menu includes a future address')
    edits = policy.proposals(visible, public, history)
    if edits != policy.proposals(dialogue, public, history):
        raise ValueError('A numeric candidate depends on hidden annotations')
    incumbent, states = response_tables(visible, public, fixed, runtime, history)
    dims = tuple(map(len, visible.domains))
    grid = state_grid(dims)
    tables = [np.ravel_multi_index(s.T, dims) for s in states]
    anchors = [np.asarray(original['decoded'][str(q)][STUDY.SCOPE.parent.ANCHOR]) for q in range(len(history))]
    protected = STUDY.ORIG.previous.cue(composed, 'carrier') | STUDY.ORIG.previous.cue(composed, 'preference')
    panels = {}
    for mode, proposals in edits.items():
        updated = [apply(b, t, grid, paid, protected, proposals)
                   for b, t, (paid, _) in zip(anchors, tables, history, strict=True)]
        for q, ((paid, _), before, after) in enumerate(zip(history, tables, updated, strict=True)):
            changed = grid[before] != grid[after]
            if (changed[:, paid].any() or not set(np.flatnonzero(changed.any(axis=0))) <= {e.slot for e in proposals}
                    or ((grid[after] != grid[anchors[q]]).sum(axis=1) > 2).any()):
                raise ValueError('A revised response exceeded the frozen closure budget')
        panels[mode] = updated
    affected = any(not np.array_equal(b, n) for p in panels.values() for b, n in zip(tables, p, strict=True))
    scores = {mode: policy.forecast(panel, grid, public) for mode, panel in panels.items()} if affected else {}
    choices = dict.fromkeys((BASE, *MODES), incumbent)
    choices[FORECAST] = policy.choose(policy.forecast(tables, grid, public), incumbent, margin)
    if affected:
        choices.update({m+'_joint': policy.choose(score, incumbent, margin) for m, score in scores.items()})
    # Labels and the real payload are used only after all legal branch predictions and reads are determined.
    target, actual = STUDY.AUDIT.RANK.factual(dialogue, prefix)
    truth = np.ravel_multi_index(target, dims)
    def payoffs(panel):
        return [STUDY.ORIG.score(t, truth, y-2) for t, y in zip(panel, actual, strict=True)]
    baseline = payoffs(tables)
    scored = {mode: payoffs(values) for mode, values in panels.items()}
    return {'key': [prefix.cluster, prefix.service, turn], 'history': history, 'choices': choices,
            'scores': {BASE: baseline, FORECAST: baseline, **scored,
                       **{m+'_joint': values for m, values in scored.items()}},
            'claims': {m: len(proposals) for m, proposals in edits.items()}, 'changed_responses': affected}


def scores(rows, mode, noise, matched=None):
    points = [r['scores'][mode][r['choices'][mode] if matched is None else r['peers'][matched]] for r in rows]
    return STUDY.ORIG.expect(np.asarray(points), noise)


def effects(rows, mode):
    delta = {noise: scores(rows, mode, noise)-scores(rows, BASE, noise) for noise, _, _ in policy.SCENARIOS}
    groups = Counter()
    for r, diff in zip(rows, delta['clean'], strict=True):
        groups[r['key'][0]] += int(diff)
    return {'frames': len(rows), 'switched_reads': sum(r['choices'][mode] != r['choices'][BASE] for r in rows),
            'clean_repairs': int((delta['clean'] > 0).sum()), 'clean_regressions': int((delta['clean'] < 0).sum()),
            'positive_clean_dialogues': sum(v > 0 for v in groups.values()),
            'all_address_clean_regressions': sum(
                sum(a[0] < b[0] for a, b in zip(r['scores'][mode], r['scores'][BASE], strict=True)) for r in rows),
            'delta_pp': {name: 100.*float(values.mean()) for name, values in delta.items()}}


def run(paths):
    mode = frozen.UPDATE.OFFER_BINDING_MODE
    protocol = frozen.gate.pinned_protocol(sgd_candidate=mode)
    runtime = protocol['sgd_prediction']['quantity_revision']
    margin = runtime['quantity_receipt_route']['margin']
    training = paths.phase == 'training'
    training_sha = None
    selected = ()
    if not training:
        lock = frozen.native.read(paths.train_receipt)
        if (lock['phase'] != 'training' or lock['source'] != sha(__file__) or lock['policy'] != sha(policy.__file__)
                or lock['runtime'] != protocol['sgd_prediction']):
            raise ValueError('Development replay requires the exact prior training screen')
        selected = lock['admitted']
        if not selected:
            raise ValueError('No candidate survived the training screen')
        training_sha = sha(paths.train_receipt)
    _, fixed, cuts, *_ = STUDY.AUDIT.load_run(paths.data)
    split, receipts, (_, original, composed) = STUDY.SCOPE.read_input(paths.phase)
    rows = []
    for dialogue, prefix in inputs.stream(paths.data, split):
        key = (prefix.cluster, prefix.service, prefix.turn)
        rows.append(compile_frame(dialogue, prefix, fixed, runtime, margin, original.pop(key), composed.pop(key)))
        if len(rows) % 500 == 0:
            print(paths.phase, len(rows), 'one-read menus reconstructed', flush=True)
    if original or composed or len(rows) != (5629 if training else 758):
        raise ValueError('Original SGD roster did not reproduce')
    summary = {m: effects(rows, m) for m in MODES}
    comparisons, family = {}, None
    if training:
        folds = {i: [r for r in rows if r['key'][1] in fold['services']] for i, fold in enumerate(cuts['folds'])}
        for i, fold in enumerate(cuts['folds']):
            if len(folds[i]) != fold['original_frames']:
                raise ValueError('A frozen held-service group changed')
        groups = {i: {m: effects(panel, m) for m in MODES} for i, panel in folds.items()}
        admitted = [m for m, s in summary.items() if s['delta_pp']['iid25'] > policy.EPS and s['clean_repairs']
                    and not (s['clean_regressions'] or s['all_address_clean_regressions'])
                    and all(v[m]['delta_pp']['iid25'] >= -policy.EPS for v in groups.values())]
    else:
        admitted = list(selected)
        root = ROOT/'sgd-offer-binding'
        archived = frozen.native.read(root/'development.json')
        base = frozen.archived.PARENT/'development.jsonl.gz'
        peer_archive = STUDY.ROOT/'development.jsonl.gz'
        if (archived['baseline_sha256'] != sha(base) or archived['training_sha256'] != runtime[mode]['freeze']
                or STUDY.AUDIT.read(STUDY.ROOT/'summary.json')['development'] != sha(peer_archive)):
            raise ValueError('The frozen development comparisons changed')
        base_rows, peers = [STUDY.ORIG.indexed(STUDY.SCOPE.parent.load(path)) for path in (base, peer_archive)]
        patches = {tuple(r['key']): r['modes'][archived['selected']] for r in archived['changes'] if r['modes']}
        for r in rows:
            key = tuple(r['key'])
            old, peer = base_rows.pop(key), peers.pop(key)
            q = r['choices'][BASE]
            patched = patches.pop(key, None)
            if old['address'] != q or old['history'] != r['history']:
                raise ValueError(f'Frozen candidate address changed at {key}')
            r['peers'] = peer['peers']
            for method, index in {'candidate': q, **r['peers']}.items():
                expected = old['expectations'][method] if patched is None else patched['after'][index]
                if r['scores'][BASE][index] != expected:
                    raise ValueError(f'Frozen response score changed at {key}/{method}')
        if base_rows or peers or patches:
            raise ValueError('The historical matched roster did not reproduce')
        views = {'all': rows, 'unseen': [r for r in rows if r['key'][1] not in cuts['seen_services']]}
        groups = {g: {m: effects(panel, m) for m in admitted} for g, panel in views.items()}
        family = archived['family'] + len(views)*len(policy.SCENARIOS)*len(MODES)*(len(PEERS)+1)
        rule = {'metrics': ['state'], 'controls': [BASE, *PEERS]}
        comparisons = {g: {m: {n: frozen.gate.comparisons(panel, np.column_stack((scores(panel, m, n),
            scores(panel, BASE, n), *(scores(panel, m, n, p) for p in PEERS)))[:, :, None], rule, family)['state']
            for n, _, _ in policy.SCENARIOS} for m in admitted} for g, panel in views.items()}
    atomic_json(paths.output, {'stage': 'sgd_quantity_transport', 'source': sha(__file__), 'policy': sha(policy.__file__),
        'runtime': protocol['sgd_prediction'], 'phase': paths.phase, 'original_inputs': receipts, 'read_budget': 1,
        'margin': margin, 'training': training_sha, 'admitted': admitted, 'groups': groups, 'summary': summary,
        'family': family, 'comparisons': comparisons, 'records': rows})
    print(paths.phase, admitted, summary, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output', 'train-receipt'):
        cli.add_argument('--'+flag, type=Path, required=flag != 'train-receipt')
    cli.add_argument('--phase', choices=('training', 'development'), required=True)
    args = cli.parse_args()
    if args.phase == 'development' and args.train_receipt is None:
        cli.error('--train-receipt is required for development')
    run(args)
