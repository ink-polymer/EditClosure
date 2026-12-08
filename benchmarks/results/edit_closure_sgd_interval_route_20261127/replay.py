"""Compare exact read-switch certificates after the frozen unread-slot edits."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from benchmarks import edit_closure_sgd_interval_route as policy
from benchmarks.results.edit_closure_sgd_unread_commitment_20261127 import replay as unread
from experiments.io import atomic_json, sha


ORIG, AUDIT, BASE = unread.original, unread.AUDIT, unread.BASE
EPS, MARGIN = ORIG.EPS, ORIG.MARGIN
LOCKED = 'training_selected'
ARMS = ('posterior_mean', 'posterior_consensus', 'full_dominance', 'text_dominance',
        'role_dominance', 'text_clean', 'role_clean', 'noise_frequency')
CONDITIONAL = {'full_dominance': ('full', 'iid25'), 'text_dominance': ('text', 'iid25'),
               'role_dominance': ('role', 'iid25'), 'text_clean': ('text', 'clean'),
               'role_clean': ('role', 'clean'), 'noise_frequency': ('text', 'clean')}


def public(d, p, fixed, src, mode):
    counterfactual = {**src, 'anchors': {str(i): i for i in range(len(src['history']))}}
    by_read, claims = unread.compile_tables(d, counterfactual, p.turn)
    tables = tuple(np.asarray(by_read[q][mode]) for q in range(len(by_read)))
    ref = src['incumbent']
    menus = tuple(AUDIT.budget.decode.branches(d, p, *fixed[:2]))
    states, prior = menus[0].states, menus[0].prior
    transport = ORIG.ALLOCATION.prior.TRANSPORT
    recap = ORIG.ALLOCATION.PRIOR.PRIOR.confirmed.prior.recap_guard
    historical = tuple(recap.expand_support(d, i, stamp, AUDIT.evidence.historical_masks(d, i, stamp, p.turn)[-1])
                       for i, stamp in src['history'])
    statewise = policy.bounds(tables, historical, ref)
    full = policy.bounds(tables, tuple(np.ones_like(mask) for mask in historical), ref)
    _, initial_scope = ORIG.ALLOCATION.PRIOR.parent.scopes(d, p.turn, states)
    preference = ORIG.previous.cue(src, 'preference')
    carrier = ORIG.previous.cue(src, 'carrier')
    projected = ORIG.compose.replay.policy.preference_write(np.flatnonzero(initial_scope), states, preference, 'fill_blank')
    projected = ORIG.compose.CARRIER.policy.write_carrier(projected, states, carrier, 'committed_replace')
    role = initial_scope.copy()
    for slot, _ in src['history']:
        role[unread.policy.apply(projected, states, slot, preference | carrier, claims.get(mode, ()))] = True
    every = np.ones_like(statewise.states, dtype=bool)
    visible = role[statewise.states]
    probability = prior[statewise.states]
    odds = []
    for menu, table, support in zip(menus, tables, historical, strict=True):
        np.testing.assert_array_equal(menu.states, states)
        np.testing.assert_array_equal(menu.prior, prior)
        laws = transport.forecasts((menu.noisy_joint/menu.prior)[:, statewise.states], support, probability)
        odds.append(transport.expectation(laws, table, statewise.states))
    gain = np.asarray(odds)-odds[ref]
    average = gain.mean(axis=1)
    worst = gain.min(axis=1)
    friction = statewise.expected_noise_gain(probability)
    allowable = {
        'posterior_mean': np.ones(len(tables), dtype=bool),
        'posterior_consensus': np.ones(len(tables), dtype=bool),
        'full_dominance': full.lower(every),
        'text_dominance': statewise.lower(every),
        'role_dominance': statewise.lower(visible),
        'text_clean': statewise.lower(every, clean_only=True),
        'role_clean': statewise.lower(visible, clean_only=True),
        'noise_frequency': statewise.lower(every, clean_only=True),
    }
    panels = dict.fromkeys(ARMS, average)
    panels.update(posterior_consensus=worst, noise_frequency=friction)
    choices = {m: policy.select(panels[m], allowed, ref, MARGIN) for m, allowed in allowable.items()}
    return {'tables': [t.tolist() for t in tables], 'supports': [s.tolist() for s in historical], 'role': np.flatnonzero(role).tolist(),
            'choices': choices, 'allowed': {m: a.tolist() for m, a in allowable.items()},
            'gain': {m: a.tolist() for m, a in panels.items()}}


def evaluate(d, p, fixed, r, frozen, mode, audit):
    key = [p.cluster, p.service, p.turn]
    history = [[i, stamp] for i, (stamp, *_) in p.anchors]
    if r['key']!=key or history!=r['history'] or any(stamp>p.turn for _, stamp in history):
        raise ValueError('A read is no longer legal on the native prefix')
    plan = public(ORIG.SCAN.shared.masked(d, p.turn), p, fixed, r, mode)
    if audit:
        blank = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call)) for t in d.turns))
        if plan!=public(ORIG.SCAN.shared.masked(blank, p.turn), p, fixed, r, mode):
            raise ValueError('A public route used labels or hidden log values')
    for q in r['anchors'].values():
        if plan['tables'][q]!=frozen['plans'][str(q)][mode]:
            raise ValueError('Changing the read menu changed a fixed response table')

    truth, receipts = AUDIT.RANK.factual(d, p)
    target = int(np.ravel_multi_index(truth, tuple(map(len, d.domains))))
    observed = [v-2 for v in receipts]
    if r['target']!=target or r['observed']!=observed:
        raise ValueError('A private response changed between archived replays')
    payoff = np.asarray([ORIG.score(t, target, y) for t, y in zip(plan['tables'], observed, strict=True)])
    ref = r['incumbent']
    genuine = np.asarray([not any(mask) or mask[y] for mask, y in zip(plan['supports'], observed, strict=True)])
    public_role = target in plan['role']
    coverage = {}
    for arm, (support, scenario) in CONDITIONAL.items():
        mask = np.asarray(plan['allowed'][arm])
        if support!='full':
            mask &= genuine & genuine[ref]
        if support=='role':
            mask &= public_role
        delta = ORIG.expect(payoff, scenario)-ORIG.expect(payoff[ref], scenario)
        if np.any(mask & (delta < -EPS)):
            raise ValueError(f'Pairwise lower bound failed under its assumptions for {arm}')
        if support=='full':
            clean = payoff[:, 0]-payoff[ref, 0]
            if np.any(mask & (clean < -EPS)):
                raise ValueError('At this rate no loss of clean support can be dominated by uniform noise')
        coverage[arm] = bool(mask[plan['choices'][arm]])
    return {**plan, 'key': key, 'payoff': payoff.tolist(), 'target': target, 'received': observed,
            'anchors': r['anchors'], 'history': history, 'coverage': coverage, 'mask_probe': audit}


def stream(source, fixed, old, prior, mode):
    inputs, frozen = (ORIG.indexed(rows) for rows in (old, prior))
    output = []
    for d, p in source:
        key = p.cluster, p.service, p.turn
        output.append(evaluate(d, p, fixed, inputs.pop(key), frozen.pop(key), mode, len(output)<3))
        if len(output)%1000==0:
            print(f'Compiled {len(output)} one-read menus', flush=True)
    if inputs or frozen:
        raise ValueError('Some key frames were omitted from the route replay')
    return output


def effects(rows):
    comparison = {}
    for method in ARMS:
        base = np.asarray([r['payoff'][r['anchors'][BASE]] for r in rows])
        new = np.asarray([r['payoff'][r['choices'][method]] for r in rows])
        delta = ORIG.expect(new, 'iid25')-ORIG.expect(base, 'iid25')
        moved = [r for r in rows if r['choices'][method]!=r['anchors'][BASE]]
        comparison[method] = {'gain_pp': float(100*delta.mean()), 'clean_repairs': int(np.sum(new[:, 0]>base[:, 0])),
                              'clean_losses': int(np.sum(new[:, 0]<base[:, 0])), 'switches': len(moved),
                              'outside_assumptions': sum(not r['coverage'].get(method, True) for r in moved)}
    return comparison


def train(rows, split):
    folds = []
    for fold in split['folds']:
        cohort = [r for r in rows if r['key'][1] in fold['services']]
        if len(cohort)!=fold['original_frames']:
            raise ValueError('The original service cuts differ')
        folds.append({'services': fold['services'], 'n': len(cohort), 'effects': effects(cohort)})
    total = effects(rows)
    admitted = [m for m, e in total.items() if e['gain_pp']>EPS and not e['clean_losses']
                and not e['outside_assumptions'] and all(f['effects'][m]['gain_pp']>=-EPS for f in folds)]
    return {'selected': max(admitted, key=lambda m: total[m]['gain_pp'], default=BASE),
            'admitted': admitted, 'folds': folds, 'effects': total}


def summarize(rows, selected, family):
    arms = (BASE, *ORIG.PEERS, *ARMS, LOCKED)
    reports = {}
    deltas, keys = [], []
    pairs = [*((m, BASE) for m in ARMS), *((LOCKED, b) for b in (BASE, *ORIG.PEERS)),
             *((f'ceiling_{m}', b) for m, b in (('all', BASE), *(('all', p) for p in ORIG.PEERS)))]
    for s in unread.SCENARIOS:
        scores = {}
        for arm in arms:
            mode = selected if arm==LOCKED else arm
            scores[arm] = ORIG.expect(np.asarray([r['payoff'][r['anchors'].get(mode, r['choices'].get(mode))] for r in rows]), s)
        scores['ceiling_all'] = np.asarray([ORIG.expect(np.asarray(r['payoff']), s).max() for r in rows])
        for m in CONDITIONAL:
            scores[f'ceiling_{m}'] = np.asarray([ORIG.expect(np.asarray(r['payoff']), s)[r['allowed'][m]].max() for r in rows])
        for m, b in pairs:
            deltas.append(scores[m]-scores[b])
            keys.append((s, m, b))
        reports[s] = {'accuracy_pct': {m: float(100*v.mean()) for m, v in scores.items()}, 'paired_pp': {}}
    diff = np.column_stack(deltas)
    diff[np.abs(diff)<EPS] = 0.
    intervals, n = AUDIT.REPLAY.archive.intervals(rows, diff, family)
    for (s, m, b), bounds in zip(keys, intervals, strict=True):
        reports[s]['paired_pp'][f'{m}/{b}'] = bounds.tolist()
    return {'frames': len(rows), 'dialogues': n, 'effects': effects(rows), 'scenarios': reports}


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'prior', 'edits', 'output'):
        cli.add_argument('--'+key, type=Path, required=True)
    args = cli.parse_args()
    original, edits = args.prior.resolve(), args.edits.resolve()
    read = AUDIT.read
    origin_lock, dev_lock = read(original/'freeze.json'), read(original/'summary.json')
    edit_lock_path, edit_dev_path = edits/'freeze.json', edits/'development.json'
    rule, source = read(edit_lock_path), read(edit_dev_path)
    training, development = (original/f'{s}.jsonl.gz' for s in ('training', 'development'))
    if (sha(original/'freeze.json'), sha(training), sha(development), sha(edits/'training.json'), sha(edit_lock_path),
        sha(unread.__file__), sha(unread.policy.__file__)) != (
            rule['baseline'], origin_lock['training'], dev_lock['development'], rule['training'], source['freeze'],
            rule['source'], rule['policy']):
        raise ValueError('The revised decoder and factual traces must be frozen')
    args.output.mkdir()
    dev_stream, fixed, cut, _, inputs, dev_manifest = AUDIT.load_run(args.data)
    native, _, manifest = AUDIT.RANK.read_split(args.data/'train')
    if (inputs, manifest, dev_manifest)!=(origin_lock['inputs'], origin_lock['dataset'], dev_lock['dataset']):
        raise ValueError('The reader or benchmark release differs from the original')
    reader = joblib.load(AUDIT.RESULTS/AUDIT.INPUTS['reader'])
    calibration = read(AUDIT.INPUTS['calibration'])
    train_rows = stream(ORIG.SCAN.shared.frame_rows(native, reader, calibration), fixed, unread.verify.load(training),
                        read(edits/'training.json'), rule['mode'])
    chosen = train(train_rows, cut)
    prior_path = args.output/'training.jsonl.gz'
    ORIG.dump(prior_path, train_rows)
    lock_path = args.output/'freeze.json'
    atomic_json(lock_path, {**chosen, 'source': sha(__file__), 'policy': sha(policy.__file__), 'training': sha(prior_path),
                            'edits': sha(edit_lock_path), 'read_budget': 1, 'margin': MARGIN, 'rate': .25})
    print('Training choice', chosen['selected'], chosen['effects'], flush=True)
    dev = stream(dev_stream, fixed, unread.verify.load(development), source['records'], rule['mode'])
    seen = set(cut['seen_services'])
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    if [len(r) for r in groups.values()]!=[758, 413, 345]:
        raise ValueError('The original service cuts changed')
    dev_path = args.output/'development.jsonl.gz'
    ORIG.dump(dev_path, dev)
    family = source['family']+len(groups)*len(unread.SCENARIOS)*(len(ARMS)+2*(len(ORIG.PEERS)+1))
    atomic_json(args.output/'summary.json', {'scope': 'archived_development', 'family': family, 'development': sha(dev_path),
                                             'freeze': sha(lock_path), 'groups': {m: summarize(rows, chosen['selected'], family)
                                                                                 for m, rows in groups.items()}})


if __name__=='__main__':
    main()
