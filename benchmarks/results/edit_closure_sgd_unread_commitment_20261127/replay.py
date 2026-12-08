"""Apply public unread-slot claims to the locked SGD response tables."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_unread_commitment as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_composed_acquisition_20261127 import replay as original, verify
from benchmarks.results.edit_closure_sgd_residual_rerank_20261127 import replay as rerank
from experiments.io import atomic_json, sha


AUDIT, BASE, PEERS = original.AUDIT, original.BASE, original.PEERS
SCENARIOS = tuple(original.noise.SCENARIOS)
LOCKED = 'training_selected'
CONTROL_NAMES = (BASE, *PEERS)


def compile_tables(d, r, turn):
    states = state_grid(tuple(map(len, d.domains)))
    carrier = original.compose.CARRIER.policy.carrier_evidence(d, turn)['committed_replace']
    preference = original.compose.replay.policy.preference_edits(d, turn)['fill_blank']
    if (carrier, preference)!=(original.previous.cue(r, 'carrier'), original.previous.cue(r, 'preference')):
        raise ValueError('The frozen public edits changed')
    claims = policy.trace(d, turn)
    historically_present = {i for i, _ in r['history']}
    claims['cross_unit_clear'] = tuple(e for e in claims['cross_unit_clear'] if e.slot not in historically_present)
    claims['all_evidence'] = (claims['description_match'] + claims['accepted_count'] + claims['explicit_indifference']
                              + claims['cross_unit_clear'])
    plans = {}
    for q in sorted(set(r['anchors'].values())):
        paid, stamp = r['history'][q]
        table = np.asarray(r['composed'][q])
        if not 0<=stamp<=turn or len(table)!=len(d.domains[paid])-2 or len(states)!=r['state_count']:
            raise ValueError('An unread edit changed the one-read menu or state grid')
        plans[q] = {BASE: table.tolist()}
        for mode, edits in claims.items():
            answer = policy.apply(table, states, paid, preference | carrier, edits)
            if not np.all((answer>=0) & (answer<len(states))):
                raise ValueError('An unread edit emitted a state outside the schema')
            changed = states[answer]!=states[table]
            if changed[:, paid].any() or np.any(changed.sum(axis=1)>1):
                raise ValueError('The update changed the paid slot or did more than one unread write')
            plans[q][mode] = answer.tolist()
    return plans, claims


def row(d, r, mask_probe):
    turn = r['key'][2]
    visible = original.SCAN.shared.masked(d, turn)
    tables, claims = compile_tables(visible, r, turn)
    if mask_probe:
        blank = replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call))
                                       for t in d.turns))
        if (tables, claims)!=compile_tables(original.SCAN.shared.masked(blank, turn), r, turn):
            raise ValueError('A public edit depended on the label or historical value')

    # Truth and historical contents are used solely to evaluate the compiled tables.
    state = d.turns[turn].reference
    label = int(np.ravel_multi_index(state, tuple(map(len, d.domains))))
    observed = [d.domains[i].index(d.turns[at].earlier_call[d.slots[i]])-2 for i, at in r['history']]
    if r['target']!=label or r['observed']!=observed:
        raise ValueError('The base decoder and evidence rules used different observations')
    payoff = {a: {m: original.score(t, label, observed[q]) for m, t in tables[q].items()}
              for a, q in r['anchors'].items()}
    if any(payoff[a][BASE]!=r['payoff'][q] for a, q in r['anchors'].items()):
        raise ValueError('A frozen control did not reproduce')
    return {'key': r['key'], 'menu': r['history'], 'anchors': r['anchors'], 'label': label,
            'received': observed, 'plans': tables, 'payoff': payoff, 'claims': {m: [asdict(e) for e in edits]
                                                                             for m, edits in claims.items()},
            'mask_probe': mask_probe}


def replay(data, archive, manifest):
    dialogues, _, release = AUDIT.RANK.read_split(data)
    if release!=manifest:
        raise ValueError('The original data release changed')
    native = {(d.cluster, d.service): d for d in dialogues}
    rows = verify.load(archive)
    original.indexed(rows)
    return [row(native[tuple(r['key'][:2])], r, j<3) for j, r in enumerate(rows)]


def selection(rows, split):
    effects = rerank.effects(rows, policy.MODES)
    folds = []
    for f in split['folds']:
        sample = [r for r in rows if r['key'][1] in f['services']]
        if len(sample)!=f['original_frames']:
            raise ValueError('The original training service cut changed')
        folds.append({'services': f['services'], 'frames': len(sample), 'effects': rerank.effects(sample, policy.MODES)})
    admitted = [m for m, e in effects.items() if e['iid25_gain_pp']>original.EPS and e['clean_losses']==0
                and all(f['effects'][m]['iid25_gain_pp']>=-original.EPS for f in folds)]
    return {'mode': max(admitted, key=lambda m: effects[m]['iid25_gain_pp'], default=BASE),
            'admitted': admitted, 'effects': effects, 'folds': folds}


def summarize(rows, mode, family):
    modes = (*policy.MODES, LOCKED)
    baselines = [(BASE, False), *((m, equal) for m in PEERS for equal in (False, True))]
    comparisons = [(s, m, b, equal) for s in SCENARIOS for m in modes for b, equal in baselines]
    def accuracy(s, a, m):
        projected = mode if m==LOCKED else m
        return original.expect(np.asarray([r['payoff'][a][projected] for r in rows]), s)

    differences = np.column_stack([accuracy(s, BASE, m)-accuracy(s, b, m if equal else BASE)
                                   for s, m, b, equal in comparisons])
    differences[np.abs(differences)<original.EPS] = 0.
    intervals, dialogues = AUDIT.REPLAY.archive.intervals(rows, differences, family)
    return {'frames': len(rows), 'dialogues': dialogues, 'effects': rerank.effects(rows, policy.MODES),
            'accuracy_pct': {s: {m: float(100*accuracy(s, BASE, m).mean()) for m in (BASE, *modes)} for s in SCENARIOS},
            'paired_pp': {f'{s}/{m}/{"matched_" if equal else "fixed_"}{b}': interval.tolist()
                          for (s, m, b, equal), interval in zip(comparisons, intervals, strict=True)}}


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ('data', 'run', 'guard', 'output'):
        cli.add_argument('--'+key, type=Path, required=True)
    args = cli.parse_args()
    run = args.run.resolve()
    read = AUDIT.read
    freeze_path, baseline = run/'freeze.json', read(run/'summary.json')
    guard = read(args.guard.resolve()/'development.json')
    anchor = read(freeze_path)
    archive, dev = (run/f'{part}.jsonl.gz' for part in ('training', 'development'))
    if (sha(archive), sha(dev), sha(freeze_path))!=(anchor['training'], baseline['development'], baseline['freeze']):
        raise ValueError('The original archive differs from its receipt')
    split = read(AUDIT.INPUTS['calibrated'])
    args.output.mkdir()
    train = replay(args.data/'train', archive, anchor['dataset'])
    trained = selection(train, split)
    train_path = args.output/'training.json'
    atomic_json(train_path, train)
    lock_path = args.output/'freeze.json'
    atomic_json(lock_path, {**trained, 'source': sha(__file__), 'policy': sha(policy.__file__),
                            'baseline': sha(freeze_path), 'training': sha(train_path), 'read_budget': 1,
                            'previous_family': sha(args.guard.resolve()/'development.json'),
                            'selection': 'positive IID25 pooled, no clean regressions, no negative service fold'})
    print('Training', trained['mode'], trained['effects'], flush=True)
    rows = replay(args.data/'dev', dev, baseline['dataset'])
    known = set(split['seen_services'])
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in known],
              'unseen': [r for r in rows if r['key'][1] not in known]}
    if [len(x) for x in groups.values()]!=[758, 413, 345]:
        raise ValueError('The original SGD development service split changed')
    family = guard['family']+len(groups)*len(SCENARIOS)*(len(policy.MODES)+1)*(1+2*len(PEERS))
    atomic_json(args.output/'development.json', {'freeze': sha(lock_path), 'family': family,
                 'scope': 'archived_development', 'groups': {m: summarize(r, trained['mode'], family) for m, r in groups.items()},
                 'records': rows})


if __name__=='__main__':
    main()
