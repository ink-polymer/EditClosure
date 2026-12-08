"""Replay no-preference updates on the frozen SGD single-read decisions."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_preference_scope as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_accepted_itinerary_20261127 import replay as carrier
from experiments.io import atomic_json, sha


AUDIT, SCAN, ALLOCATION = carrier.AUDIT, carrier.SCAN, carrier.ALLOCATION
BASE, PEERS = carrier.BASE, carrier.PEERS
MODES = policy.MODES
PRIOR = Path(carrier.__file__).resolve().parent/'run'


def collect(dialogue, row, patch, matched=None):
    states = state_grid(tuple(map(len, dialogue.domains)))
    tables = {BASE: np.asarray(row['candidate_table'], dtype=np.int64), **(matched or {})}
    target = row['target']
    if tuple(states[target]) != dialogue.turns[row['key'][2]].reference:
        raise ValueError('The frozen state ID refers to a different native reference')
    observed = {arm: row['observed'][row['addresses'][arm]] for arm in tables}
    for arm, table in tables.items():
        np.testing.assert_allclose(ALLOCATION.accuracy(table, target, observed[arm]), row['old'][arm], atol=1e-12, rtol=0)
    trials = {m: {a: policy.preference_write(t, states, patch[m], m) for a, t in tables.items()} for m in MODES}
    scores = {m: ({a: ALLOCATION.accuracy(t, target, observed[a]) for a, t in trials[m].items()}
                  if patch[m] else row['old']) for m in MODES}
    return {'key': row['key'], 'target': target, 'addresses': row['addresses'], 'observed': row['observed'], 'old': row['old'],
            'candidate_table': row['candidate_table'], 'patches': patch, 'new': scores,
            'edited_tables': {m: by_arm[BASE].tolist() for m, by_arm in trials.items()},
            'peer_tables': {a: t.tolist() for a, t in tables.items() if a != BASE},
            'peer_edited_tables': {m: {a: t.tolist() for a, t in by_arm.items() if a != BASE} for m, by_arm in trials.items()}}


def train(data, archive):
    source, _, manifest = AUDIT.RANK.read_split(data/'train')
    if manifest != AUDIT.read(AUDIT.INPUTS['reader_freeze'])['datasets'][0]:
        raise ValueError('The original training set changed')
    by_key = {(x.cluster, x.service): x for x in source}
    rows = []
    for item in archive:
        k, s, t = item['key']
        d = by_key[k, s]
        rows.append(collect(d, item, policy.preference_edits(SCAN.shared.masked(d, t), t)))
    if len(rows) != 5629:
        raise ValueError('A frozen training frame is missing')
    return rows, manifest


def develop(data, archive):
    stream, frozen, split, _, _, manifest = AUDIT.load_run(data)
    by_key = {tuple(r['key']): r for r in archive}
    allocated = {tuple(r['key']): r for r in carrier.parent.packet(carrier.parent.ROOT, 'development')['records']}
    addresses = {tuple(r['key']): r['addresses'] for r in AUDIT.read(SCAN.ORIGINAL/'development.json')['records']}
    mode = AUDIT.read(carrier.parent.ROOT/'freeze.json')['mode']
    rows = []
    for d, p in stream:
        key = p.cluster, p.service, p.turn
        row, original, legacy = by_key.pop(key), allocated.pop(key), addresses.pop(key)
        visible = SCAN.shared.masked(d, p.turn)
        patch = policy.preference_edits(visible, p.turn)
        matched = None
        if any(patch.values()):
            states, _, _, anchors, history, _, tables = ALLOCATION.public(visible, p, frozen, legacy)
            if (anchors, history) != (row['addresses'], original['history']):
                raise ValueError('A matched arm changed its legal historical address')
            np.testing.assert_array_equal(states, state_grid(tuple(map(len, d.domains))))
            np.testing.assert_array_equal(tables[anchors[BASE]][mode][0], row['candidate_table'])
            matched = {a: tables[q][mode][0] for a, q in anchors.items() if a != BASE}
        rows.append(collect(d, row, patch, matched))
    if by_key or allocated or addresses or len(rows) != 758:
        raise ValueError('The original development frame coverage changed')
    return rows, manifest, set(split['seen_services'])


def summarize(rows, seen, family):
    groups = {'all': rows, 'seen': [r for r in rows if r['key'][1] in seen],
              'unseen': [r for r in rows if r['key'][1] not in seen]}
    comparisons = [(m, base) for m in MODES for base in ('old', *PEERS)]
    answer = {}
    for name, group in groups.items():
        differences = np.column_stack([[r['new'][m][BASE][0]-(r['old'][BASE][0] if base == 'old' else r['new'][m][base][0])
                                        for r in group] for m, base in comparisons])
        differences[np.abs(differences)<1e-12] = 0.
        limits, dialogues = AUDIT.REPLAY.archive.intervals(group, differences, family)
        answer[name] = {'frames': len(group), 'dialogues': dialogues,
                        'accuracy_pct': {m: 100*float(np.mean([r['new'][m][BASE][0] for r in group])) for m in MODES},
                        'effects': {m: carrier.parent.effects(group, m) for m in MODES},
                        'delta_pp': {f'{m}/{base}': v.tolist() for (m, base), v in zip(comparisons, limits, strict=True)}}
    return answer


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    last = AUDIT.read(PRIOR/'freeze.json')
    train_path, dev_path = PRIOR/'training.json', PRIOR/'development.json'
    if (last['source'], last['policy'], last['training'], last['one_read'], last['rate']) != (
            sha(carrier.__file__), sha(carrier.policy.__file__), sha(train_path), 1, .25):
        raise ValueError('The frozen replay inputs do not match the prior experiment')
    args.output.mkdir()
    training, manifest = train(args.data, AUDIT.read(train_path)['records'])
    effects = {m: carrier.parent.effects(training, m) for m in MODES}
    candidates = [m for m in MODES if effects[m]['delta_pp']>0 and effects[m]['clean_regressions']==0]
    choice = max(candidates, key=lambda m: effects[m]['delta_pp'], default='original')
    path = args.output/'training.json'
    atomic_json(path, {'records': training, 'effects': effects, 'dataset': manifest})
    freeze = args.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'previous': sha(PRIOR/'freeze.json'),
                         'training': sha(path), 'selected': choice, 'one_read': 1, 'rate': .25, 'margin': last['margin']})
    print('Training', effects, 'selected', choice, flush=True)
    inherited = AUDIT.read(dev_path)
    if inherited['freeze'] != sha(PRIOR/'freeze.json'):
        raise ValueError('The previous development scores are not bound to the matching policy')
    rows, manifest, seen = develop(args.data, inherited['records'])
    family = inherited['family']+3*len(MODES)*(1+len(PEERS))
    summary = summarize(rows, seen, family)
    atomic_json(args.output/'development.json', {'records': rows, 'summary': summary, 'dataset': manifest,
                                                 'family': family, 'freeze': sha(freeze)})
    print({k: v['effects'] for k, v in summary.items()}, flush=True)


if __name__ == '__main__':
    main()
