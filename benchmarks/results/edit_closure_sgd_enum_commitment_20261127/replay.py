"""Evaluate categorical corrections on the original locked training and development frames."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_enum_commitment as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_same_address_allocation_20261126 import replay as allocation
from experiments.io import atomic_json, sha


AUDIT, SCAN = allocation.AUDIT, allocation.SCAN
BASE = allocation.BASE
PEERS = allocation.PEERS
ARMS = ('literal', 'longest', 'recap', 'carry', 'echo')
ROOT = Path(allocation.__file__).resolve().parent/'run'
INHERITED = AUDIT.RESULTS/'edit_closure_sgd_joint_transport_20261126/run/development.json'


def packet(root, split):
    lock = AUDIT.read(root/'freeze.json')
    path = root/f'{split}.json'
    if lock[split] != sha(path) or (lock['rate'], lock['one_read']) != (.25, 1):
        raise ValueError('An archived one-read table does not match its freeze')
    return AUDIT.read(path)


def original_table(raw, frozen, arm, mode):
    q = frozen['addresses'][arm]
    table = np.asarray(raw['tables'][q], dtype=np.int64)
    for response, state in frozen['audit'][mode]['edits']:
        table[response] = state
    return table


def measure(dialogue, frozen, raw, mode, controls=None):
    cluster, service, turn = frozen['key']
    if (dialogue.cluster, dialogue.service) != (cluster, service) or frozen['key'] != raw['key']:
        raise ValueError('The archived frame does not match its native dialogue')
    visible = SCAN.shared.masked(dialogue, turn)
    patches = policy.commitments(visible, turn)
    states = state_grid(tuple(map(len, dialogue.domains)))
    # The incumbent is already compiled for all possible responses at its one address.
    baseline = original_table(raw, frozen, BASE, mode)
    tables = {BASE: baseline, **(controls or {})}
    variants = {m: {arm: policy.write_table(table, states, patch) for arm, table in tables.items()}
                for m, patch in patches.items()}
    target, observed = frozen['target'], frozen['received']
    expected = [dialogue.domains[i].index(dialogue.turns[t].earlier_call[dialogue.slots[i]])-2
                for i, t in frozen['history'] if t <= turn]
    if (tuple(states[target]) != tuple(dialogue.turns[turn].reference) or observed != expected
            or raw['history'] != frozen['history'] or raw['target'] != target or raw['observed'] != observed):
        raise ValueError('The native reference or legal historical response changed')
    original = {arm: values[mode] for arm, values in frozen['new'].items()}
    for arm, table in tables.items():
        q = frozen['addresses'][arm]
        np.testing.assert_allclose(allocation.accuracy(table, target, observed[q]), original[arm], atol=1e-12, rtol=0.)
    scores = {m: {arm: allocation.accuracy(table, target, observed[frozen['addresses'][arm]])
                  for arm, table in plans.items()} if any(patches.values()) else original
              for m, plans in variants.items()}
    return {'key': frozen['key'], 'addresses': frozen['addresses'], 'patches': patches, 'old': original, 'new': scores,
            'target': int(target), 'observed': observed,
            'candidate_table': baseline.tolist(),
            'edited_tables': {m: plans[BASE].tolist() for m, plans in variants.items()},
            'peer_tables': {arm: t.tolist() for arm, t in tables.items() if arm != BASE},
            'peer_edited_tables': {m: {arm: t.tolist() for arm, t in plans.items() if arm != BASE}
                                   for m, plans in variants.items()}}


def effects(rows, m, arm=BASE):
    gains = np.asarray([np.subtract(r['new'][m][arm], r['old'][arm]) for r in rows])
    return {'delta_pp': 100*float(gains[:, 0].mean()), 'clean_fixes': int((gains[:, 1]>0).sum()),
            'clean_regressions': int((gains[:, 1]<0).sum()), 'cue_frames': sum(bool(r['patches'][m]) for r in rows),
            'changed_frames': int((np.abs(gains[:, 0])>1e-12).sum()),
            'newly_emittable': sum(r['target'] in r['edited_tables'][m] and r['target'] not in r['candidate_table']
                                  for r in rows)}


def training(data, mode):
    dialogues, _, manifest = AUDIT.RANK.read_split(data/'train')
    reader_lock = AUDIT.read(AUDIT.INPUTS['reader_freeze'])
    if manifest != reader_lock['datasets'][0]:
        raise ValueError('The original training release differs')
    by_key = {(d.cluster, d.service): d for d in dialogues}
    before = packet(ROOT, 'training')['records']
    raw = packet(allocation.PREVIOUS, 'training')['records']
    rows = [measure(by_key[tuple(r['key'][:2])], r, t, mode) for r, t in zip(before, raw, strict=True)]
    if len(rows) != 5629:
        raise ValueError('The original training frame count changed')
    return rows, manifest


def development(data, mode):
    stream, fixed, split, _, inputs, manifest = AUDIT.load_run(data)
    before = {tuple(r['key']): r for r in packet(ROOT, 'development')['records']}
    raw = {tuple(r['key']): r for r in packet(allocation.PREVIOUS, 'development')['records']}
    archive = {tuple(r['key']): r['addresses'] for r in AUDIT.read(SCAN.ORIGINAL/'development.json')['records']}
    rows = []
    for d, p in stream:
        key = (p.cluster, p.service, p.turn)
        row, tables, legacy = before.pop(key), raw.pop(key), archive.pop(key)
        visible = SCAN.shared.masked(d, p.turn)
        patches = policy.commitments(visible, p.turn)
        controls = None
        if any(patches.values()):
            states, _, _, anchors, history, _, plans = allocation.public(visible, p, fixed, legacy)
            np.testing.assert_array_equal(states, state_grid(tuple(map(len, visible.domains))))
            if (anchors, history) != (row['addresses'], row['history']):
                raise ValueError('A matched control used a different original address')
            np.testing.assert_array_equal(plans[anchors[BASE]][mode][0], original_table(tables, row, BASE, mode))
            controls = {arm: plans[q][mode][0] for arm, q in anchors.items() if arm != BASE}
        measured = measure(d, row, tables, mode, controls)
        if any(patches.values()) and not controls:
            raise ValueError('Missing same-decoder control tables on a changed frame')
        rows.append(measured)
    if before or raw or archive or len(rows) != 758:
        raise ValueError('The development frame coverage changed')
    return rows, split['seen_services'], inputs, manifest


def summarize(groups, family):
    controls = ('old', *PEERS)
    comparisons = [(m, c) for m in ARMS for c in controls]
    answer = {}
    for name, rows in groups.items():
        scores = {m: {a: np.asarray([r['new'][m][a][0] for r in rows]) for a in (BASE, *PEERS)} for m in ARMS}
        initial = {a: np.asarray([r['old'][a][0] for r in rows]) for a in (BASE, *PEERS)}
        delta = np.column_stack([scores[m][BASE]-(initial[BASE] if c == 'old' else scores[m][c]) for m, c in comparisons])
        delta[np.abs(delta)<1e-12] = 0.
        intervals, dialogues = AUDIT.REPLAY.archive.intervals(rows, delta, family)
        answer[name] = {'frames': len(rows), 'dialogues': dialogues,
                        'old_percent': {m: float(100*s.mean()) for m, s in initial.items()},
                        'new_percent': {m: {a: float(100*s.mean()) for a, s in v.items()} for m, v in scores.items()},
                        'effects': {m: effects(rows, m) for m in ARMS},
                        'delta_pp': {f'{m}/{c}': value.tolist() for (m, c), value in zip(comparisons, intervals, strict=True)}}
    return answer


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    frozen = ROOT/'freeze.json'
    plan = AUDIT.read(frozen)
    mode = plan['mode']
    if plan['source'] != sha(allocation.__file__) or plan['previous'] != sha(allocation.PREVIOUS/'freeze.json'):
        raise ValueError('The frozen response allocation source changed')
    train, manifest = training(args.data, mode)
    observed = {m: effects(train, m) for m in ARMS}
    eligible = [m for m in ARMS if observed[m]['delta_pp']>0 and not observed[m]['clean_regressions']]
    chosen = max(eligible, key=lambda m: observed[m]['delta_pp'], default='original')
    train_path = args.output/'training.json'
    atomic_json(train_path, {'effects': observed, 'records': train, 'dataset': manifest})
    freeze = args.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'policy': sha(policy.__file__), 'previous': sha(frozen), 'mode': chosen,
                         'training': sha(train_path), 'one_read': 1, 'rate': .25, 'margin': plan['margin']})
    print('Training', observed, 'predevelopment selection', chosen, flush=True)
    dev, seen, inputs, manifest = development(args.data, mode)
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    family = AUDIT.read(INHERITED)['family']+len(groups)*len(ARMS)*(1+len(PEERS))
    report = summarize(groups, family)
    atomic_json(args.output/'development.json', {'summary': report, 'family': family, 'records': dev,
                                                 'dataset': manifest, 'inputs': inputs, 'freeze': sha(freeze)})
    print({name: values['effects'] for name, values in report.items()}, flush=True)


if __name__ == '__main__':
    main()
