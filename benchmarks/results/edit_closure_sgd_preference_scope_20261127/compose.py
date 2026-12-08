"""Check and compose the two frozen edits on each possible response of the same read."""

from argparse import ArgumentParser
from fractions import Fraction
from pathlib import Path

import numpy as np

from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_enum_commitment_20261127.verify import check_score
from benchmarks.results.edit_closure_sgd_preference_scope_20261127 import replay
from experiments.io import atomic_json, sha


BASE, PEERS = replay.BASE, replay.PEERS
AUDIT, SCAN, CARRIER = replay.AUDIT, replay.SCAN, replay.carrier
ARM_NAMES = ('original', 'carrier', 'preference', 'combined')


def read_mode(path, source, policy, expected):
    lock = path/'freeze.json'
    train, dev = path/'training.json', path/'development.json'
    chosen = AUDIT.read(lock)
    development = AUDIT.read(dev)
    if (chosen['selected'], chosen['source'], chosen['policy'], chosen['training'], chosen['one_read'], chosen['rate'],
        development['freeze']) != (expected, sha(source), sha(policy), sha(train), 1, .25, sha(lock)):
        raise ValueError('The checked composition requires the frozen overwrite and fill rules')
    return AUDIT.read(train)['records'], development


def patches(book, mode):
    return {k: {int(i): v for i, v in patch.items()} for k, patch in book['patches'].items()}[mode]


def exact_score(table, target, actual):
    correct = int(np.count_nonzero(table == target))
    return float(Fraction(3*int(table[actual] == target), 4)+Fraction(correct, 4*len(table)))


def row(d, a, b):
    fields = ('key', 'target', 'candidate_table', 'addresses', 'observed', 'old')
    if any(a[k] != b[k] for k in fields):
        raise ValueError('Components were scored on different states or addresses')
    turn = a['key'][2]
    visible = SCAN.shared.masked(d, turn)
    a_patch, b_patch = patches(a, 'committed_replace'), patches(b, 'fill_blank')
    if (CARRIER.policy.carrier_evidence(visible, turn)['committed_replace'] != a_patch
            or replay.policy.preference_edits(visible, turn)['fill_blank'] != b_patch):
        raise ValueError('A frozen evidence edit was not reproduced from the visible prefix')
    states = state_grid(tuple(map(len, d.domains)))
    target = a['target']
    if tuple(states[target]) != d.turns[turn].reference:
        raise ValueError('The original frame reference changed')
    originals = {BASE: a['candidate_table'], **a['peer_tables'], **b['peer_tables']}
    if any(a['peer_tables'][m] != b['peer_tables'][m] for m in a['peer_tables'].keys() & b['peer_tables'].keys()):
        raise ValueError('The old matched-control response tables disagree')
    if (a_patch or b_patch) and originals.keys() != a['addresses'].keys():
        raise ValueError('A changed control is missing its original response table')
    scores = {name: {} for name in ARM_NAMES}
    outputs = {}
    for arm, table in originals.items():
        table = np.asarray(table, dtype=np.int64)
        carrier = CARRIER.policy.write_carrier(table, states, a_patch, 'committed_replace')
        preference = replay.policy.preference_write(table, states, b_patch, 'fill_blank')
        plan = CARRIER.policy.write_carrier(preference, states, a_patch, 'committed_replace')
        converse = replay.policy.preference_write(carrier, states, b_patch, 'fill_blank')
        np.testing.assert_array_equal(plan, converse)
        for packet, mode, output in ((a, 'committed_replace', carrier), (b, 'fill_blank', preference)):
            expected = (packet['edited_tables'][mode] if arm == BASE else
                        packet['peer_edited_tables'][mode].get(arm, table))
            np.testing.assert_array_equal(output, expected)
        actual = a['observed'][a['addresses'][arm]]
        check_score(table.tolist(), target, actual, a['old'][arm])
        check_score(carrier.tolist(), target, actual, a['new']['committed_replace'][arm])
        check_score(preference.tolist(), target, actual, b['new']['fill_blank'][arm])
        for name, out in zip(ARM_NAMES, (table, carrier, preference, plan), strict=True):
            scores[name][arm] = exact_score(out, target, actual)
        outputs[arm] = plan.tolist()
    for arm in sorted(a['addresses'].keys()-originals.keys()):
        for arm_scores in scores.values():
            arm_scores[arm] = a['old'][arm][0]
    incumbent = a['observed'][a['addresses'][BASE]]
    clean = a['old'][BASE][1], int(outputs[BASE][incumbent] == target)
    return {'key': a['key'], 'target': target, 'observed': a['observed'], 'addresses': a['addresses'], 'scores': scores,
            'carrier_patch': a_patch, 'preference_patch': b_patch, 'combined_tables': outputs, 'clean': clean}


def replay_split(data, left, right):
    source, _, manifest = AUDIT.RANK.read_split(data)
    indexed = {(d.cluster, d.service): d for d in source}
    rows = [row(indexed[tuple(a['key'][:2])], a, b) for a, b in zip(left, right, strict=True)]
    return rows, manifest


def effects(rows):
    original = np.asarray([r['scores']['original'][BASE] for r in rows])
    combined = np.asarray([r['scores']['combined'][BASE] for r in rows])
    return {'frames': len(rows), 'gain_pp': float(100*(combined-original).mean()),
            'clean_fixes': sum(r['clean'][0]<r['clean'][1] for r in rows),
            'clean_regressions': sum(r['clean'][0]>r['clean'][1] for r in rows),
            'repair_dialogues': len({r['key'][0] for r in rows if r['clean'][0]<r['clean'][1]}),
            'overlap_frames': sum(bool(r['carrier_patch'] and r['preference_patch']) for r in rows),
            'same_slot_frames': sum(bool(r['carrier_patch'].keys() & r['preference_patch'].keys()) for r in rows),
            'response_rows_verified': sum(sum(map(len, r['combined_tables'].values())) for r in rows)}


def summary(groups, inherited):
    comparisons = [(m, BASE) for m in ('original', 'carrier', 'preference')]+[('combined', m) for m in PEERS]
    family = inherited+len(groups)*len(comparisons)
    out = {}
    for name, rows in groups.items():
        diff = np.column_stack([[r['scores']['combined'][BASE]-r['scores'][m][a] for r in rows] for m, a in comparisons])
        diff[np.abs(diff)<1e-12] = 0.
        limits, _ = AUDIT.REPLAY.archive.intervals(rows, diff, family)
        out[name] = {'accuracy_pct': 100*float(np.mean([r['scores']['combined'][BASE] for r in rows])),
                     'effects': effects(rows),
                     'paired_pp': {f'{m}/{a}': val.tolist() for (m, a), val in zip(comparisons, limits, strict=True)}}
    return family, out


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'run', 'output'):
        cli.add_argument('--'+name, required=True, type=Path)
    args = cli.parse_args()
    carrier_train, carrier_dev = read_mode(replay.PRIOR, CARRIER.__file__, CARRIER.policy.__file__, 'committed_replace')
    pref_train, pref_dev = read_mode(args.run.resolve(), replay.__file__, replay.policy.__file__, 'fill_blank')
    train, train_manifest = replay_split(args.data/'train', carrier_train, pref_train)
    dev, dev_manifest = replay_split(args.data/'dev', carrier_dev['records'], pref_dev['records'])
    release = AUDIT.read(AUDIT.INPUTS['reader_freeze'])['datasets']
    if (train_manifest, dev_manifest) != tuple(release[:2]) or (len(train), len(dev)) != (5629, 758):
        raise ValueError('The original evaluation frames changed')
    seen = set(AUDIT.read(AUDIT.INPUTS['calibrated'])['seen_services'])
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    family, bounds = summary(groups, pref_dev['family'])
    final = {'source': sha(__file__), 'carrier': sha(replay.PRIOR/'development.json'), 'preference': sha(args.run/'development.json'),
             'family': family, 'training': effects(train), 'development': bounds,
             'records': dev, 'one_read': 1, 'rate': .25}
    atomic_json(args.output, final)
    print({'train': final['training'], 'dev': bounds['all'], 'unseen': bounds['unseen']}, flush=True)


if __name__ == '__main__':
    main()
