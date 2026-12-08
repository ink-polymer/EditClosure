"""Evaluate public acceptance of specific flight offers on the same one-read frames."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from benchmarks import edit_closure_sgd_accepted_itinerary as policy
from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.results.edit_closure_sgd_enum_commitment_20261127 import replay as parent
from experiments.io import atomic_json, sha


AUDIT, SCAN, ALLOCATION = parent.AUDIT, parent.SCAN, parent.allocation
BASE, PEERS = parent.BASE, parent.PEERS
PREVIOUS = Path(parent.__file__).resolve().parent/'run'
MODES = policy.MODES


def records(part):
    return AUDIT.read(PREVIOUS/f'{part}.json')['records']


def native_measure(dialogue, row, patches, controls=None):
    _, _, turn = row['key']
    states = state_grid(tuple(map(len, dialogue.domains)))
    tables = {BASE: np.asarray(row['candidate_table'], dtype=np.int64), **(controls or {})}
    mapped = {mode: {arm: policy.write_carrier(table, states, patch, mode) for arm, table in tables.items()}
              for mode, patch in patches.items()}
    target, observed = row['target'], row['observed']
    if tuple(states[target]) != dialogue.turns[turn].reference:
        raise ValueError('The original reference state differs')
    for arm, table in tables.items():
        q = row['addresses'][arm]
        np.testing.assert_allclose(ALLOCATION.accuracy(table, target, observed[q]), row['old'][arm], atol=1e-12, rtol=0)
    scored = {mode: {arm: ALLOCATION.accuracy(t, target, observed[row['addresses'][arm]]) for arm, t in trial.items()}
              if patch else row['old'] for (mode, trial), patch in zip(mapped.items(), patches.values(), strict=True)}
    return {'key': row['key'], 'target': target, 'observed': observed, 'addresses': row['addresses'],
            'candidate_table': row['candidate_table'], 'patches': patches, 'old': row['old'], 'new': scored,
            'edited_tables': {mode: values[BASE].tolist() for mode, values in mapped.items()},
            'peer_tables': {arm: t.tolist() for arm, t in tables.items() if arm != BASE},
            'peer_edited_tables': {mode: {arm: trial[arm].tolist() for arm in tables if arm != BASE}
                                   for mode, trial in mapped.items()}}


def training(data):
    dialogues, _, manifest = AUDIT.RANK.read_split(data/'train')
    if manifest != AUDIT.read(AUDIT.INPUTS['reader_freeze'])['datasets'][0]:
        raise ValueError('Training inputs differ from the frozen release')
    by_key = {(d.cluster, d.service): d for d in dialogues}
    output = []
    for row in records('training'):
        cluster, service, turn = row['key']
        d = by_key[cluster, service]
        visible = SCAN.shared.masked(d, turn)
        patch = policy.carrier_evidence(visible, turn)
        output.append(native_measure(d, row, patch))
    if len(output) != 5629:
        raise ValueError('Expected the original 5,629 training frames')
    return output, manifest


def development(data, mode):
    stream, fixed, split, _, inputs, manifest = AUDIT.load_run(data)
    before = {tuple(r['key']): r for r in records('development')}
    original = {tuple(r['key']): r for r in parent.packet(parent.ROOT, 'development')['records']}
    archive = {tuple(r['key']): r['addresses'] for r in AUDIT.read(SCAN.ORIGINAL/'development.json')['records']}
    output = []
    for dialogue, prefix in stream:
        key = prefix.cluster, prefix.service, prefix.turn
        prior, source, legacy = before.pop(key), original.pop(key), archive.pop(key)
        visible = SCAN.shared.masked(dialogue, prefix.turn)
        patch = policy.carrier_evidence(visible, prefix.turn)
        matched = None
        if any(patch.values()):
            states, _, _, anchors, history, _, tables = ALLOCATION.public(visible, prefix, fixed, legacy)
            if (anchors, history) != (prior['addresses'], source['history']):
                raise ValueError('The original one-read addresses changed')
            np.testing.assert_array_equal(states, state_grid(tuple(map(len, dialogue.domains))))
            np.testing.assert_array_equal(tables[anchors[BASE]][mode][0], prior['candidate_table'])
            matched = {arm: tables[q][mode][0] for arm, q in anchors.items() if arm != BASE}
        output.append(native_measure(dialogue, prior, patch, matched))
    if before or original or archive or len(output) != 758:
        raise ValueError('Evaluation must cover all the original development frames')
    return output, set(split['seen_services']), inputs, manifest


def summarize(groups, family):
    compare = [(m, c) for m in MODES for c in ('old', *PEERS)]
    answer = {}
    for name, rows in groups.items():
        delta = np.column_stack([[r['new'][m][BASE][0]-(r['old'][BASE][0] if c == 'old' else r['new'][m][c][0])
                                  for r in rows] for m, c in compare])
        delta[np.abs(delta)<1e-12] = 0
        interval, dialogues = AUDIT.REPLAY.archive.intervals(rows, delta, family)
        answer[name] = {'frames': len(rows), 'dialogues': dialogues,
                        'percent': {m: 100*float(np.mean([r['new'][m][BASE][0] for r in rows])) for m in MODES},
                        'effects': {m: parent.effects(rows, m) for m in MODES},
                        'paired_pp': {f'{m}/{c}': v.tolist() for (m, c), v in zip(compare, interval, strict=True)}}
    return answer


def main():
    cli = ArgumentParser(description=__doc__)
    for flag in ('data', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    args = cli.parse_args()
    prior = AUDIT.read(PREVIOUS/'freeze.json')
    scored = AUDIT.read(PREVIOUS/'development.json')
    if (prior['source'], prior['training'], scored['freeze']) != (
            sha(parent.__file__), sha(PREVIOUS/'training.json'), sha(PREVIOUS/'freeze.json')):
        raise ValueError('The previous one-read training and development reference changed')
    args.output.mkdir()
    train, manifest = training(args.data)
    summary = {m: parent.effects(train, m) for m in MODES}
    plausible = [m for m in MODES if summary[m]['delta_pp']>0 and summary[m]['clean_regressions']==0]
    chosen = max(plausible, key=lambda m: summary[m]['delta_pp'], default='original')
    raw = args.output/'training.json'
    atomic_json(raw, {'effects': summary, 'records': train, 'dataset': manifest})
    lock = args.output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'policy': sha(policy.__file__), 'selected': chosen,
                       'training': sha(raw), 'previous_development': sha(PREVIOUS/'development.json'),
                       'one_read': 1, 'rate': .25, 'margin': prior['margin']})
    print('Training:', summary, 'selected:', chosen, flush=True)
    old_mode = AUDIT.read(parent.ROOT/'freeze.json')['mode']
    dev, seen, inputs, manifest = development(args.data, old_mode)
    groups = {'all': dev, 'seen': [r for r in dev if r['key'][1] in seen], 'unseen': [r for r in dev if r['key'][1] not in seen]}
    family = scored['family']+len(groups)*len(MODES)*(1+len(PEERS))
    stats = summarize(groups, family)
    atomic_json(args.output/'development.json', {'records': dev, 'summary': stats, 'family': family,
                                                 'dataset': manifest, 'inputs': inputs, 'freeze': sha(lock)})
    print({group: result['effects'] for group, result in stats.items()}, flush=True)


if __name__ == '__main__':
    main()
