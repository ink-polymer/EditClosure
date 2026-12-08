"""Verify the categorical updates and locate the remaining development errors."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from pathlib import Path

from benchmarks.edit_closure_sgd_coupling import state_grid
from benchmarks.edit_closure_sgd_enum_commitment import SLOTS, TOKEN, matches
from benchmarks.results.edit_closure_sgd_enum_commitment_20261127 import replay
from experiments.io import atomic_json, sha


def check_score(table, target, observed, payoff):
    match = [state == target for state in table]
    replaced = Fraction(sum(match), len(table))
    expected = (Fraction(3*match[observed], 4)+replaced/4, int(match[observed]), replaced)
    if any(abs(float(a)-b)>1e-12 for a, b in zip(expected, payoff, strict=True)):
        raise ValueError('The exact 25% uniform-replacement score differs')


def lexical_support(dialogue, turn, index, value):
    if value < 2:
        return ('unfilled', 'no_preference')[value]
    labels = {i: tuple(TOKEN.findall(label)) for i, label in enumerate(dialogue.domains[index][2:], 2)}
    for side in ('user', 'system'):
        if any(y == value for item in dialogue.turns[:turn+1]
               for _, _, y in matches(getattr(item, side).casefold(), labels, longest=True)[-1]):
            return side if side == 'user' else 'system_only'
    return 'no_literal_support'


def verify(data, book):
    dialogues, _, _ = replay.AUDIT.RANK.read_split(data)
    by_key = {(d.cluster, d.service): d for d in dialogues}
    residual, focused, evidence = Counter(), Counter(), Counter()
    slots = Counter()
    responses = 0
    for row in book['records']:
        identifier, service, turn = row['key']
        d = by_key[identifier, service]
        grid = state_grid(tuple(map(len, d.domains)))
        original = {replay.BASE: row['candidate_table'], **row['peer_tables']}
        target = row['target']
        truth = tuple(grid[target])
        if truth != d.turns[turn].reference:
            raise ValueError('A frame uses different terminal truth')
        base_read = row['observed'][row['addresses'][replay.BASE]]
        diff = {slot for slot, a, b in zip(d.slots, grid[row['candidate_table'][base_read]], truth, strict=True) if a != b}
        mentioned = set(d.slots) & SLOTS
        residual.update(diff)
        focused['eligible_schema_frames'] += bool(mentioned)
        focused['eligible_schema_clean_fails'] += bool(mentioned and diff)
        focused['fails_confined_to_edited_slot_types'] += bool(diff and diff <= mentioned)
        if diff and diff <= mentioned:
            evidence.update(f'{name}/{lexical_support(d, turn, i, int(truth[i]))}'
                            for i, name in enumerate(d.slots) if name in diff)
        for arm, table in original.items():
            q = row['addresses'][arm]
            observed = row['observed'][q]
            check_score(table, target, observed, row['old'][arm])
            for mode, target_map in row['patches'].items():
                if arm == replay.BASE:
                    after = row['edited_tables'][mode]
                else:
                    after = row['peer_edited_tables'][mode][arm]
                check_score(after, target, observed, row['new'][mode][arm])
                responses += len(table)
                for old_id, new_id in zip(table, after, strict=True):
                    expected = list(grid[old_id])
                    for idx, v in target_map.items():
                        expected[int(idx)] = v
                    if tuple(grid[new_id]) != tuple(expected):
                        raise ValueError('The closed update changed an uncommitted slot')
                slots.update(d.slots[int(i)] for i in target_map)
        for arm in row['addresses'].keys()-original.keys():
            if any(row['patches'].values()) or any(s[arm] != row['old'][arm] for s in row['new'].values()):
                raise ValueError('A changed matched-control frame was not evaluated')
    return {'frames': len(book['records']), 'responses_checked': responses, 'scope': dict(focused),
            'original_wrong_slots': dict(residual.most_common()), 'patch_evaluations_by_slot': dict(slots.most_common()),
            'lexical_support_on_targeted_failures': dict(evidence.most_common())}


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ('data', 'run', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    freeze = replay.AUDIT.read(args.run.resolve()/'freeze.json')
    train = args.run.resolve()/'training.json'
    dev = args.run.resolve()/'development.json'
    training, development = (replay.AUDIT.read(p) for p in (train, dev))
    if (freeze['training'] != sha(train) or freeze['policy'] != sha(replay.policy.__file__)
            or development['freeze'] != sha(args.run/'freeze.json') or freeze['source'] != sha(replay.__file__)):
        raise ValueError('The policy or input artifacts changed after the replay')
    result = {'training': verify(args.data/'train', training), 'development': verify(args.data/'dev', development),
              'source': sha(__file__), 'freeze': sha(args.run/'freeze.json'), 'development_report': sha(dev)}
    atomic_json(args.output, result)
    print({k: (v['frames'], v['responses_checked'], v['scope']) for k, v in result.items() if isinstance(v, dict)})


if __name__ == '__main__':
    main()
