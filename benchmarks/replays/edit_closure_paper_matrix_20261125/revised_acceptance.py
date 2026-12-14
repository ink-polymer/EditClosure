"""Reapply the revised acceptance rule to the original StateBench evidence."""

from argparse import ArgumentParser
from pathlib import Path
from tarfile import open as open_tar
from tempfile import TemporaryDirectory

import torch

from benchmarks.replays.edit_closure_acceptance_audit_20261125.audit import read, statebench
from benchmarks.replays.edit_closure_statebench_holdout_20261125 import verify as holdout
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha


HERE = artifact_path(__file__).parent
GATE = HERE.parent/'edit_closure_goal_gate_20261125'
HOLDOUT = HERE.parent/'edit_closure_statebench_holdout_20261125'
MATCHED_OUTPUT = HOLDOUT/'matched'/'output'


def accept(cases, baseline_exact, equal_terminals, lower_pp, *, routed_nfsm):
    if routed_nfsm and cases > 0 and baseline_exact == cases:
        return ('per_case_equivalence', equal_terminals == cases)
    return ('strict_paired_superiority', cases > 0 and lower_pp > 0.)


def checked_holdout():
    freeze_path = HOLDOUT/'freeze.json'
    lock = read(freeze_path)
    receipt = read(HOLDOUT/'verification.json')
    if (receipt['freeze'] != sha(freeze_path) or lock['primary_metric'] != 'terminal_vector_exact'
            or lock['family'] != 75):
        raise ValueError('Unexpected frozen StateBench comparison family')
    with TemporaryDirectory() as scratch, open_tar(HOLDOUT/'screening-inputs.tar.gz', 'r:gz') as archive:
        root = Path(scratch)
        for relative in ('roster.json', *(f'bundles/{name}' for name in lock['bundles'])):
            member = './'+relative
            target = root/relative
            target.parent.mkdir(exist_ok=True)
            if not archive.getmember(member).isfile():
                raise ValueError(f'Expected a data file for {member}')
            with archive.extractfile(member) as source:
                target.write_bytes(source.read())
        roster = root/'roster.json'
        if sha(roster) != lock['roster']:
            raise ValueError('Unexpected independent StateBench roster')
        gold = holdout.truth(root/'bundles', read(roster), lock)
    groups, digests, encoder = holdout.read_scores(MATCHED_OUTPUT, freeze_path, gold)
    if digests != receipt['outputs'] or encoder != receipt['gate']:
        raise ValueError('The paired output or encoder gate does not match the historical receipt')
    outcomes = []
    for cell in receipt['cells']:
        if cell['surface'] != 'raw':
            continue
        key = cell['bucket'], cell['surface'], cell['family']
        pairs = groups.pop(key)
        counts, bands = holdout.describe(pairs), holdout.intervals(pairs, lock)
        if (len(pairs), counts, bands) != (cell['cases'], cell['exact'], cell['intervals_pp']):
            raise ValueError(f'Paired results did not reproduce for {key}')
        verdicts = {}
        for baseline, band in bands.items():
            # read_scores validates same-route equality on the entire terminal vector of each pair.
            rule, passed = accept(len(pairs), counts[baseline], len(pairs), band[1],
                                  routed_nfsm=baseline == 'routed_nfsm')
            verdicts[baseline] = {'rule': rule, 'passed': passed, 'paired_pp': band,
                                  'baseline_exact': counts[baseline], 'ties': band == [0., 0., 0.]}
        outcomes.append({'bucket': key[0], 'family': key[2], 'cases': len(pairs), 'comparisons': verdicts})
    if (any(key[1] == 'raw' for key in groups) or len(outcomes) != 25
            or sum(r['cases'] for r in outcomes) != receipt['raw_cases']):
        raise ValueError('Missing StateBench comparison cells')
    return {'freeze': sha(freeze_path), 'statebench_cases': len(gold), 'family': lock['family'],
            'encoder': encoder, 'cells': outcomes}


def run(output):
    torch.set_num_threads(2)
    official = statebench()
    archived = read(GATE/'acceptance-reaudit.json')['statebench']
    if official != archived:
        raise ValueError('Original A100 replay changed')
    official_results = {}
    for variant, result in official['configurations'].items():
        cell = result['splits']['official']
        rule, passed = accept(cell['cases'], cell['exact'], cell['cases'], 0., routed_nfsm=True)
        official_results[variant] = {**cell, 'rule': rule, 'passed': passed}
    old = HERE/'holdout-preflight.json'
    dialogues = read(old)
    screened = len(dialogues['groups'])
    if screened != 5 or dialogues['holdout_locked'] or any(r['unscored'] for r in dialogues['groups'].values()):
        raise ValueError('Unexpected status of the archived dialogue preflight')
    data = {'protocol': sha(HERE/'PROTOCOL.md'), 'source': sha(__file__),
            'official_4k': official_results, 'statebench_independent': checked_holdout(),
            'dialogue_original_release_audit': sha(old), 'dialogue_groups': dialogues['groups'],
            'new_dialogue_rosters_locked': 0, 'full_suite_ready': False}
    atomic_json(output, data, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    run(cli.parse_args().output)
