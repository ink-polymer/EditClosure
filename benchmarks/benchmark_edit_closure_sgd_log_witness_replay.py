"""Replay the frozen numeric request protection on the original SGD historical cohorts."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_log_witness as experiment
from .results.edit_closure_sgd_service_robust_20261125.verify import intervals


previous, rank, decode, witness = experiment.previous, experiment.rank, experiment.decode, experiment.witness
METHOD = 'request_numeric'
CONTROLS = (previous.ARM, *previous.CONTROLS)
INPUTS = (*experiment.INPUTS, 'development', 'verification', 'parent', 'roster', 'screen_freeze', 'cohorts')


def predictions(dialogue, prefix, address, frozen, shape, coefficients):
    visible = previous.shared.previous.masked(dialogue, prefix.turn)
    menu = tuple(decode.branches(visible, prefix, frozen, shape))[address]
    variants, responsibility = decode.select(menu, coefficients)
    original = np.where(menu.witnessed, variants[:, 1], variants[:, 4])
    weights = np.where(menu.witnessed, 1., responsibility[:, 2])
    requested, _ = witness.terminal_bindings(visible, prefix.turn, only_requests=True)
    revised = witness.enforce(menu, original, weights, requested)
    return menu.states[original], menu.states[revised], requested


def summarize(groups):
    family = len(groups)*len(CONTROLS)
    report = {}
    for group, rows in groups.items():
        values = np.asarray([[r['scores'][k] for k in (METHOD, *CONTROLS)] for r in rows])
        differences = values[:, :1]-values[:, 1:]
        differences[np.abs(differences) < 1e-12] = 0.
        tested, n = intervals(rows, differences, family)
        summary = {'frames': len(rows), 'dialogues': n,
                   'accuracy': dict(zip((METHOD, *CONTROLS), (100.*values.mean(axis=0)).tolist(), strict=True)),
                   'contrasts_pp': dict(zip(CONTROLS, tested.tolist(), strict=True)),
                   'changed_requests': sum(bool(r['requested']) for r in rows),
                   'repairs': [r['key'] for r, change in zip(rows, differences[:, 0], strict=True) if change > 0.],
                   'regressions': [r['key'] for r, change in zip(rows, differences[:, 0], strict=True) if change < 0.],
                   'repair_responses': sum(r['response_changes'][0] for r in rows),
                   'regression_responses': sum(r['response_changes'][1] for r in rows)}
        print(group, summary['accuracy'][METHOD], summary['contrasts_pp'][previous.ARM],
              'repairs', len(summary['repairs']), 'regressions', len(summary['regressions']), flush=True)
        report[group] = summary
    return family, report


def run(paths):
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    history_lock = paths.parent.with_name('freeze.json')
    lock, development, audit, reader_lock, screen_lock = map(rank.load, (history_lock, paths.development,
        paths.verification, paths.reader_freeze, paths.screen_freeze))
    if (development['source'] != sha(experiment.__file__) or development['implementation'] != sha(witness.__file__)
            or development['inputs'] != {k: inputs[k] for k in experiment.INPUTS}
            or audit['development'] != inputs['development'] or lock['source'] != sha(previous.__file__)
            or lock['inputs']['roster'] != inputs['roster'] or lock['inputs']['cohorts'] != inputs['cohorts']
            or lock['inputs']['screen_freeze'] != inputs['screen_freeze']
            or any(lock['inputs'][k] != inputs[k] for k in experiment.INPUTS if k not in ('baseline', 'decoder'))
            or lock['inputs']['development'] != inputs['decoder']
            or reader_lock['model'] != inputs['reader'] or reader_lock['datasets'] != screen_lock['datasets']):
        raise ValueError('Frozen prior method, evidence sources, or development configuration changed')
    selected = audit['summary']['all']
    if selected['positive_frames'][METHOD] <= 0 or selected['regressions'][METHOD]:
        raise ValueError('The preselected development policy did not pass the regression screen')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'stage': 'historical_diagnostic', 'source': sha(__file__), 'development': sha(experiment.__file__),
                'implementation': sha(witness.__file__), 'parent': sha(history_lock), 'method': METHOD,
                'controls': CONTROLS, 'rate': decode.RATE, 'inputs': inputs}, replace=False)

    # Validate the selected implementation on development before opening its historical outcomes.
    e, j, u, coefficients, cal = map(rank.load, (paths.energy, paths.joint, paths.unary, paths.decoder, paths.calibration))
    c = tuple(map(np.asarray, coefficients['weights']))
    shape = np.asarray(e['fit'][1]['weights'])
    frozen = (np.asarray(u['fit']['weights']), [tuple(x) for x in j['named_pairs']],
              {k: np.asarray(x['weights']) for k, x in j['fit']['uncertain'].items()})
    model = joblib.load(paths.reader)
    dev_rows, _, identity = rank.read_split(paths.data/'dev')
    if identity != reader_lock['datasets'][1]:
        raise ValueError('The original development release changed')
    target = {tuple(r['key']): r for r in development['records']}
    for d, p in previous.shared.previous.frame_rows(dev_rows, model, cal):
        record = target.pop((p.cluster, p.service, p.turn))
        old, revised, concepts = predictions(d, p, record['read_field'], frozen, shape, c)
        expected = np.asarray(record['plans'])
        np.testing.assert_array_equal(old, expected[:, 0])
        np.testing.assert_array_equal(revised, expected[:, experiment.METHODS.index(METHOD)])
        if {str(k): v for k, v in concepts.items()} != record['requested']:
            raise ValueError('The frozen public evidence changed')
    if target:
        raise ValueError('A development decision was omitted')
    print('Reproduced both closed decoders on the 758 development frames', flush=True)
    archive, roster = map(rank.load, (paths.cohorts, paths.roster))
    parent = json.loads(decompress(paths.parent.read_bytes()))
    if (parent['freeze'] != sha(history_lock) or parent['method'] != previous.ARM
            or parent['stage'] != 'historical_diagnostic' or archive['datasets'] != screen_lock['datasets']):
        raise ValueError('Not the original previously scored comparison cohorts')
    groups = {}
    for (group, partition), receipt in zip(previous.screen.legacy.COHORTS.items(), screen_lock['datasets'][2:], strict=True):
        dialogs, _, identity = rank.read_split(paths.data/partition, multi=True)
        if identity != receipt:
            raise ValueError('A pinned historical release changed')
        keep = set(roster['roster'][group])
        scored = {tuple(r['key']): r for r in parent['records'][group]}
        rollouts = {(r['dialogue'], r['service'], r['turn']): r for r in archive['records'][group] if r['dialogue'] in keep}
        outputs = []
        for item in previous.screen.model_records([d for d in dialogs if d.cluster in keep], rollouts, model, cal):
            frame, _, _, p, _, _, d, _ = item
            row = scored.pop(frame.key)
            history = [[i, t] for i, (t, *_) in p.anchors]
            address = row['choices'][previous.ARM]
            archived = previous.screen.score(item, row['archived_choices'])['scores']
            if (history != row['history'] or address != row['choices']['matched_ec2']
                    or any(archived[k] != row['scores'][k] for k in previous.screen.METHODS)):
                raise ValueError('An original legal address or same-budget comparator changed')
            initial, numbers, concepts = predictions(d, p, address, frozen, shape, c)
            label, observed = rank.factual(d, p)
            scores, clean, binary, _ = previous.score(d, p, {previous.ARM: address, METHOD: address},
                                                                    {previous.ARM: initial, METHOD: numbers})
            if (list(observed) != row['observed'] or clean[previous.ARM] != row['clean'][previous.ARM]
                    or binary[previous.ARM] != row['responses'][previous.ARM]
                    or abs(scores[previous.ARM]-row['scores'][previous.ARM]) > 1e-12
                    or set(row['scores']) != set(CONTROLS)):
                raise ValueError('The prior decoder or response labels did not reproduce')
            delta = np.asarray(binary[METHOD])-np.asarray(binary[previous.ARM])
            outputs.append({'key': frame.key, 'history': history, 'address': address, 'observed': observed[address]-2,
                            'target': label, 'requested': concepts, 'old': initial.tolist(), 'new': numbers.tolist(),
                            'scores': {**row['scores'], METHOD: scores[METHOD]}, 'clean': clean,
                            'response_changes': [int((delta > 0).sum()), int((delta < 0).sum())]})
        if scored or rollouts or {r['key'][0] for r in outputs} != keep:
            raise ValueError('A previously scored historical frame was omitted')
        groups[group] = outputs
    family, result = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                'method': METHOD, 'family': family, 'summary': result, 'records': groups}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', *INPUTS, 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
