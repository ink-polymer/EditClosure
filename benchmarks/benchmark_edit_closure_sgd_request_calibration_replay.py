"""Replay the development-selected request calibration on previously scored SGD cohorts."""

from argparse import ArgumentParser
from gzip import decompress
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_request_calibration as experiment
from . import benchmark_edit_closure_sgd_log_witness_replay as archive


METHOD = 'schema_positive'
INDEXES = [0, experiment.MODES.index(METHOD), -1]
CONTROLS = (*archive.CONTROLS, archive.METHOD)
INPUTS = (*experiment.INPUTS, 'calibrated', 'verification', 'parent', 'hard_history', 'roster', 'screen_freeze', 'cohorts')
previous, rank = archive.previous, experiment.rank


def predict(dialogue, prefix, address, frozen, shape, coefficients, learned):
    visible = experiment.shared.previous.masked(dialogue, prefix.turn)
    menu = tuple(experiment.decode.branches(visible, prefix, frozen, shape))[address]
    bindings, _ = archive.witness.terminal_bindings(visible, prefix.turn, only_requests=True)
    picks, _ = experiment.decisions(visible, prefix, menu, prefix.anchors[address][0], coefficients, bindings, learned)
    return menu.states[picks[:, INDEXES]], {str(k): v for k, v in bindings.items()}


def summarize(groups):
    family = len(groups)*len(CONTROLS)
    report = {}
    for group, rows in groups.items():
        values = np.asarray([[r['scores'][k] for k in (METHOD, *CONTROLS)] for r in rows])
        deltas = values[:, :1] - values[:, 1:]
        deltas[np.abs(deltas) < 1e-12] = 0.
        limits, dialogues = archive.intervals(rows, deltas, family)
        report[group] = {'frames': len(rows), 'dialogues': dialogues,
                         'accuracy': dict(zip((METHOD, *CONTROLS), (100.*values.mean(axis=0)).tolist(), strict=True)),
                         'contrasts_pp': dict(zip(CONTROLS, limits.tolist(), strict=True)),
                         'repairs': [r['key'] for r, change in zip(rows, deltas[:, 0], strict=True) if change > 0.],
                         'regressions': [r['key'] for r, change in zip(rows, deltas[:, 0], strict=True) if change < 0.]}
        print(group, report[group]['accuracy'][METHOD], report[group]['contrasts_pp'][previous.ARM],
              len(report[group]['repairs']), len(report[group]['regressions']), flush=True)
    return family, report


def run(paths):
    inputs = {key: sha(getattr(paths, key)) for key in INPUTS}
    fitted, audit, reader_lock, screen_lock = map(rank.load, (paths.calibrated, paths.verification, paths.reader_freeze, paths.screen_freeze))
    if (fitted['stage'] != 'development' or fitted['source'] != sha(experiment.__file__)
            or fitted['implementation'] != sha(experiment.calibration.__file__)
            or fitted['inputs'] != {key: inputs[key] for key in experiment.INPUTS}
            or audit['development'] != inputs['calibrated'] or reader_lock['model'] != inputs['reader']
            or reader_lock['datasets'] != screen_lock['datasets']):
        raise ValueError('The frozen development fit or replay inputs changed')
    development = audit['summary']['all']
    if development['repairs'][METHOD] <= 0 or development['regressions'][METHOD]:
        raise ValueError('The preselected soft adjustment failed the development screen')
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'stage': 'historical_diagnostic', 'source': sha(__file__), 'method': METHOD,
                'controls': CONTROLS, 'rate': experiment.decode.RATE, 'inputs': inputs}, replace=False)

    e, j, u, weights, reader_cal = map(rank.load, (paths.energy, paths.joint, paths.unary, paths.decoder, paths.calibration))
    frozen = (np.asarray(u['fit']['weights']), [tuple(x) for x in j['named_pairs']],
              {k: np.asarray(x['weights']) for k, x in j['fit']['uncertain'].items()})
    learned = (fitted['terms'], {key: np.asarray(fitted['fit'][key]) for key in ('pooled', 'context', 'schema')},
               list(map(np.asarray, fitted['ensemble'])))
    fixed = frozen, np.asarray(e['fit'][1]['weights']), tuple(map(np.asarray, weights['weights'])), learned
    reader = joblib.load(paths.reader)
    dev_rows, _, identity = rank.read_split(paths.data/'dev')
    if identity != reader_lock['datasets'][1]:
        raise ValueError('The development release changed')
    expected = {tuple(r['key']): r for r in fitted['records']}
    for dialogue, prefix in experiment.shared.previous.frame_rows(dev_rows, reader, reader_cal):
        record = expected.pop((prefix.cluster, prefix.service, prefix.turn))
        states, claims = predict(dialogue, prefix, record['address'], *fixed)
        np.testing.assert_array_equal(states, np.asarray(record['plans'])[:, INDEXES])
        if claims != record['requested']:
            raise ValueError('The request parser did not reproduce development')
    if expected:
        raise ValueError('A development decision was omitted')
    print('Reproduced all 758 development decisions before opening historical outcomes', flush=True)

    parent = json.loads(decompress(paths.parent.read_bytes()))
    hard, archived, roster = map(rank.load, (paths.hard_history, paths.cohorts, paths.roster))
    parent_receipt, hard_receipt = paths.parent.with_name('freeze.json'), paths.hard_history.with_name('freeze.json')
    old_lock, hard_lock = map(rank.load, (parent_receipt, hard_receipt))
    if (parent['freeze'] != sha(parent_receipt) or hard['freeze'] != sha(hard_receipt)
            or old_lock['source'] != sha(previous.__file__) or hard_lock['source'] != sha(archive.__file__)
            or hard_lock['parent'] != sha(parent_receipt)
            or parent['method'] != previous.ARM or hard['method'] != archive.METHOD
            or {parent['stage'], hard['stage']} != {'historical_diagnostic'}
            or any(old_lock['inputs'][key] != inputs[key] for key in ('roster', 'cohorts', 'screen_freeze'))
            or archived['datasets'] != screen_lock['datasets']):
        raise ValueError('The previously scored historical cohorts changed')
    groups = {}
    for (group, part), receipt in zip(previous.screen.legacy.COHORTS.items(), screen_lock['datasets'][2:], strict=True):
        dialogs, _, identity = rank.read_split(paths.data/part, multi=True)
        if identity != receipt:
            raise ValueError('The pinned historical data release changed')
        keep = set(roster['roster'][group])
        rollouts = {(r['dialogue'], r['service'], r['turn']): r for r in archived['records'][group] if r['dialogue'] in keep}
        prior_rows = {tuple(r['key']): r for r in parent['records'][group]}
        hard_rows = {tuple(r['key']): r for r in hard['records'][group]}
        rows = []
        for item in previous.screen.model_records([d for d in dialogs if d.cluster in keep], rollouts, reader, reader_cal):
            frame, _, _, prefix, _, _, dialogue, _ = item
            prior, original = prior_rows.pop(frame.key), hard_rows.pop(frame.key)
            history = [[slot, timestamp] for slot, (timestamp, *_) in prefix.anchors]
            address = prior['choices'][previous.ARM]
            replay = previous.screen.score(item, prior['archived_choices'])['scores']
            if (history != prior['history'] or history != original['history'] or history[address][1] > prefix.turn
                    or address != prior['choices']['matched_ec2'] or address != original['address']
                    or any(replay[key] != prior['scores'][key] for key in previous.screen.METHODS)
                    or set(prior['scores']) != set(archive.CONTROLS)):
                raise ValueError('A matched original comparator or legal read changed')
            states, claims = predict(dialogue, prefix, address, *fixed)
            np.testing.assert_array_equal(states[:, 0], original['old'])
            np.testing.assert_array_equal(states[:, -1], original['new'])
            truth, observed = rank.factual(dialogue, prefix)
            y = observed[address]-2
            exact = (states == truth).all(axis=2)
            _, noise = experiment.decode.label_components(len(exact), y)
            score = noise @ exact
            if (list(truth) != original['target'] or y != original['observed'] or list(observed) != prior['observed']
                    or claims != original['requested'] or exact[:, 0].tolist() != prior['responses'][previous.ARM]
                    or abs(score[0]-prior['scores'][previous.ARM]) > 1e-12
                    or abs(score[-1]-original['scores'][archive.METHOD]) > 1e-12):
                raise ValueError('The two frozen reference predictions did not reproduce')
            rows.append({'key': frame.key, 'history': history, 'address': address, 'observed': y, 'target': truth,
                         'requested': claims, 'plans': states.tolist(), 'clean': exact[y].tolist(),
                         'scores': {**prior['scores'], archive.METHOD: float(score[-1]), METHOD: float(score[1])}})
        if prior_rows or hard_rows or rollouts or {r['key'][0] for r in rows} != keep:
            raise ValueError('A previously scored historical case was omitted')
        groups[group] = rows
    family, result = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                'method': METHOD, 'family': family, 'summary': result, 'records': groups}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', *INPUTS, 'output'):
        cli.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
