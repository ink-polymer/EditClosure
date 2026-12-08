"""Attribute failures of the frozen SGD policy using nested one-read oracles."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_request_calibration_replay as replay
from . import edit_closure_sgd_address_agreement as agreement


calibration, rank = replay.experiment, replay.rank
decode, previous = calibration.decode, replay.previous
TOL = 1e-12
INPUTS = ('energy', 'joint', 'unary', 'reader', 'reader_freeze', 'calibration', 'decoder',
          'calibrated', 'roster', 'cohorts', 'historical', 'baseline')
PARTS = ('address', 'within_decoder_family', 'outside_decoder_family', 'outside_closed_menu')


def reachable(menu, target, truth, bindings):
    """Allow arbitrary trust and nonnegative request odds, with favorable MAP ties."""
    if bindings and all(truth[slot] == value for slot, value in bindings.items()):
        slots, values = zip(*bindings.items(), strict=True)
        group = (menu.states[:, slots] == values).all(axis=1)
        indices = np.flatnonzero(group)
        reduced = replace(menu, prior=menu.prior[group], conditional=menu.conditional[:, group])
        return decode.reachable(reduced, int(np.searchsorted(indices, target)))
    return decode.reachable(menu, target)


def decompose(current, location, family, support, independent):
    steps = np.array([current, location, family, support, 1.])
    parts = np.diff(steps)
    if min(parts) < -TOL:
        raise ValueError(f'Non-nested upper bounds {steps}')
    parts[np.abs(parts) <= TOL] = 0.
    deficit = max(0., independent-current)
    covered = np.clip(deficit-(steps[:-1]-current), 0., parts)
    np.testing.assert_allclose(covered.sum(), deficit, atol=TOL, rtol=0.)
    return parts.tolist(), covered.tolist()


def measure(dialogue, prefix, record, fixed, *, match=None):
    frozen, shape, coefficients, learned = fixed
    q = record['address']
    history = [[slot, timestamp] for slot, (timestamp, *_) in prefix.anchors]
    if history != record['history'] or any(t > prefix.turn for _, t in history):
        raise ValueError('Changed an archived legal historical address')
    public = calibration.shared.previous.masked(dialogue, prefix.turn)
    bindings, _ = calibration.archive.witness.terminal_bindings(public, prefix.turn, only_requests=True)
    if {str(k): v for k, v in bindings.items()} != record['requested']:
        raise ValueError('Changed the archived numeric request')
    menus = tuple(decode.branches(public, prefix, frozen, shape))
    indexes = [calibration.decisions(public, prefix, menu, paid, coefficients, bindings, learned)[0][:, replay.INDEXES[1]]
               for menu, (paid, _) in zip(menus, history, strict=True)]
    predicted = [menu.states[indices] for menu, indices in zip(menus, indexes, strict=True)]
    historical = match is None
    choices, forecasts = {}, None
    if match is not None:
        if match['addresses'][previous.ARM] != q:
            raise ValueError('The development control used a different EC² address')
        prior = calibration.energy.independent(menus[0].prior, menus[0].states, tuple(map(len, public.domains)))
        forecasts = np.asarray([agreement.forecasts(menu, ids, prior, paid, decode.RATE)
                                for menu, ids, (paid, _) in zip(menus, indexes, history, strict=True)])
        choices = agreement.select(forecasts, q, match['addresses']['matched_independent'])
    old_plan = np.asarray(record['plans'])[:, 1 if historical else replay.INDEXES[1]]
    np.testing.assert_array_equal(predicted[q], old_plan)

    truth, observations = rank.factual(dialogue, prefix)
    if list(truth) != record['target'] or observations[q]-2 != record['observed']:
        raise ValueError('Changed an archived reference outcome')
    target = np.flatnonzero((menus[0].states == truth).all(axis=1))
    if len(target) > 1:
        raise ValueError('A closed menu contains duplicate states')
    returns, oracle, evidence = [], [], []
    for menu, prediction, observed in zip(menus, predicted, observations, strict=True):
        np.testing.assert_array_equal(menu.states, menus[0].states)
        y = observed-2
        _, mass = decode.label_components(len(prediction), y)
        correct = (prediction == truth).all(axis=1)
        possible = reachable(menu, target[0], truth, bindings) if len(target) else np.zeros(len(prediction), bool)
        if (correct & ~possible).any():
            raise ValueError('A frozen decoder prediction exceeds the family bound')
        returns.append(float(mass @ correct))
        oracle.append(float(mass @ possible))
        evidence.append([y, correct.astype(int).tolist(), possible.astype(int).tolist()])
    archive_score = record['scores'][replay.METHOD if historical else replay.INDEXES[1]]
    if abs(returns[q]-archive_score) > TOL:
        raise ValueError('The frozen score did not reproduce')
    control = record['scores'].get('matched_independent') if historical else None
    parts, covered = decompose(returns[q], max(returns), max(oracle), bool(len(target)),
                               returns[q] if control is None else control)
    return {'key': record['key'], 'current': q, 'history': history, 'returns': returns, 'oracle': oracle,
            'evidence': evidence, 'support': bool(len(target)), 'independent': control, 'error_parts': parts,
            'independent_deficit_parts': covered, 'choices': choices,
            'forecasts': None if forecasts is None else forecasts.tolist()}


def summarize(groups):
    result = {}
    comparisons = sum(len(PARTS) + (2 if rows[0]['independent'] is not None else len(agreement.METHODS))
                      for rows in groups.values())
    for group, rows in groups.items():
        current = np.asarray([r['returns'][r['current']] for r in rows])
        address, family, support = (np.asarray(values) for values in ([max(r['returns']) for r in rows],
                            [max(r['oracle']) for r in rows], [float(r['support']) for r in rows]))
        parts = np.asarray([r['error_parts'] for r in rows])
        np.testing.assert_allclose(current+parts.sum(axis=1), 1., atol=TOL, rtol=0.)
        delta = list(parts.T)
        row = {'frames': len(rows), 'accuracy_ceilings': (100.*np.mean([current, address, family, support], axis=1)).tolist(),
               'affected_frames': dict(zip(PARTS, (parts > TOL).sum(axis=0).tolist(), strict=True))}
        if rows[0]['independent'] is not None:
            independent = np.asarray([r['independent'] for r in rows])
            deficit = np.asarray([r['independent_deficit_parts'] for r in rows])
            lose = independent-current > TOL
            row.update(independent_loss_frames=int(lose.sum()),
                       independent_loss_dialogues=len({r['key'][0] for r, lost in zip(rows, lose, strict=True) if lost}),
                       deficit_points=dict(zip(PARTS, (100.*deficit.mean(axis=0)).tolist(), strict=True)),
                       remaining_loss_frames_after_location=int((independent-address > TOL).sum()),
                       remaining_loss_frames_after_family=int((independent-family > TOL).sum()),
                       independent_accuracy=float(100.*independent.mean()))
            delta.extend((address-independent, family-independent))
        else:
            chosen = np.asarray([[r['returns'][r['choices'][m]] for m in agreement.METHODS] for r in rows])
            gains = chosen-current[:, None]
            delta.extend(gains.T)
        limits, dialogues = replay.archive.intervals(rows, np.column_stack(delta), comparisons)
        row['dialogues'] = dialogues
        row['error_parts_pp'] = dict(zip(PARTS, limits[:len(PARTS)].tolist(), strict=True))
        if rows[0]['independent'] is not None:
            row['oracles_versus_independent_pp'] = limits[-2:].tolist()
        else:
            row['development_selectors'] = {m: {'accuracy': float(100.*chosen[:, i].mean()),
                'delta_pp': limits[len(PARTS)+i].tolist(),
                'switches': sum(r['choices'][m] != r['current'] for r in rows),
                'repairs': int((gains[:, i] > TOL).sum()), 'regressions': int((gains[:, i] < -TOL).sum())}
                for i, m in enumerate(agreement.METHODS)}
        print(group, row, flush=True)
        result[group] = row
    return result


def run(paths):
    inputs = {key: sha(getattr(paths, key)) for key in INPUTS}
    receipt = paths.historical.with_name('freeze.json')
    lock, h, development, reader_lock, roster, archive = map(rank.load, (receipt, paths.historical, paths.calibrated,
                                                     paths.reader_freeze, paths.roster, paths.cohorts))
    if (h['freeze'] != sha(receipt) or h['stage'] != 'historical_diagnostic' or h['method'] != replay.METHOD
            or lock['source'] != sha(replay.__file__) or lock['rate'] != decode.RATE
            or any(lock['inputs'][k] != v for k, v in inputs.items() if k != 'historical')
            or archive['datasets'] != reader_lock['datasets']):
        raise ValueError('The archived SGD comparison changed')
    e, j, u, d, rc = map(rank.load, (paths.energy, paths.joint, paths.unary, paths.decoder, paths.calibration))
    frozen = (np.asarray(u['fit']['weights']), [tuple(x) for x in j['named_pairs']],
              {k: np.asarray(v['weights']) for k, v in j['fit']['uncertain'].items()})
    learned = (development['terms'], {k: np.asarray(development['fit'][k]) for k in ('pooled', 'context', 'schema')},
               list(map(np.asarray, development['ensemble'])))
    fixed = frozen, np.asarray(e['fit'][1]['weights']), tuple(map(np.asarray, d['weights'])), learned
    reader = joblib.load(paths.reader)
    dev, _, identity = rank.read_split(paths.data/'dev')
    if identity != reader_lock['datasets'][1]:
        raise ValueError('The development release changed')
    expected = {tuple(r['key']): r for r in development['records']}
    comparator = {tuple(r['key']): r for r in rank.load(paths.baseline)['records']}
    records = []
    for dialogue, p in calibration.shared.previous.frame_rows(dev, reader, rc):
        key = p.cluster, p.service, p.turn
        records.append(measure(dialogue, p, expected.pop(key), fixed, match=comparator.pop(key)))
    if expected or comparator or len(records) != 758:
        raise ValueError('The development roster did not reproduce')
    seen = set(development['seen_services'])
    groups = {'development': records, 'development_unseen': [r for r in records if r['key'][1] not in seen]}
    for (group, partition), digest in zip(previous.screen.legacy.COHORTS.items(), reader_lock['datasets'][2:], strict=True):
        dialogues, _, identity = rank.read_split(paths.data/partition, multi=True)
        if identity != digest:
            raise ValueError('The historical release changed')
        keep = set(roster['roster'][group])
        originals = {(r['dialogue'], r['service'], r['turn']): r for r in archive['records'][group] if r['dialogue'] in keep}
        expected = {tuple(r['key']): r for r in h['records'][group]}
        groups[group] = [measure(dialogue, p, expected.pop(frame.key), fixed)
                         for frame, _, _, p, _, _, dialogue, _ in previous.screen.model_records(
                             [x for x in dialogues if x.cluster in keep], originals, reader, rc)]
        if expected or originals or {r['key'][0] for r in groups[group]} != keep:
            raise ValueError('The historical roster did not reproduce')
    report = summarize(groups)
    atomic_json(paths.output, {'stage': 'oracle_diagnostic', 'source': sha(__file__), 'inputs': inputs,
                'selector': sha(agreement.__file__), 'margin': agreement.MARGIN, 'forecasts': agreement.ESTIMATES,
                'rate': decode.RATE, 'summary': report, 'records': groups}, replace=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', *INPUTS, 'output'):
        parser.add_argument('--'+name.replace('_', '-'), type=Path, required=True)
    run(parser.parse_args())
