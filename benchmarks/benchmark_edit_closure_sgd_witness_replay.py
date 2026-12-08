"""Replay a frozen one-read SGD decoder on both previously scored screening cohorts."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_read_responsibility as candidate
from . import benchmark_edit_closure_sgd_refit_screen as screen
from .results.edit_closure_sgd_service_robust_20261125.verify import intervals


energy, joint, rank, shared = candidate.energy, candidate.joint, candidate.rank, candidate.shared
ARM = 'witness_then_calibrated'
MATCHED = ('matched_ec2', 'matched_mi', 'matched_utility', 'matched_independent', 'independent_at_ec2',
           'witness_only', 'calibrated_only', 'witness_at_independent')
CONTROLS = (*MATCHED, 'archived_compound', *screen.METHODS)
INPUTS = (*candidate.INPUTS, 'development', 'assessment', 'screen', 'screen_freeze', 'roster', 'cohorts', 'compound')


def policies(d, p, frozen, shape, weights, anchor, *, calibration):
    history = [[i, stamp] for i, (stamp, *_) in p.anchors]
    menus = list(candidate.branches(d, p, frozen, shape))
    channels = list(joint.transport(p))
    cartesian = tuple(map(len, d.domains))
    original, independent, forecasts, independent_utility = [], [], [], []
    factorized = energy.independent(menus[0].prior, menus[0].states, cartesian)
    for menu, (slot, law) in zip(menus, channels, strict=True):
        kernel = law[:, menu.states[:, slot]].T
        full, utility = energy.cross.decisions(menu.states, menu.prior, kernel, slot)
        separate, control = energy.cross.decisions(menu.states, factorized, kernel, slot)
        original.append(full[:, 0])
        independent.append(separate[:, 0])
        forecasts.append(utility)
        independent_utility.append(control)
    expected, ec2, mi, _ = energy.unary.best_addresses(np.asarray(forecasts), anchor)
    own = energy.unary.best_addresses(np.asarray(independent_utility), anchor)[0]
    def decode(q):
        menu = menus[q]
        proposals, _ = candidate.select(menu, weights)
        if not np.array_equal(menu.states[proposals[:, 0]], original[q]):
            raise ValueError('The fixed joint decoder did not reproduce')
        witness = [menu.states[np.where(menu.witnessed, proposals[:, 1], proposals[:, col])] for col in (4, 0)]
        return (*witness, menu.states[proposals[:, 4]])

    decoded, witness_only, calibrated = decode(ec2)
    if not calibration:
        return history, {ARM: ec2, 'matched_independent': own, 'witness_at_independent': own}, {
            ARM: decoded, 'matched_independent': independent[own], 'witness_at_independent': decode(own)[0]}
    return history, {ARM: ec2, **dict(zip(MATCHED, (ec2, mi, expected, own, ec2, ec2, ec2, own), strict=True))}, {
        ARM: decoded, 'matched_ec2': original[ec2], 'matched_mi': original[mi], 'matched_utility': original[expected],
        'matched_independent': independent[own], 'independent_at_ec2': independent[ec2], 'witness_only': witness_only,
        'calibrated_only': calibrated, 'witness_at_independent': decode(own)[0]}


def score(d, p, chosen, predictions):
    target, readings = rank.factual(d, p)
    scores, clean, outcomes = {}, {}, {}
    for name, q in chosen.items():
        y = readings[q] - 2
        truth = np.all(predictions[name] == target, axis=1)
        _, mass = candidate.label_components(len(truth), y)
        scores[name] = float(mass @ truth)
        clean[name] = int(truth[y])
        outcomes[name] = truth.astype(int).tolist()
    return scores, clean, outcomes, readings


def check_development(data, reader, calibration, tree, dev, assessment, frozen, shape, weights):
    expected = {tuple(r['key']): r for r in dev['records']}
    probes = {tuple(r['key']): r for r in assessment['witness_probes']}
    older = {tuple(r['key']): r['original'] for r in tree['records']}
    rows = []
    for d, p in shared.previous.frame_rows(data, reader, calibration):
        key = (p.cluster, p.service, p.turn)
        target, probe = expected.pop(key), probes.pop(key)
        history, chosen, predicted = policies(d, p, frozen, shape, weights, older.pop(key), calibration=False)
        if history != target['history'] or chosen[ARM] != target['address']:
            raise ValueError('The development replay did not use the pinned EC² address')
        points, clean, _, _ = score(d, p, chosen, predicted)
        np.testing.assert_allclose(points[ARM], probe['score'][1], atol=1e-12, rtol=0.)
        if clean[ARM] != probe['clean'][1]:
            raise ValueError('The frozen witness rule changed on development')
        rows.append({'key': key, 'addresses': chosen, 'score': points, 'clean': clean})
    if expected or probes or older:
        raise ValueError('Some original development observations were omitted')
    return rows


def summarize(by_group):
    family = len(by_group) * (len(CONTROLS) + 1)
    result = {}
    for group, rows in by_group.items():
        method = np.asarray([r['scores'][ARM] for r in rows])
        contrasts = np.asarray([[r['scores'][k] for k in CONTROLS] for r in rows])
        gap = method[:, None] - contrasts
        gap[np.abs(gap) < 1e-12] = 0.
        aligned_gain = np.array([r['scores']['witness_at_independent'] - r['scores']['matched_independent'] for r in rows])
        bounds, dialogues = intervals(rows, np.column_stack((gap, aligned_gain)), family)
        accuracy = 100 * np.column_stack((method, contrasts)).mean(axis=0)
        before = CONTROLS.index('matched_ec2')
        old_clean, new_clean = (np.array([r['clean'][k] for r in rows]) for k in ('matched_ec2', ARM))
        outcome = {'frames': len(rows), 'dialogues': dialogues,
                   'percent': dict(zip((ARM, *CONTROLS), accuracy.tolist(), strict=True)),
                   'delta_pp': dict(zip(CONTROLS, bounds[:-1].tolist(), strict=True)),
                   'witness_vs_independent_at_independent_pp': bounds[-1].tolist(),
                   'repair_dialogues': len({r['key'][0] for r, v in zip(rows, gap[:, before], strict=True) if v > 1e-12}),
                   'regression_dialogues': len({r['key'][0] for r, v in zip(rows, gap[:, before], strict=True) if v < -1e-12}),
                   'clean_fixes': int((new_clean > old_clean).sum()), 'clean_losses': int((new_clean < old_clean).sum())}
        result[group] = outcome
        print(group, outcome['frames'], outcome['percent'][ARM], outcome['delta_pp']['matched_ec2'],
              'clean fix/loss', outcome['clean_fixes'], outcome['clean_losses'], flush=True)
    return family, result


def run(paths):
    read = screen.read
    inputs = {k: sha(getattr(paths, k)) for k in INPUTS}
    dev, assessment, energy_doc, tree, unary, reader_lock, lock, calibration = map(
        read, (paths.development, paths.assessment, paths.energy, paths.joint, paths.unary,
               paths.reader_freeze, paths.screen_freeze, paths.calibration))
    if (dev['stage'] != 'development' or dev['source'] != sha(candidate.__file__)
            or assessment['development'] != inputs['development'] or dev['methods'] != list(candidate.ARMS)
            or any(dev['inputs'][k] != inputs[k] for k in candidate.INPUTS)
            or lock['inputs']['cohorts'] != inputs['cohorts'] or reader_lock['model'] != inputs['reader']
            or lock['datasets'] != reader_lock['datasets']):
        raise ValueError('The development candidate or original screening snapshot changed')
    reader = joblib.load(paths.reader)
    frozen = (np.asarray(unary['fit']['weights']), [tuple(k) for k in tree['named_pairs']],
              {k: np.asarray(v['weights']) for k, v in tree['fit']['uncertain'].items()})
    shape, weights = np.asarray(energy_doc['fit'][1]['weights']), tuple(map(np.asarray, dev['weights']))
    validation, _, check = rank.read_split(paths.data/'dev')
    if check != lock['datasets'][1]:
        raise ValueError('Pinned raw development split changed')
    dev_trace = check_development(validation, reader, calibration, tree, dev, assessment, frozen, shape, weights)
    print('Verified the frozen witness selection on all 758 raw development frames', flush=True)
    paths.output.mkdir(parents=True)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'stage': 'historical_diagnostic', 'source': sha(__file__),
                         'implementation': sha(candidate.__file__), 'inputs': inputs, 'method': ARM, 'controls': CONTROLS,
                         'tie_anchor': 'archived_public_editclosure', 'rate': candidate.RATE})
    atomic_json(paths.output/'development-replay.json', {'stage': 'development_diagnostic', 'freeze': sha(freeze), 'records': dev_trace})
    previous, roster, archive, compound = map(read, (paths.screen, paths.roster, paths.cohorts, paths.compound))
    if (previous['freeze'] != inputs['screen_freeze'] or previous['roster'] != inputs['roster']
            or compound['stage'] != 'historical_diagnostic' or archive['datasets'] != lock['datasets']):
        raise ValueError('The previously scored cohorts or controls changed')
    groups = {}
    for (name, partition), receipt in zip(screen.legacy.COHORTS.items(), lock['datasets'][2:], strict=True):
        dialogues, _, original = rank.read_split(paths.data/partition, multi=True)
        if receipt != original:
            raise ValueError('A frozen historical split changed')
        keep = set(roster['roster'][name])
        supplied = {(r['dialogue'], r['service'], r['turn']): r for r in archive['records'][name] if r['dialogue'] in keep}
        archive_rows = {tuple(r['key']): r for r in previous['records'][name]}
        old_ranked = {tuple(r['key']): r for r in compound['records'][name]}
        rows = []
        for row in screen.model_records([d for d in dialogues if d.cluster in keep], supplied, reader, calibration):
            frame, _, _, prefix, _, _, dialogue, _ = row
            key = frame.key
            expected, earlier = archive_rows.pop(key), old_ranked.pop(key)
            archived = screen.score(row, expected['choices'])['scores']
            if (archived != expected['scores'] or expected['choices'] != earlier['control_reads']
                    or expected['history'] != earlier['history'] or archived != earlier['controls']):
                raise ValueError('An archived same-budget control did not reproduce')
            history, choices, predicted = policies(dialogue, prefix, frozen, shape, weights, expected['choices']['editclosure'],
                                                   calibration=True)
            if history != expected['history'] or any(t > key[2] for _, t in history):
                raise ValueError('The new decoder changed the legal history')
            scores, clean, responses, observed = score(dialogue, prefix, choices, predicted)
            if choices[ARM] != choices['matched_ec2']:
                raise ValueError('The candidate selected a different address from matched EC²')
            point = {**scores, 'archived_compound': earlier['scores'][-1], **archived}
            rows.append({'key': key, 'history': history, 'choices': choices, 'scores': point, 'clean': clean,
                         'responses': responses, 'observed': observed, 'archived_choices': expected['choices']})
        if supplied or archive_rows or old_ranked or {r['key'][0] for r in rows} != keep:
            raise ValueError('An original historical frame did not replay')
        groups[name] = rows
        print('Rebuilt', name, len(rows), 'frames', flush=True)
    family, result = summarize(groups)
    atomic_json(paths.output/'historical.json', {'stage': 'historical_diagnostic', 'freeze': sha(freeze),
                'method': ARM, 'family': family, 'results': result, 'records': groups})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + name.replace('_', '-'), dest=name, type=Path, required=True)
    run(cli.parse_args())
