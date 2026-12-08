"""Freeze the slot-history SGD selector and screen two disjoint archived rosters."""

import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_expected_reward_screen as earlier
from . import benchmark_edit_closure_sgd_refit_selection as refit
from .edit_closure_dialogue import delayed_snapshots, plans, read_split


legacy, slot = earlier.original, refit.slot
noisy, repair, pairs, reward = slot.noisy, refit.repair, refit.pairs, refit.reward
RATE, SAMPLE = refit.RATE, legacy.SAMPLE
SALT = 'editclosure-sgd-refit-screen-20261125-v1'
MODE, RISK, MARGIN = 'slot_history', .5, .05
BASELINES = ('analytic', 'ec2', 'mi', 'refit_direct_pair', 'refit_pointwise', 'guarded_pointwise',
             'frozen_pair_hurdle', 'frozen_expected', 'frozen_generic', 'frozen_temporal',
             'global_pair_hurdle', 'global_expected', 'archived_robust')
METHODS = ('editclosure', *BASELINES)
INPUTS = ('development', 'calibration', 'cohorts', 'older_freeze', 'older_model', 'reward_freeze',
          'reward_model', 'first_roster', 'second_roster')


def sources():
    own = (__file__, refit.__file__, slot.__file__, pairs.__file__)
    return {**earlier.sources(), **{Path(p).name: sha(p) for p in own}}


def read(path):
    return json.loads(path.read_bytes())


def identities(args):
    return {k: sha(getattr(args, k)) for k in INPUTS}


def freeze(args):
    inputs = identities(args)
    old, reward_lock = read(args.older_freeze), read(args.reward_freeze)
    first, second = read(args.first_roster), read(args.second_roster)
    development, calibration = read(args.development), read(args.calibration)
    if (development['source'] != sha(refit.__file__) or development['inputs']['archive'] != inputs['calibration']
            or calibration['implementation'] != sha(slot.__file__) or old['sources'] != legacy.identities()
            or reward_lock['sources'] != earlier.sources() or old['datasets'] != reward_lock['datasets']
            or old['cohorts'] != inputs['cohorts'] or reward_lock['cohorts'] != inputs['cohorts']
            or old['model'] != inputs['older_model'] or reward_lock['model'] != inputs['reward_model']
            or reward_lock['baseline'] != inputs['older_model'] or reward_lock['prior_freeze'] != inputs['older_freeze']
            or first['freeze'] != inputs['older_freeze'] or second['freeze'] != inputs['reward_freeze']
            or second['excluded_roster'] != inputs['first_roster']):
        raise ValueError('Expected the frozen development and prior screening artifacts')
    trained = joblib.load(args.older_model)
    train, dev = [read_split(args.data / s) for s in ('train', 'dev')]
    fingerprints = {noisy.fingerprint(d) for part in (train, dev) for d in part[0]}
    if [train[2], dev[2]] != old['datasets'][:2] or fingerprints != set(trained['fit_text']):
        raise ValueError('The fitted text source or data snapshot changed')
    cohorts = [list(plans(d[0], trained['hasher'], trained['reader'])) for d in (train, dev)]
    fit = [list(refit.collect(c, MODE, calibration)) for c in cohorts]
    old_fit = [list(refit.temporal.collect(c, trained['floor'], trained['parameters'])) for c in cohorts]
    if list(map(len, fit)) != list(map(len, old_fit)) or list(map(len, fit)) != old['frames']:
        raise ValueError('The matched supervision roster changed')
    recorded = {tuple(r['key']): r for r in development['records'][MODE]}
    for row in fit[1]:
        expected = recorded.pop(row.key)
        np.testing.assert_array_equal(row.returns, expected['values'])
    if recorded:
        raise ValueError('Some published development frames were not replayed')
    joblib.dump({'updated': pairs.fit(fit[0] + fit[1]), 'original': pairs.fit(old_fit[0] + old_fit[1])}, args.model, compress=3)
    atomic_json(args.freeze, {'model': sha(args.model), 'inputs': inputs, 'sources': sources(), 'mode': MODE,
                             'rule': [RISK, MARGIN], 'datasets': old['datasets'], 'fit_frames': old['frames'],
                             'salt': SALT, 'sample': SAMPLE, 'rate': RATE, 'baselines': BASELINES})
    print('Locked candidate and baselines before scoring', sha(args.freeze), flush=True)


def pick_rosters(records, banned):
    roster = {}
    exclude = set(banned)
    for name in legacy.COHORTS:
        available = {r['dialogue'] for r in records[name]} - exclude
        if len(available) < SAMPLE:
            raise ValueError(f'Not enough disjoint dialogue identifiers in {name}')
        roster[name] = sorted(available, key=lambda key: sha256(f'{SALT}:{name}:{key}'.encode()).digest())[:SAMPLE]
        exclude.update(roster[name])
    return roster


def raw_snapshots(d, sequence):
    calls = [set(t.earlier_call) for t in d.turns]
    for t, anchors, posterior in delayed_snapshots(d.slots, d.domains, calls, sequence):
        if len(anchors) >= 2:
            yield noisy.Prefix(d.cluster, d.service, t, tuple(posterior), tuple(sorted(anchors.items())), (), ())


def updated_public(d, p):
    x, _, _, _, effect, policies, _, _ = repair.covariates(p)
    common = np.column_stack((x, refit.risk.paired.response_profiles(p)))
    enriched = np.column_stack((common, refit.temporal.text_witnesses(p, d)))
    history = tuple((i, a[0]) for i, a in p.anchors)
    return refit.Frame((d.cluster, d.service, p.turn), history, (common, enriched), np.zeros(len(history)), effect, policies, 0, None)


def model_records(dialogues, archived, trained, calibration):
    types = {k: d['parameters'] for k, d in calibration['calibration']['type'].items() if 'parameters' in d}
    slots = {tuple(k.split('/')): d['parameters'] for k, d in calibration['calibration']['slot'].items() if 'parameters' in d}
    fit_text = set(trained['fit_text'])
    masked = [replace(d, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call)) for t in d.turns))
              for d in dialogues]
    for raw, (d, edits) in zip(dialogues, plans(masked, trained['hasher'], trained['reader']), strict=True):
        fitted = slot.calibrated_edits(d, edits, calibration['global'], types, slots)
        histories = slot.snapshots(d, fitted, calibration['floor'], history=True)
        global_edits = slot.local.recalibrate(edits, trained['parameters'])
        snapshots = zip(histories, raw_snapshots(d, global_edits), raw_snapshots(d, edits), strict=True)
        for p, old_prefix, original_prefix in snapshots:
            if noisy.fingerprint(d) in fit_text:
                raise ValueError('A screening input overlaps fitted dialogue text')
            current = updated_public(d, p)
            record = archived.pop(current.key)
            old_public = legacy.public_frame(old_prefix, d, trained['floor'])
            a = old_public[0].old
            if (a.key != current.key or a.history != current.history or list(map(list, a.history)) != record['history']
                    or p.turn != original_prefix.turn or tuple((i, m[0]) for i, m in original_prefix.anchors) != a.history):
                raise ValueError('A candidate changed the eligible history or frame')
            old_ex = refit.temporal.Example(a.key, a.history, (old_public[0].features, old_public[1]), a.exact, a.available_gain)
            yield (current, old_ex, old_public, p, noisy.condition(old_prefix, trained['floor']),
                   noisy.condition(original_prefix, trained['floor']), raw, record)


def choose_group(public, old_predictions, models, expected_model, expected_rule):
    updated, previous = [r[0] for r in public], [r[1] for r in public]
    safe, risk_weight, threshold = expected_rule
    anchors = [r[safe] for r in old_predictions]
    gains = reward.expected_gains(previous, expected_model)
    loss = reward.expected_harm(previous, anchors, expected_model)
    expected_position = [reward.choose(r, u, h, q, risk_weight, threshold)
                         for r, u, h, q in zip(previous, gains, loss, anchors, strict=True)]
    current = pairs.direction_models(updated, models['updated'])
    original = pairs.direction_models(previous, models['original'])
    for r, old, (d, point), (od, _), q, selections in zip(updated, previous, current, original, expected_position,
                                                       old_predictions, strict=True):
        utility, cost, _ = pairs.estimate(d, r.effect, q)
        old_u, old_cost, _ = pairs.estimate(od, old.effect, q)
        treatment = reward.choose(r, utility[2], cost[2], q, RISK, MARGIN)
        old_candidate = reward.choose(old, old_u[2], old_cost[2], q, RISK, MARGIN)
        yield {'editclosure': treatment, **r.policies,
               'refit_direct_pair': reward.choose(r, utility[0], cost[0], q, RISK, MARGIN),
               'refit_pointwise': int(np.argmax(point)),
               'guarded_pointwise': reward.choose(r, point / 6., np.zeros_like(point), treatment, 0., .01),
               'frozen_pair_hurdle': old_candidate, 'frozen_expected': q,
               'frozen_generic': selections['matched_all_labels'], 'frozen_temporal': selections['editclosure'],
               'global_pair_hurdle': old_candidate, 'global_expected': q, 'archived_robust': selections['archived_robust']}


def score(row, choices):
    current, _, _, prefix, previous, original, dialogue, record = row
    actual = {}
    for name, selected in choices.items():
        if not 0 <= selected < len(current.history):
            raise ValueError('Choice is outside the one-read budget')
        predicted = original if name == 'archived_robust' else previous if name.startswith('global_') else prefix
        j, (time, prior, keep, writes) = predicted.anchors[selected]
        reference = dialogue.turns[predicted.turn].reference
        value = dialogue.domains[j].index(dialogue.turns[time].earlier_call[dialogue.slots[j]])
        other = all(int(p.argmax()) == reference[k] for k, p in enumerate(predicted.posterior) if k != j)
        _, _, response, _ = noisy.joint_readout(prior, keep, writes, RATE)
        actual[name] = noisy.actual_expected(other * (response == reference[j]), value, RATE, 'iid')
    if abs(actual['archived_robust'] - record['expected']['replan']) > 1e-12:
        raise ValueError('The archived same-budget robust baseline did not reproduce')
    return {'key': current.key, 'history': current.history, 'choices': choices, 'scores': actual}


def compare(rows):
    scores = np.asarray([[r['scores'][k] for k in METHODS] for r in rows])
    gains = scores[:, :1] - scores[:, 1:]
    groups = defaultdict(lambda: np.zeros(len(METHODS)))
    for r, value in zip(rows, gains, strict=True):
        groups[r['key'][0]] += np.r_[1., value]
    if len(groups) != SAMPLE:
        raise ValueError('The locked screen omitted an original dialogue')
    matrix = np.asarray(list(groups.values()))
    rng = np.random.default_rng(12729)
    samples = []
    for _ in range(100):
        drawn = matrix[rng.integers(len(matrix), size=(2000, len(matrix)))].sum(axis=1)
        samples.append(drawn[:, 1:] / drawn[:, :1])
    tail = .025 / (len(BASELINES) * len(legacy.COHORTS))
    bounds = np.quantile(np.concatenate(samples), (tail, 1. - tail), axis=0).T
    return {'frames': len(rows), 'dialogues': len(groups), 'accuracy': dict(zip(METHODS, scores.mean(axis=0).tolist(), strict=True)),
            'paired': {m: {'delta': float(d.mean()), 'interval': b.tolist(), 'wins': int((d > 1e-12).sum()),
                           'losses': int((d < -1e-12).sum())} for m, d, b in zip(BASELINES, gains.T, bounds, strict=True)},
            'pass': bool((bounds[:, 0] > 0.).all())}


def screen(args):
    lock = read(args.freeze)
    if (lock['inputs'] != identities(args) or lock['sources'] != sources() or lock['model'] != sha(args.model)
            or (lock['mode'], lock['rule'], lock['rate'], lock['salt'], lock['sample'], tuple(lock['baselines']))
            != (MODE, [RISK, MARGIN], RATE, SALT, SAMPLE, BASELINES)):
        raise ValueError('The candidate, inputs, or protocol changed after locking')
    historic = read(args.cohorts)
    if historic['datasets'] != lock['datasets']:
        raise ValueError('The prior official and reserve archives differ from the locked protocol')
    used = (read(args.first_roster)['roster'], read(args.second_roster)['roster'])
    banned = {key for roster in used for identifiers in roster.values() for key in identifiers}
    roster = pick_rosters(historic['records'], banned)
    atomic_json(args.roster, {'freeze': sha(args.freeze), 'roster': roster})
    calibration = read(args.calibration)
    trained, expected_model, fit = (joblib.load(path) for path in (args.older_model, args.reward_model, args.model))
    expected_rule = read(args.reward_freeze)['candidate_rule']
    prepared, report, by_cohort = {}, {}, {}
    for (name, partition), manifest in zip(legacy.COHORTS.items(), lock['datasets'][2:], strict=True):
        dialogues, _, receipt = read_split(args.data / partition, multi=True)
        if receipt != manifest:
            raise ValueError('Official or reserve SGD input files differ from the pinned snapshot')
        keep = set(roster[name])
        archived = {(r['dialogue'], r['service'], r['turn']): r for r in historic['records'][name] if r['dialogue'] in keep}
        public = list(model_records([d for d in dialogues if d.cluster in keep], archived, trained, calibration))
        if archived or {row[0].key[0] for row in public} != keep:
            raise ValueError('The screening frame roster changed')
        old_addresses = [{'selected': {'replan': r[-1]['selected']['replan']}} for r in public]
        old_picks = list(legacy.predictions([r[2] for r in public], old_addresses, trained))
        picked = list(choose_group(public, old_picks, fit, expected_model, expected_rule))
        prepared[name] = public, picked
    print('Frozen read choices for both cohorts before scoring', flush=True)
    for name, (public, picked) in prepared.items():
        by_cohort[name] = [score(row, choice) for row, choice in zip(public, picked, strict=True)]
        report[name] = compare(by_cohort[name])
        print(name, report[name], flush=True)
    atomic_json(args.output, {'freeze': sha(args.freeze), 'roster': sha(args.roster), 'results': report, 'records': by_cohort,
                             'pass': all(p['pass'] for p in report.values()), 'historical_cohorts': True})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    for mode, outputs in (('freeze', ('model', 'freeze')), ('screen', ('roster', 'output'))):
        p = sub.add_parser(mode)
        for k in ('data', *INPUTS, 'model', 'freeze', *(() if mode == 'freeze' else outputs)):
            p.add_argument('--' + k.replace('_', '-'), dest=k, type=Path, required=True)
        p.set_defaults(outputs=outputs)
    a = cli.parse_args()
    if any(getattr(a, k).exists() for k in a.outputs):
        cli.error('Use fresh output paths')
    (freeze if a.command == 'freeze' else screen)(a)
