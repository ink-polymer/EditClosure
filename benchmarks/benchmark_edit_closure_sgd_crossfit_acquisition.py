"""Fit one-read acquisition against held-service payoffs of the grounded SGD decoder."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
from scipy.special import xlogy
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_sgd_grounded_acquisition as branch
from . import benchmark_edit_closure_sgd_realized_read as learned
from .edit_closure_policy_portfolio import relative_features


trial, rank = branch.trial, branch.rank
DEV_MODES = (*learned.LEARNED, 'ridge', 'minimum_gain', 'rerank_veto', 'unseen_ridge', 'service_minimum', 'service_median')
CONTROLS = ('original', 'analytic', 'ec2', 'mi', 'fixed', 'reweighted')
INPUTS = ('grounded', 'numeric', 'backbone', 'reader', 'reader_freeze', 'calibration')


def frame_rows(dialogues, reader, calibration):
    for dialogue, edits in rank.plans(dialogues, reader['hasher'], reader['reader']):
        program = rank.retention.decoder(dialogue, edits, calibration)
        for prefix in rank.slot.snapshots(dialogue, program, calibration['floor'], history=True):
            yield dialogue, prefix


def masked(dialogue, stop):
    return replace(dialogue, turns=tuple(replace(t, reference=(), earlier_call=dict.fromkeys(t.earlier_call))
                                         for t in dialogue.turns[:stop + 1]))


def state_profiles(prefix, cases):
    rows = []
    initial = np.asarray([p.argmax() for p in prefix.posterior])
    for (slot, (_, prior, keep, writes)), options in zip(prefix.anchors, cases, strict=True):
        _, mass, _, _ = rank.noisy.joint_readout(prior, keep, writes, rank.RATE)
        values = np.asarray([obs for obs, _ in options])
        weights = mass[values]
        states = np.asarray([s for _, s in options])
        frozen, grounded, protected = states.transpose(1, 0, 2)
        _, unique = np.unique(protected, axis=0, return_inverse=True)
        path_mass = np.bincount(unique, weights=weights)
        touched = protected != initial
        facts = np.column_stack(((protected != frozen).any(axis=1), (protected != grounded).any(axis=1),
                                 touched.sum(axis=1), touched[:, np.arange(len(initial)) != slot].any(axis=1),
                                 protected[:, slot] == values, np.sum(protected <= 1, axis=1)))
        rows.append([*(weights @ facts), -float(xlogy(path_mass, path_mass).sum()), float(path_mass.max()), len(path_mass)])
    return np.asarray(rows)


def collect(dialogue, prefix, models, local, pooled, known):
    visible = masked(dialogue, prefix.turn)
    forecast, constant, cases = branch.collect(visible, prefix, models, local, pooled, known)
    profiles = np.column_stack((forecast[:, 1], forecast[:, 1] - forecast[:, 0], state_profiles(prefix, cases)))
    common = np.column_stack((learned.repair.covariates(prefix)[0], learned.paired.response_profiles(prefix),
                              learned.temporal.text_witnesses(prefix, visible)))
    features = np.column_stack((common, relative_features(profiles)))
    # The realized reference and logged values enter only after public features are complete.
    returns, clean, _ = branch.fact_scores(dialogue, prefix, cases)
    history = tuple((slot, time) for slot, (time, *_) in prefix.anchors)
    if any(time > prefix.turn for _, time in history):
        raise ValueError('The acquisition model proposed an illegal address')
    return learned.Frame((prefix.cluster, prefix.service, prefix.turn), history, common, features, returns[:, 2],
                         clean[:, 2].astype(int), tuple(constant[1])), forecast, constant, returns


def fit_fold(fitting):
    local, pooled = trial.rank.train_relations(fitting), trial.robust.schema_counts(fitting)
    legacy, typed, receipts = trial.training_rows(fitting, local)
    del legacy
    columns = tuple(range(len(trial.prior.OLD)))
    fixed, _ = trial.prior.fit(typed, columns)
    text, _ = trial.prior.fit(typed, (*columns, *trial.prior.TEXT))
    tree = trial.prior.fit_tree(typed, fixed)
    return (fixed, text, text, tree, tree), local, pooled, receipts


def held_service_rows(fitting):
    groups = np.asarray([d.service for d, _ in fitting])
    folds, rows = [], []
    for fold, (train, held) in enumerate(GroupKFold(n_splits=learned.FOLDS).split(fitting, groups=groups), 1):
        seen, unseen = set(groups[train]), set(groups[held])
        if seen & unseen:
            raise ValueError('A terminal model was trained on an acquisition-label service')
        models, local, pooled, receipts = fit_fold([fitting[i] for i in train])
        if set(receipts) != seen:
            raise ValueError('A supervised label fell outside the fitting services')
        print('Terminal fold', fold, 'training', len(train), 'held', len(held), sorted(unseen), flush=True)
        rows.extend(collect(*fitting[i], models, local, pooled, False)[0] for i in held)
        folds.append({'fit': sorted(seen), 'held': sorted(unseen), 'train_frames': len(train), 'held_frames': len(held),
                      'training_menus': sum(v['menus'] for v in receipts.values())})
    if {r.key for r in rows} != {(p.cluster, p.service, p.turn) for _, p in fitting} or len(rows) != len(fitting):
        raise ValueError('The held-service acquisition labels are not one-per-frame')
    return rows, folds


def fit_ridge(rows):
    sizes = Counter(r.key[1] for r in rows)
    design, target, weights = [], [], []
    for r in rows:
        design.append(r.enriched - r.enriched.mean(axis=0))
        target.extend(r.returns - r.returns.mean())
        weights.extend(np.full(len(r.history), 1. / (sizes[r.key[1]] * len(r.history))))
    matrix = np.concatenate(design)
    weights = np.asarray(weights)
    scale = np.maximum(np.sqrt((weights @ (matrix * matrix)) / weights.sum()), .05)
    model = Ridge(alpha=30., fit_intercept=False)
    model.fit(matrix / scale, target, sample_weight=weights * (len(rows) / weights.sum()))
    return model, scale


def centered_gain(row, anchor, fit):
    model, scale = fit
    return model.predict((row.enriched - row.enriched[anchor]) / scale)


def pick(row, anchor, alternative, rankers, linear, committee, seen):
    proposals, values = learned.decide(row, anchor, rankers)
    utility = centered_gain(row, anchor, linear)
    service = np.asarray([centered_gain(row, anchor, fit) for fit in committee])
    minimum = np.minimum(utility, np.minimum(values['generic_pair'], values['terminal_hurdle']))
    risk = min(utility[alternative], values['terminal_hurdle'][alternative])
    proposed_ridge = learned.choice(utility, anchor, row.constant)
    choices = {**proposals, 'ridge': proposed_ridge,
               'minimum_gain': learned.choice(minimum, anchor, row.constant),
               'rerank_veto': anchor if risk < -learned.MARGIN else alternative,
               'unseen_ridge': anchor if seen else proposed_ridge,
               'service_minimum': learned.choice(service.min(axis=0), anchor, row.constant),
               'service_median': learned.choice(np.median(service, axis=0), anchor, row.constant)}
    return choices, {**{m: v.tolist() for m, v in values.items()}, 'ridge': utility.tolist(),
                     'service_fits': service.tolist()}


def run(paths):
    read = branch.replay.screen.read
    grounded, numeric, backbone, lock, calibration = map(read, (paths.grounded, paths.numeric, paths.backbone,
                                                               paths.reader_freeze, paths.calibration))
    identity = {m: sha(getattr(paths, m)) for m in INPUTS}
    if (grounded['stage'] != 'development' or grounded['source'] != sha(branch.__file__)
            or grounded['implementation'] != sha(branch.compounds.__file__) or grounded['inputs']['development'] != identity['numeric']
            or any(grounded['inputs'][k] != identity[k] for k in ('reader', 'reader_freeze', 'calibration', 'backbone'))
            or lock['model'] != identity['reader']):
        raise ValueError('Expected the same maintained terminal model and development roster')
    model = joblib.load(paths.reader)
    train, dev = [branch.replay.screen.read_split(paths.data/split) for split in ('train', 'dev')]
    train_text, dev_text = ({rank.noisy.fingerprint(d) for d in part[0]} for part in (train, dev))
    if train_text & dev_text or train_text | dev_text != set(model['fit_text']) or [train[2], dev[2]] != lock['datasets'][:2]:
        raise ValueError('Training and development sources changed or overlap')
    fitting = list(frame_rows(train[0], model, calibration))
    if len(fitting) != lock['frames'][0]:
        raise ValueError('The true supervision frame set changed')
    train_rows, folds = held_service_rows(fitting)
    rankers = learned.fit_queries(train_rows)
    linear = fit_ridge(train_rows)
    committee = [fit_ridge([r for r in train_rows if r.key[1] in fold['fit']]) for fold in folds]
    train_pairs = sum(len(r.history) * (len(r.history) - 1) for r in train_rows)
    model_names = set(numeric['reader_training_services'])
    models, local, pooled = branch.replay.train(paths, model, calibration, lock, numeric, backbone)
    archived = {tuple(r['key']): r for r in grounded['records']}
    rows = []
    for dialogue, prefix in frame_rows(dev[0], model, calibration):
        seen = dialogue.service in model_names
        row, forecast, constants, returns = collect(dialogue, prefix, models, local, pooled, seen)
        old = archived.pop(row.key)
        if list(map(list, row.history)) != old['history']:
            raise ValueError('The acquired frame changed addresses')
        np.testing.assert_allclose(forecast, old['forecast'], atol=1e-12, rtol=0.)
        np.testing.assert_allclose(returns, old['scores'], atol=1e-12, rtol=0.)
        if [[list(q) if q is not None else None for q in group] for group in constants] != old['constant']:
            raise ValueError('The prior terminal outcome equivalence changed')
        anchor, nominal = old['original'], old['choices'][1]['reweighted']
        choices, predicted = pick(row, anchor, nominal, rankers, linear, committee, seen)
        rows.append({'key': row.key, 'history': row.history, 'original': anchor, 'nominal': nominal,
                     'selected': choices, 'predicted': predicted, 'scores': row.returns.tolist(), 'clean': row.clean.tolist(),
                     'controls': {k: old['choices'][1][k] for k in CONTROLS}})
    if archived or len(rows) != lock['frames'][1]:
        raise ValueError('The held development frame roster changed')
    print('Held-service acquisition labels', len(train_rows), 'frames and', train_pairs, 'ordered pairs', flush=True)
    for name, sample in (('all', rows), ('unseen', [r for r in rows if r['key'][1] not in model_names])):
        print(name, {m: 100. * float(np.mean([r['scores'][r['selected'][m]] for r in sample])) for m in DEV_MODES}, flush=True)
    atomic_json(paths.output, {'stage': 'development', 'source': sha(__file__), 'inputs': identity, 'folds': folds,
                 'methods': DEV_MODES, 'training_frames': len(train_rows), 'training_pairs': train_pairs, 'margin': learned.MARGIN,
                 'reader_training_services': sorted(model_names), 'records': rows})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for key in ('data', *INPUTS, 'output'):
        cli.add_argument('--' + key.replace('_', '-'), type=Path, required=True)
    run(cli.parse_args())
