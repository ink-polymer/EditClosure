"""Estimate paired terminal-state returns before buying one historical field."""

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_acceptance as acceptance
from . import benchmark_edit_closure_complete as complete
from . import benchmark_edit_closure_open_update as expanded
from . import benchmark_edit_closure_selective_repair as selective
from .benchmark_edit_closure_copy_rank import other_queries
from .benchmark_edit_closure_lineage import SUPPORT
from .benchmark_edit_closure_source_verifier import make_frames
from .edit_closure_acceptance import model_inputs
from .edit_closure_crosswoz import load, read_split
from .edit_closure_open_spans import field_text_hints, predict_spans, visible_prefix
from .edit_closure_open_update import OpenUpdate, query_features
from .edit_closure_policy_portfolio import relative_features
from .edit_closure_state_correction import StateCorrection
from .results.edit_closure_source_verifier_20261124.route_recovery import masked_development


CONTROL = ('mi', 'ec2', 'frozen', 'analytic')
FAMILIES = ('ridge', 'trees')
MARGINS = (.005, .02, .05, .10)


@dataclass(frozen=True)
class FieldReceipts:
    key: tuple
    stratum: str
    section: str
    inputs: np.ndarray
    controls: dict
    reads: tuple
    endpoints: int
    reference: tuple
    sources: tuple


def freeze_identity(paths):
    return {'opening': acceptance.identity(paths), 'guard': sha(paths.guard), 'code': sha(Path(__file__))}


def partitions(paths, stage, parser, frozen, vectorizer):
    if stage in ('train', 'val'):
        release = read_split(paths.data, stage)
        dialogue, x, manifest, _, _ = load(paths.data, paths.features/'embeddings', stage, vectorizer,
                                            parser['weight_sha'], parser['routes']['vocab'], parser['routes']['places'], release)
        if manifest != parser['train' if stage == 'train' else 'dev']:
            raise ValueError('Input embeddings differ from the pinned train/dev archive')
        yield 'ordinary', 'ordinary', release[0], make_frames(dialogue, x, parser)
        if stage == 'val':
            raw, acts, cues, _, originals = masked_development(paths.data)
            dialogue, x, _ = complete.projection(raw, acts, vectorizer, paths.weights, paths.cache/'alias-dev', parser, cues)
            support = complete.route_support(raw, originals)
            frames = complete.verified_frames(dialogue, x, parser, support, frozen['configuration']['metadata']['boost'])
            yield 'metadata', 'metadata', raw, frames
    else:
        for name in complete.TESTS:
            raw, acts, cues, support, _ = complete.cohort(paths.data, paths.past, name, parser)
            dialogue, x, _ = complete.projection(raw, acts, vectorizer, paths.weights, paths.cache/name, parser, cues)
            section = 'metadata' if cues is not None else 'ordinary'
            config = frozen['configuration'][section]
            yield name, section, raw, complete.verified_frames(dialogue, x, parser, support, config['boost'])


def public_simulation(update, source_names, old, guard, query_row):
    """Probe hypothetical reads using only the public lexical prior, never the paid truth."""
    names, prior = source_names
    top = np.argsort(-prior, kind='stable')[:2]
    blocks = [(float(prior[i]), update.alternatives(names[i])) for i in top]
    rows = [hypothesis.features for _, hypothesis in blocks if len(hypothesis.features)]
    pred = iter(old['decoder'].predict(np.concatenate(rows)) if rows else ())
    _, mechanism, original_threshold, _, _ = old['best']['setting']
    family, cost, margin = guard['winner']['setting']
    simulation = np.zeros(10)
    for weight, hypothesis in blocks:
        if not len(hypothesis.features):
            continue
        values = np.asarray([next(pred) for _ in hypothesis.features])
        allowed = np.ones(len(values), dtype=bool)
        if mechanism != 'both':
            allowed = hypothesis.features[:, int(mechanism == 'text')] == 0
        ranking = np.where(allowed, values, -np.inf)
        best = int(ranking.argmax())
        if ranking[best] <= original_threshold:
            continue
        gap = float(ranking[best]-max([original_threshold, *np.delete(ranking, best)]))
        x = np.r_[model_inputs(hypothesis.features[best:best+1])[0], query_row,
                   ranking[best], gap, np.log1p(allowed.sum())][None, :]
        estimators = guard['model']
        gain, harm = (estimators[0].predict(x)[0] if len(estimators) == 1 else tuple(m.predict(x)[0] for m in estimators))
        gain, harm = np.clip([gain, harm], 0., 1.)
        use = family != 'retain' and gain-cost*harm > margin
        changed = [a != b for a, b in zip(hypothesis.base.answer, hypothesis.alternatives[best].answer, strict=True)]
        simulation += weight*np.asarray([1., use, gain, harm, float(use)*(gain-harm), *changed])
    base = [float(prior[top].sum()), float(prior.max()), float(prior@prior)]
    return [*base, *simulation]


def collect(paths, stage, emit_clean=False, simulation=True):
    parser, old, prior, frozen = expanded.models(paths.artifact)
    lexical = joblib.load(paths.reader)['vectorizer']
    calibrator = joblib.load(paths.spans)
    correction = joblib.load(paths.prior)
    opened = joblib.load(paths.open_model)
    guard = joblib.load(paths.guard)
    if opened['integrity'] != expanded.integrity(paths) or guard['integrity']['inputs'] != acceptance.identity(paths):
        raise ValueError('The decoder and proposal artefacts must remain frozen')
    family, cost, threshold = guard['winner']['setting']
    for cohort, section, raw, frames in partitions(paths, stage, parser, frozen, lexical):
        public = {d['dialogue_id']: d for d in raw}
        decoder = frozen['configuration'][section]['decoder']
        metadata = section == 'metadata'
        for index, frame in enumerate(frames, 1):
            case = frame.case
            prefix = visible_prefix(public[case.dialogue], case.turn)
            spans = predict_spans(calibrator, prefix)
            hints = field_text_hints(prefix, case.fields, spans)
            features = query_features(frame, case.fields, spans, hints, metadata)
            controls = {m: case.fields.index(q) for m, q in other_queries(frame.rank).items()}
            old_scores = [complete.features(frame, q, parser, old, decoder, metadata) for q in case.fields]
            controls['frozen'] = frozen['select'].choose(old_scores, controls)
            inputs = np.column_stack((features, old_scores, frozen['select'].scores(old_scores)))
            # Construct all prediction covariates before evaluating any hidden outcome.
            updates = [OpenUpdate(StateCorrection(frame, q, parser, old, decoder, SUPPORT, metadata), correction, spans, hints)
                       for q in case.fields]
            extra = [public_simulation(update, case.priors[update.field], opened, guard, row)
                     for update, row in zip(updates, inputs, strict=True)] if simulation else [[] for _ in updates]
            outcomes = [list(expanded.outcomes(update)) for update in updates]
            t = expanded.Trial((case.dialogue, case.turn), section, case.fields, controls, inputs, outcomes,
                               case.reference, case.sources, cohort)
            issued = selective.envelope([t], opened, opened['decoder'])
            estimates = (selective.gate_predictions(issued, guard['model'])[0] if any(p is not None for q in issued[0] for p in q)
                         else issued[0])
            if family == 'retain':
                estimates = [[None for _ in q] for q in estimates]
            reads = tuple(selective.measure(t, i, issued[0], estimates, cost, threshold, emit_clean) for i in range(len(updates)))
            yield FieldReceipts(t.key, cohort, section, np.column_stack((inputs, extra)), controls, reads,
                                sum(x >= 0 for x in case.sources), case.reference, case.sources)
            if index % 200 == 0 or index == len(frames):
                print(stage, cohort, index, '/', len(frames), flush=True)


def primary_value(receipt):
    return np.asarray([read['exact'] for read in receipt.reads])


def aligned(receipt, anchor):
    rows = receipt.inputs
    return np.column_stack((relative_features(rows), rows-rows[anchor], np.broadcast_to(rows[anchor], rows.shape)))


def source_value(receipt):
    return np.asarray([read['source'] for read in receipt.reads])


def data_rows(rows, target='mi'):
    features, gain, costs = [], [], []
    for receipt in rows:
        anchor = receipt.controls[target]
        mask = np.arange(len(receipt.reads)) != anchor
        for x, delta in zip(aligned(receipt, anchor)[mask], (primary_value(receipt)-primary_value(receipt)[anchor])[mask], strict=True):
            features.append(x)
            gain.append(delta)
            costs.append((1. + 3.*abs(delta))/int(mask.sum()))
    return np.asarray(features), np.asarray(gain), np.asarray(costs)


def fit(rows, family):
    x, y, w = data_rows(rows)
    if family == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=20.)).fit(x, y, ridge__sample_weight=w)
    return HistGradientBoostingRegressor(max_iter=95, max_leaf_nodes=12, min_samples_leaf=55, learning_rate=.075,
                                         l2_regularization=1.5, random_state=616, early_stopping=False).fit(x, y, sample_weight=w)


def choice(receipt, scores, margin, scope):
    anchor = receipt.controls['mi']
    if scope == 'controls':
        options = sorted({receipt.controls[k] for k in CONTROL}-{anchor})
    else:
        options = [index for index in range(len(scores)) if index != anchor]
    if not options:
        return anchor
    best = max(options, key=lambda i: scores[i])
    return best if scores[best] > margin else anchor


def develop(train, validation):
    sections = np.asarray([r.section for r in validation])
    groups = [r.key[0].split(':', 1)[1] for r in validation]
    options = [(f, m, scope) for f, m, scope in product(FAMILIES, MARGINS, ('controls', 'all'))]
    recorded = np.zeros((len(options), len(validation), 4))
    for a, b in GroupKFold(n_splits=5).split(validation, groups=groups):
        rows = [*train, *(validation[i] for i in a)]
        models = {f: fit(rows, f) for f in FAMILIES}
        for j in b:
            t = validation[j]
            exact, source = primary_value(t), source_value(t)
            score = {m: f.predict(aligned(t, t.controls['mi'])) for m, f in models.items()}
            for k, (model, cutoff, scope) in enumerate(options):
                q = choice(t, score[model], cutoff, scope)
                recorded[k,j] = (exact[q]-exact[t.controls['mi']], exact[q]-exact[t.controls['frozen']],
                                 source[q]-source[t.controls['mi']], float(q != t.controls['mi']))
    results = []
    for setting, view in zip(options, recorded, strict=True):
        strata = {s: view[sections == s].mean(axis=0).tolist() for s in dict.fromkeys(sections)}
        results.append({'setting': setting, 'pooled': view.mean(axis=0).tolist(), 'strata': strata,
                        'worst_exact': min(min(item[:2]) for item in strata.values()),
                        'worst_source': min(item[2] for item in strata.values())})
    selected = max(results, key=lambda d: (d['worst_exact'] >= -1e-12, d['worst_source'] >= -1e-12,
                                           d['pooled'][0], d['worst_exact']))
    print('read value development', selected, flush=True)
    return {'setting': selected['setting'], 'learner': fit([*train, *validation], selected['setting'][0])}, selected, results


def group_summary(records):
    names = ('replan', *CONTROL, 'oracle')
    endpoints = sum(row['endpoints'] for row in records)
    return {'frames': len(records), 'dialogues': len({r['dialogue'] for r in records}), 'endpoints': endpoints,
            'exact': {m: float(np.mean([r['reads'][r['pick'][m]]['exact'] for r in records])) for m in names},
            'source': {m: float(sum(r['reads'][r['pick'][m]]['source'] for r in records)/endpoints) for m in names},
            'oracle_wins': sum(bool(r['reads'][r['pick']['oracle']]['exact'] > r['reads'][r['pick']['mi']]['exact']+1e-12)
                               for r in records)}


def confirm(stream, frozen):
    results = {}
    for receipt in stream:
        scores = primary_value(receipt)
        best = int(np.argmax(scores))
        choices = {m: receipt.controls[m] for m in CONTROL}
        if frozen is None:
            new = choices['mi']
        else:
            _, margin, scope = frozen['setting']
            new = choice(receipt, frozen['learner'].predict(aligned(receipt, choices['mi'])), margin, scope)
        results.setdefault(receipt.stratum, []).append({'dialogue': receipt.key[0], 'turn': receipt.key[1],
              'reads': receipt.reads, 'pick': {**choices, 'oracle': best, 'replan': new}, 'endpoints': receipt.endpoints,
              'reference': [sorted(v) for v in receipt.reference], 'source_targets': receipt.sources})
    strata = {k: group_summary(v) for k,v in results.items()}
    pooled = group_summary([r for rows in results.values() for r in rows])
    print('one-read comparison', strata, pooled, flush=True)
    return {'strata': strata, 'pooled': pooled, 'records': results}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('train', 'develop', 'confirm', 'oracle'))
    for name in ('data', 'past', 'weights', 'features', 'cache', 'reader', 'artifact', 'prior', 'spans', 'open_model', 'guard', 'train', 'model', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), dest=name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists() or (args.stage == 'develop' and args.model.exists()) or (args.stage == 'train' and args.train.exists()):
        cli.error('Use a new output path')
    identity = freeze_identity(args)
    if args.stage == 'train':
        train = list(collect(args, 'train'))
        joblib.dump(train, args.train)
        atomic_json(args.output, {'frames': len(train), 'dialogues': len({t.key[0] for t in train}), 'train': sha(args.train), **identity})
    elif args.stage == 'develop':
        training = joblib.load(args.train)
        fit_, winner, alternatives = develop(training, list(collect(args, 'val')))
        joblib.dump({**fit_, 'integrity': identity, 'train': sha(args.train)}, args.model)
        atomic_json(args.output, {'selected': winner, 'alternatives': alternatives, 'model': sha(args.model), **identity})
    else:
        fitted = joblib.load(args.model) if args.stage == 'confirm' else None
        if fitted is not None and fitted['integrity'] != identity:
            raise ValueError('The main read policy is no longer frozen')
        atomic_json(args.output, {**confirm(collect(args, 'test', emit_clean=True, simulation=fitted is not None), fitted), **identity})
