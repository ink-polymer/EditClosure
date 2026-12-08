"""Cross-fit and test a source-preserving, whole-state correction after one read."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_complete as complete
from .benchmark_edit_closure_copy_rank import RATE, other_queries
from .benchmark_edit_closure_lineage import SUPPORT, attach_read, trace
from .benchmark_edit_closure_source_verifier import make_frames
from .edit_closure_crosswoz import load
from .edit_closure_open_replan import opening
from .edit_closure_state_correction import StateCorrection
from .results.edit_closure_source_verifier_20261124.route_recovery import masked_development


POLICIES = ('ec2', 'mi', 'analytic')
MARGINS = (.005, .02, .05, .1, .2)


@dataclass(frozen=True)
class Example:
    chance: float
    success: float
    delta: np.ndarray
    matrix: np.ndarray


def class_success(world, field, reference, responses, clean_value, alphabet_size):
    """Exact mass in one response class, which may include the clean observation."""
    chance = RATE*len(responses)/alphabet_size + (1.-RATE)*int(clean_value is not None)
    if opening(world) is None:
        return chance*int(all(v in r for v, r in zip(world.answer, reference, strict=True)))
    applicable = [target for atom, current, target in zip(world.plan, world.answer, reference, strict=True)
                  if atom == field]
    if not applicable or any(atom != field and current not in target
                             for atom, current, target in zip(world.plan, world.answer, reference, strict=True)):
        return 0.
    possible = set.intersection(*(set(target) for target in applicable))
    return RATE*len(possible.intersection(responses))/alphabet_size + (1.-RATE)*int(clean_value in possible)


def query_examples(correction):
    frame, read = correction.frame, correction.read
    case = frame.case
    paid = case.hidden[read.key]
    paid_group = correction.response_class(paid)
    classes = correction.classes.copy()
    classes.setdefault(paid_group, [])
    options = []
    for key, names in classes.items():
        clean = paid if key == paid_group else None
        chance = RATE*len(names)/len(read.names) + (1.-RATE)*int(clean is not None)
        response = names[0] if names else clean
        stage = correction.options(response)
        base, *others = [class_success(case.worlds[i], read.key, case.reference, names, clean, len(read.names))
                         for i in (stage.before, *stage.alternatives)]
        options.append(Example(chance, base, (np.asarray(others)-base)/chance, stage.matrix))
    if not np.isclose(sum(row.chance for row in options), 1.):
        raise ValueError('Response classes do not partition the observation distribution')
    return options


def inputs(data, weights, cache, reader, parser, old, prior, frozen):
    routes = parser['routes']
    vectorizer = joblib.load(reader)['vectorizer']
    dialogues, x, manifest, _, _ = load(data, cache/'embeddings', 'val', vectorizer, parser['weight_sha'],
                                        routes['vocab'], routes['places'])
    if manifest != parser['dev']:
        raise ValueError('Unrecognized validation inputs')
    regular = make_frames(dialogues, x, parser)
    oof = complete.development_verifiers(regular, parser, old, prior)
    raw, acts, cues, _, origins = masked_development(data)
    aliases, features, _ = complete.projection(raw, acts, vectorizer, weights, cache/'alias-development', parser, cues)
    support = complete.route_support(raw, origins)
    alias_config = frozen['configuration']['metadata']
    metadata = complete.verified_frames(aliases, features, parser, support, alias_config['boost'])
    for section, frames in (('ordinary', regular), ('metadata', metadata)):
        config = frozen['configuration'][section]['decoder']
        for i, frame in enumerate(frames, 1):
            decoder = complete.calibration_decoder(frame, config, oof)
            fields = frame.case.fields
            choices = other_queries(frame.rank)
            rows = [query_examples(StateCorrection(frame, q, parser, old, decoder, SUPPORT, section == 'metadata'))
                    for q in fields]
            yield frame.case.dialogue.split(':', 1)[1], section, {m: fields.index(choices[m]) for m in POLICIES}, rows
            if i % 40 == 0 or i == len(frames):
                print('development cases', section, i, '/', len(frames), flush=True)


def predictors():
    return {'ridge': make_pipeline(StandardScaler(), Ridge(alpha=10.)),
            'ridge_regularized': make_pipeline(StandardScaler(), Ridge(alpha=85.)),
            'trees': ExtraTreesRegressor(n_estimators=96, min_samples_leaf=22, max_depth=8,
                                         max_features=.8, random_state=3321, n_jobs=1)}


def training_data(examples, indices):
    features, target, weights = [], [], []
    for i in indices:
        queries = examples[i][3]
        for query in queries:
            for row in query:
                if len(row.delta):
                    features.extend(row.matrix)
                    target.extend(row.delta)
                    weights.extend([row.chance/(len(queries)*len(row.delta))]*len(row.delta))
    y = np.asarray(target)
    if len(y) == 0 or not np.any(y > 0):
        raise ValueError('No corrective states in the development partition')
    return np.asarray(features), y, np.asarray(weights)


def fit(model, x, y, weights):
    if hasattr(model, 'named_steps'):
        model.fit(x, y, ridge__sample_weight=weights)
    else:
        model.fit(x, y, sample_weight=weights)
    return model


def predictions(model, query):
    active = [row.matrix for row in query if len(row.delta)]
    if not active:
        return np.zeros(len(MARGINS))
    scores = model.predict(np.concatenate(active))
    delta = np.zeros(len(MARGINS))
    offset = 0
    for row in query:
        if len(row.delta):
            block = scores[offset:offset+len(row.delta)]
            best = int(np.argmax(block))
            delta += (block[best] > np.asarray(MARGINS))*row.delta[best]*row.chance
            offset += len(block)
    return delta


def calibrate(examples):
    groups, sections, controls, queries = zip(*examples, strict=True)
    names = tuple(predictors())
    gains = np.zeros((len(names), len(MARGINS), len(POLICIES), len(examples)))
    folds = []
    for train, val in GroupKFold(n_splits=5).split(examples, groups=groups):
        x, y, w = training_data(examples, train)
        folds.append({'training_dialogues': len({groups[i] for i in train}),
                      'validation_dialogues': len({groups[i] for i in val}), 'rows': len(y)})
        for k, model in enumerate(predictors().values()):
            fit(model, x, y, w)
            for i in val:
                delta = {q: predictions(model, queries[i][q]) for q in set(controls[i].values())}
                for j, m in enumerate(POLICIES):
                    gains[k, :, j, i] = delta[controls[i][m]]
        print('fitted development fold', folds[-1], flush=True)
    audit = []
    for k, name in enumerate(names):
        for j, margin in enumerate(MARGINS):
            cells = {section: {m: float(gains[k, j, i, [s == section for s in sections]].mean()) for i, m in enumerate(POLICIES)}
                     for section in dict.fromkeys(sections)}
            values = [v for block in cells.values() for v in block.values()]
            audit.append({'learner': name, 'margin': margin, 'delta': cells, 'worst': min(values),
                          'average': float(np.mean(values))})
    winner = max(audit, key=lambda item: (item['worst'] >= -1e-12, item['average'], item['worst']))
    x, y, w = training_data(examples, range(len(examples)))
    print('development selection', winner, flush=True)
    print('development alternatives', {'instances': len(y), 'positive': int((y > 0).sum()),
                                       'negative': int((y < 0).sum()), 'frames': len(examples)}, flush=True)
    return fit(predictors()[winner['learner']], x, y, w), winner, audit, folds


def models(artifact):
    return tuple(joblib.load(artifact/f'{name}.joblib') for name in ('parser', 'old', 'verifier', 'frozen'))


def agreement(paths):
    integrity = trace(paths.artifact, paths.reader)
    for file in ('benchmark_edit_closure_state_correction.py', 'edit_closure_state_correction.py'):
        integrity['implementation'][file] = sha(Path(__file__).with_name(file))
    return integrity


def develop(paths):
    parsed = models(paths.artifact)
    examples = list(inputs(paths.data, paths.weights, paths.cache, paths.reader, *parsed))
    learner, winner, audit, folds = calibrate(examples)
    provenance = agreement(paths)
    joblib.dump({'learner': learner, 'selection': winner, 'integrity': provenance}, paths.model)
    atomic_json(paths.output, {'selection': winner, 'alternatives': audit, 'folds': folds,
                              'frames': len(examples), 'model_sha': sha(paths.model), **provenance})


def confirm(paths):
    fitted = joblib.load(paths.model)
    identity = agreement(paths)
    settings = json.loads(paths.development.read_bytes())
    if fitted['integrity'] != identity or settings['model_sha'] != sha(paths.model):
        raise ValueError('Confirmation requires the unchanged frozen correction')
    parser, old, prior, frozen = models(paths.artifact)
    vectorizer = joblib.load(paths.reader)['vectorizer']
    results, records = {}, {}
    for name in complete.TESTS:
        raw, acts, cues, support, provenance = complete.cohort(paths.data, paths.past, name, parser)
        dialogues, x, digest = complete.projection(raw, acts, vectorizer, paths.weights, paths.cache/name, parser, cues)
        section = 'metadata' if cues is not None else 'ordinary'
        config = frozen['configuration'][section]
        frames = complete.verified_frames(dialogues, x, parser, support, config['boost'])
        basis = complete.verified_frames(dialogues, x, parser, support, 8. if cues is not None else 0.)
        corrected, original = [], []
        for frame, unchanged in zip(frames, basis, strict=True):
            if (frame.case.dialogue, frame.case.turn) != (unchanged.case.dialogue, unchanged.case.turn):
                raise ValueError('Paired policies disagree on their input')
            row = complete.compare_records(frame, unchanged, parser, old, prior, frozen, section)
            replacement = {**row, **{key: row[key].copy() for key in ('selected', 'expected', 'source', 'repaired_source',
                                                                      'source_and_state', 'changed', 'sampled', 'clean')}}
            decoded = {}
            for method in ('replan', 'ec2', 'mi', 'analytic', 'independent'):
                field = row['selected'][method]
                local = method == 'independent'
                if (field, local) not in decoded:
                    decide = StateCorrection(frame, field, parser, old, config['decoder'], SUPPORT, cues is not None, local)
                    decoded[field, local] = decide.replay_correction(fitted['learner'], fitted['selection']['margin'])
                attach_read(replacement, method, decoded[field, local])
            corrected.append(replacement)
            original.append(row)
        complete.certify(corrected)
        results[name] = {'text_sha': digest, 'provenance': provenance,
                         'before': {str(r): complete.comparison([original], r) for r in complete.RATES},
                         'after': {str(r): complete.comparison([corrected], r) for r in complete.RATES},
                         'sources': complete.source_scores(corrected)}
        records[name] = {'before': original, 'after': corrected}
        print(name, results[name]['after'][str(RATE)]['accuracy'], results[name]['sources'], flush=True)
    pooled = {label: {str(r): complete.comparison([v[label] for v in records.values()], r) for r in complete.RATES}
              for label in ('before', 'after')}
    print('pooled', pooled['after'][str(RATE)], flush=True)
    atomic_json(paths.output, {'model_sha': settings['model_sha'], **identity, 'strata': results,
                               'pooled': pooled, 'records': records})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('develop', 'confirm'))
    for name in ('data', 'weights', 'cache', 'reader', 'artifact', 'model', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--past', type=Path)
    cli.add_argument('--development', type=Path)
    args = cli.parse_args()
    if args.output.exists() or (args.stage == 'develop' and args.model.exists()):
        cli.error('Use previously unused output paths')
    if args.stage == 'develop':
        develop(args)
    else:
        if args.past is None or args.development is None:
            cli.error('Confirmation needs the pinned prior archive and the frozen development record')
        confirm(args)
