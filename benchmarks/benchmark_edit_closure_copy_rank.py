"""Train and measure response-grounded ranking with one reported field per frame."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from .benchmark_edit_closure_replan import make_cases, source_signature, summarize
from .edit_closure_copy_rank import UtilityModel, fit_reranker, frame_view, query_features, rank_after_read, read_view, witness_text
from .edit_closure_crosswoz import load
from .edit_closure_entities import canonical
from .edit_closure_entity_belief import valid
from .edit_closure_multiwoz import actual_draw
from .edit_closure_noisy_dialogue import SEEDS
from .edit_closure_open_replan import materialize, opening, with_open_fields


RATE = .25
BLENDS = (.35, .7, 1.25, 2.)
ACQUIRE_PENALTIES = (.3, 2., 10.)
SWITCH = (.0, .025, .06)


def views(dialogues, text, fitted, overlay=None):
    candidates = make_cases(dialogues, text, fitted['routes'], fitted['parsers'], overlay)
    prefixes = {(d.key, p.timestamp): p for d in dialogues for p in d.prefixes}
    for case in candidates:
        yield frame_view(with_open_fields(case, fitted['open_strength']), prefixes[case.dialogue, case.turn], fitted, RATE)


def input_frames(data, cache, reader, frozen, split):
    fitted = joblib.load(frozen)
    vectorizer = joblib.load(reader)['vectorizer']
    routes = fitted['routes']
    d, x, manifest, _, _ = load(data, cache, split, vectorizer, fitted['weight_sha'], routes['vocab'], routes['places'])
    if manifest != fitted['train' if split == 'train' else 'dev']:
        raise ValueError('The ranker requires the original frozen prefixes')
    return fitted, list(views(d, x, fitted))


def fit(data, cache, reader, frozen, output):
    original, training = input_frames(data, cache, reader, frozen, 'train')
    ranker, pairs = fit_reranker(training, original['trust'], RATE)
    print(len(training), 'training frames,', pairs, 'weighted plan comparisons', flush=True)
    if output.exists():
        raise FileExistsError(output)
    joblib.dump({'ranker': ranker, 'pairs': pairs, 'initializer_sha': sha(frozen), 'reader_sha': sha(reader)}, output)


@dataclass(frozen=True)
class QueryReplay:
    exact: float
    sources: float
    source_repairs: float
    joint_repairs: float
    changed: float
    sampled: list
    clean: dict


def replay_query(frame, q, trust, reranker, blend, local=False, fixed=False, source_penalty=0.):
    case = frame.case
    read = read_view(frame, q, RATE, trust)
    before = case.worlds[frame.start]
    source_before = source_signature(before)
    labels = np.asarray(case.sources)
    valid_source = labels >= 0
    missing = valid_source & (labels != source_before)
    if q[1] >= case.turn:
        raise ValueError('Physical read violates the prefix window')
    paid = case.hidden[q]
    values = (*read.names, paid)
    raw_index = read.names.index(paid) if paid in read.names else len(read.names)
    user, system = ' '+canonical(frame.turn.user)+' ', ' '+canonical(frame.turn.system)+' '
    decoded, scores = {}, []
    for value in values:
        evidence = witness_text(user, system, value)
        matches = tuple(value == name for name in before.answer) if local else ()
        key = (read.buckets.get(value, read.buckets[None]), value in frame.allowed_names[q], evidence, matches)
        if key not in decoded:
            decoded[key] = rank_after_read(frame, read, value, reranker, blend, local, evidence, fixed, source_penalty)
        world = case.worlds[decoded[key]]
        answer = materialize(world, q, value)
        route = source_signature(world)
        aligned = (route == labels) & valid_source
        exact = valid(answer, case.reference)
        repaired = int((aligned & missing).sum())
        scores.append((exact, int(aligned.sum()), repaired, bool(repaired and exact), route != source_before))
    clean_value = values[raw_index]
    clean_evidence = witness_text(user, system, clean_value)
    matches = tuple(clean_value == name for name in before.answer) if local else ()
    kind = read.buckets.get(clean_value, read.buckets[None]), clean_value in frame.allowed_names[q], clean_evidence, matches
    plan = case.worlds[decoded[kind]]
    clean = {'field': q, 'paid_value': clean_value, 'plan': plan.plan,
             'answer': materialize(plan, q, clean_value), 'sources': source_signature(plan),
             'correct': scores[raw_index][0], 'grounded_paid_name': opening(plan) is not None}
    raw = np.asarray(scores)
    trials = [actual_draw(case.dialogue, q, raw_index, len(read.names), RATE, seed) for seed in SEEDS]
    totals = (1.-RATE)*raw[raw_index]+RATE*raw[:-1].mean(axis=0)
    return QueryReplay(*totals.tolist(), raw[trials, 0].astype(int).tolist(), clean)


def other_queries(frame):
    return {m: max(frame.case.fields, key=lambda q: round(frame.previous[q].scores[i], 14))
            for i, m in enumerate(('analytic', 'ec2', 'local_analytic', 'mi'))}


def fit_utility(features, measured, indices):
    x = np.concatenate([features[i]-features[i].mean(axis=0) for i in indices])
    y = np.concatenate([measured[i]-measured[i].mean() for i in indices])
    scale = np.maximum(x.std(axis=0), 1e-5)
    return x/scale, y, scale


def pick_query(row, utility, baseline, margin):
    values = utility.score(row)
    best = int(values.argmax())
    if values[best]-values[baseline] <= margin:
        return baseline
    return best


def choose_model(frames, features, scores, control):
    groups = [frame.case.dialogue for frame in frames]
    folds = list(GroupKFold(n_splits=5).split(features, groups=groups))
    results = {f'{l2}/{margin}': [] for l2 in ACQUIRE_PENALTIES for margin in SWITCH}
    for training, validation in folds:
        x, y, scale = fit_utility(features, scores, training)
        for penalty in ACQUIRE_PENALTIES:
            learned = UtilityModel(scale, Ridge(alpha=penalty, fit_intercept=False).fit(x, y).coef_)
            for margin in SWITCH:
                results[f'{penalty}/{margin}'].extend(float(scores[i][pick_query(features[i], learned, control[i], margin)])
                                                        for i in validation)
    points = {k: float(np.mean(v)) for k, v in results.items()}
    best = max(points, key=points.get)
    l2, gap = map(float, best.split('/'))
    x, y, scale = fit_utility(features, scores, range(len(frames)))
    final = UtilityModel(scale, Ridge(alpha=l2, fit_intercept=False).fit(x, y).coef_)
    return final, gap, points


def develop(data, cache, reader, frozen, ranker_file, output, report):
    original, frames = input_frames(data, cache, reader, frozen, 'val')
    learned = joblib.load(ranker_file)
    if learned['initializer_sha'] != sha(frozen) or learned['reader_sha'] != sha(reader):
        raise ValueError('Ranker was fitted against a different frozen parser')
    ranker = learned['ranker']
    ranked, scores = {}, {}
    for blend in BLENDS:
        rows = [replay_query(f, other_queries(f)['ec2'], original['trust'], ranker, blend) for f in frames]
        results = {'ec2_accuracy': float(np.mean([q.exact for q in rows])),
                   'source_repairs': sum(q.source_repairs for q in rows), 'joint_repairs': sum(q.joint_repairs for q in rows)}
        ranked[blend] = results
        print('dev shared decoder', blend, results, flush=True)
    selected = max(ranked, key=lambda b: ranked[b]['ec2_accuracy'])
    features, target, local_scores, controls, locals_ = [], [], [], [], []
    for f in frames:
        opts = other_queries(f)
        fields = f.case.fields
        features.append(np.asarray([query_features(f, q, ranker, selected, original['trust']) for q in fields]))
        controls.append(fields.index(opts['ec2']))
        locals_.append(fields.index(opts['local_analytic']))
        target.append(np.asarray([replay_query(f, q, original['trust'], ranker, selected).exact for q in fields]))
        local_scores.append(np.asarray([replay_query(f, q, original['trust'], ranker, selected, local=True).exact for q in fields]))
    ec2 = float(np.mean([s[i] for s, i in zip(target, controls, strict=True)]))
    local_old = float(np.mean([s[i] for s, i in zip(local_scores, locals_, strict=True)]))
    base = [x[:, :-5] for x in features]
    simple = choose_model(frames, base, target, controls)
    augmented = choose_model(frames, features, target, controls)
    forecast = max(augmented[-1].values()) > max(simple[-1].values())
    acquisition, margin, cv = augmented if forecast else simple
    local, local_margin, local_cv = choose_model(frames, features if forecast else base, local_scores, locals_)
    print('validation cross-fitted utility', cv, 'shared EC2', ec2, 'raw independent', local_old, flush=True)
    if output.exists() or report.exists():
        raise FileExistsError('Use new artifact paths for the frozen configuration')
    traces = {'ranker_sha': sha(ranker_file), 'reader_sha': sha(reader), 'initializer_sha': sha(frozen),
              'inputs': {f: sha(Path(__file__).with_name(f)) for f in ('edit_closure_copy_rank.py',
                                                                     'benchmark_edit_closure_copy_rank.py',
                                                                     'edit_closure_copy_challenge.py')}}
    joblib.dump({'ranker': ranker, 'blend': selected, 'utility': acquisition, 'margin': margin, 'forecast': forecast,
                 'local': local, 'local_margin': local_margin, **traces}, output)
    atomic_json(report, {'shared_decoder': ranked, 'blend': selected, 'cv': cv, 'local_cv': local_cv,
                         'ec2': ec2, 'local_analytic': local_old, 'margin': margin, 'local_margin': local_margin,
                         'base_cv': simple[-1], 'augmented_cv': augmented[-1], 'forecast': forecast,
                         'frames': len(frames), 'bundle_sha': sha(output), **traces})


if __name__ == '__main__':
    argp = argparse.ArgumentParser(description=__doc__)
    argp.add_argument('stage', nargs='?', choices=('fit', 'develop'), default='fit')
    for flag in ('data', 'cache', 'reader', 'frozen', 'output'):
        argp.add_argument('--'+flag, type=Path, required=True)
    argp.add_argument('--ranker', type=Path)
    argp.add_argument('--report', type=Path)
    args = argp.parse_args()
    if args.stage == 'fit':
        fit(args.data, args.cache, args.reader, args.frozen, args.output)
    else:
        if args.ranker is None or args.report is None:
            argp.error('development requires the trained ranker and a new report path')
        develop(args.data, args.cache, args.reader, args.frozen, args.ranker, args.output, args.report)
