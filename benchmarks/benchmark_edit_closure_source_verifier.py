"""Fit and evaluate selective source correction within the one-read budget."""

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from .benchmark_edit_closure_copy_rank import RATE, QueryReplay, choose_model, other_queries, replay_query, views
from .benchmark_edit_closure_replan import source_signature
from .edit_closure_copy_rank import query_features, read_view
from .edit_closure_crosswoz import load
from .edit_closure_entity_belief import valid
from .edit_closure_multiwoz import actual_draw
from .edit_closure_noisy_dialogue import SEEDS
from .edit_closure_open_replan import materialize, opening
from .edit_closure_source_verifier import VerifyFrame, candidates, fit_verifier, public_history, verified_choice


GATES = tuple((s, g) for s in (-.02, .0, .08) for g in (0., .025, .075, .15))


def make_frames(dialogues, features, parser, overlay=None):
    history = {(d.key, p.timestamp): public_history(d.prefixes[max(0, i-6):i+1])
               for d in dialogues for i, p in enumerate(d.prefixes)}
    return [VerifyFrame(frame, history[frame.case.dialogue, frame.case.turn]) for frame in views(dialogues, features, parser, overlay)]


def data_frames(root, cache, reader, parser, split):
    routes = parser['routes']
    dialogues, features, manifest, _, _ = load(root, cache, split, joblib.load(reader)['vectorizer'],
                                                parser['weight_sha'], routes['vocab'], routes['places'])
    if manifest != parser['train' if split == 'train' else 'dev']:
        raise ValueError('The verifier needs the original fitting and validation prefixes')
    return make_frames(dialogues, features, parser)


def fit(root, cache, reader, parser_path, old_path, output, summary):
    parser, old = joblib.load(parser_path), joblib.load(old_path)
    if old['reader_sha'] != sha(reader) or old['initializer_sha'] != sha(parser_path):
        raise ValueError('The plan scores and source verifier require the same parser')
    frames = data_frames(root, cache, reader, parser, 'train')
    model, counts = fit_verifier(frames, old, parser['trust'], RATE)
    provenance = {'parser_sha': sha(parser_path), 'prior_policy_sha': sha(old_path), 'reader_sha': sha(reader)}
    if output.exists():
        raise FileExistsError(output)
    joblib.dump({'model': model, **provenance}, output)
    atomic_json(summary, {'frames': len(frames), **counts, 'bundle_sha': sha(output), **provenance})
    print('trained source verifier', len(frames), counts, flush=True)


def response_key(frame, read, value, known_values):
    named = value in known_values or any(' '+value+' ' in user or ' '+value+' ' in system
                                         for _, user, system, _ in frame.history)
    return read.buckets.get(value, read.buckets[None]), value if named else None


def names_compatible(left, right):
    return bool(left and right and (' '+left+' ' in ' '+right+' ' or ' '+right+' ' in ' '+left+' '))


def protects_literal(frame, field, value, proposal):
    case = frame.case
    position = proposal.role+3
    literal = case.worlds[frame.rank.start].plan[position]
    if not isinstance(literal, str) or not literal:
        return True
    target = materialize(case.worlds[proposal.index], field, value)[position]
    return names_compatible(literal, target)


def replays(frame, field, parser, old, model, gates, local=False, fixed=False, protect_route=False):
    case = frame.case
    if field[1] >= case.turn:
        raise ValueError('The observed field must precede the evaluated prefix')
    rank = frame.rank
    source_before = source_signature(case.worlds[rank.start])
    source = np.asarray(case.sources)
    known = source >= 0
    wrong = known & (source_before != source)
    read = read_view(rank, field, RATE, parser['trust'])
    paid = case.hidden[field]
    names = (*read.names, paid)
    clean = read.names.index(paid) if paid in read.names else len(read.names)
    vocabulary = {v for w in case.worlds for v in w.answer if isinstance(v, str)}
    literals = tuple(v for v in case.worlds[rank.start].plan[3:] if isinstance(v, str) and v) if protect_route else ()
    decisions = {}
    draw_scores = np.empty((len(gates), len(names), 5))
    clean_views = []
    for pos, value in enumerate(names):
        key = response_key(frame, read, value, vocabulary)
        if literals:
            key = (*key, *(names_compatible(v, value) for v in literals))
        if key not in decisions:
            base, options = candidates(frame, read, value, old, local=local, fixed=fixed)
            if protect_route:
                options = [option for option in options if protects_literal(frame, field, value, option)]
            decisions[key] = [base if gate is None else verified_choice(base, options, model, *gate) for gate in gates]
        for j, index in enumerate(decisions[key]):
            world = case.worlds[index]
            answer = materialize(world, field, value)
            chosen = source_signature(world)
            exact = valid(answer, case.reference)
            correct = known & (chosen == source)
            repaired = (correct & wrong).sum()
            draw_scores[j, pos] = exact, correct.sum(), repaired, int(exact and repaired > 0), chosen != source_before
            if pos == clean:
                clean_views.append({'field': field, 'paid_value': value, 'plan': world.plan, 'answer': answer,
                                    'sources': chosen, 'correct': bool(exact), 'grounded_paid_name': opening(world) == field})
    trials = [actual_draw(case.dialogue, field, clean, len(read.names), RATE, seed) for seed in SEEDS]
    averaged = (1.-RATE)*draw_scores[:, clean]+RATE*draw_scores[:, :-1].mean(axis=1)
    return [QueryReplay(*avg.tolist(), draw_scores[i, trials, 0].astype(int).tolist(), view)
            for i, (avg, view) in enumerate(zip(averaged, clean_views, strict=True))]


def verifier_forecast(frame, field, parser, old, model, gate, protect_route=False):
    read = read_view(frame.rank, field, RATE, parser['trust'])
    representative = {read.buckets[None]: ''}
    for value in read.names:
        representative.setdefault(read.buckets[value], value)
    probs = read.emission@frame.rank.prior
    changes, corrected, state = 0., 0., 0.
    for k, value in representative.items():
        base, alternatives = candidates(frame, read, value, old)
        if protect_route:
            alternatives = [option for option in alternatives if protects_literal(frame, field, value, option)]
        choice = verified_choice(base, alternatives, model, *gate)
        selected = next((p for p in alternatives if p.index == choice), None)
        if selected is not None:
            exact, source = model.gains(selected.features)
            changes += probs[k]
            corrected += probs[k]*source
            state += probs[k]*exact
    return changes, corrected, state


def acquisition_features(frame, field, parser, old, model, gate, protect_route=False):
    return [*query_features(frame.rank, field, old['ranker'], old['blend'], parser['trust']),
            *verifier_forecast(frame, field, parser, old, model, gate, protect_route)]


def development(root, cache, reader, parser_path, old_path, verifier_path, bundle, report):
    parser, old, fitted = joblib.load(parser_path), joblib.load(old_path), joblib.load(verifier_path)
    provenance = {'parser_sha': sha(parser_path), 'prior_policy_sha': sha(old_path), 'reader_sha': sha(reader)}
    if any(fitted[k] != v for k, v in provenance.items()):
        raise ValueError('Mismatched training and validation paths')
    frames = data_frames(root, cache, reader, parser, 'val')
    # The first-stage parser is already fitted on train. A verifier trained on its
    # training residuals may see no correctable errors, so use held-out predictions.
    groups = [frame.case.dialogue for frame in frames]
    models = [None]*len(frames)
    folds = []
    for train, validation in GroupKFold(n_splits=5).split(frames, groups=groups):
        fold_model, counts = fit_verifier([frames[i] for i in train], old, parser['trust'], RATE)
        for i in validation:
            models[i] = fold_model
        folds.append({'training_dialogues': len(set(groups[i] for i in train)),
                      'validation_dialogues': len(set(groups[i] for i in validation)), **counts})
        print('out-of-fold source training', folds[-1], flush=True)
    controls = [other_queries(f.rank)['ec2'] for f in frames]
    options = (None, *GATES)
    measured = [replays(f, q, parser, old, m, options) for f, q, m in zip(frames, controls, models, strict=True)]
    protected = [replay_query(f.rank, q, parser['trust'], old['ranker'], old['blend'], source_penalty=6.)
                 for f, q in zip(frames, controls, strict=True)]
    baseline = summarize_replays(protected)
    before = sum(s >= 0 and s == p for f in frames
                 for s, p in zip(f.case.sources, source_signature(f.case.worlds[f.rank.start]), strict=True))
    experiments = []
    for i, gate in enumerate(options):
        measurement = {'gate': gate, **summarize_replays([r[i] for r in measured])}
        print('validation verifier', measurement, flush=True)
        experiments.append(measurement)
    approved = [r for r in experiments[1:] if r['sources'] >= before-1e-10 and r['exact'] >= baseline['exact']-1e-12
                and r['source_repairs'] >= 1.-1e-10]
    best = max(approved, key=lambda r: (r['exact'], r['joint_repairs'], r['sources']), default=None)
    trace = {'before': before, 'frames': len(frames), 'prior_guard': baseline, 'experiments': experiments,
             'selected': best, 'folds': folds, 'pilot_verifier_sha': sha(verifier_path), **provenance}
    if best is not None:
        gate = best['gate']
        features, joint, local, annotated, annotated_local = [], [], [], [], []
        for f, q, m in zip(frames, controls, models, strict=True):
            fields = f.case.fields
            features.append(np.array([acquisition_features(f, a, parser, old, m, gate) for a in fields]))
            joint.append(np.array([replays(f, a, parser, old, m, [gate])[0].exact for a in fields]))
            local.append(np.array([replays(f, a, parser, old, m, [gate], local=True)[0].exact for a in fields]))
            annotated.append(fields.index(q))
            annotated_local.append(fields.index(other_queries(f.rank)['local_analytic']))
        policy, margin, cv = choose_model([f.rank for f in frames], features, joint, annotated)
        local_policy, local_margin, local_cv = choose_model([f.rank for f in frames], features, local, annotated_local)
        model, counts = fit_verifier(frames, old, parser['trust'], RATE)
        configuration = {'gate': gate, 'model': model, 'utility': policy, 'margin': margin, 'local': local_policy,
                         'local_margin': local_margin}
        trace.update({'acquisition_cv': cv, 'independent_cv': local_cv, 'fitted_pairs': counts})
    else:
        configuration = {'gate': None, 'source_penalty': 6.}
    if bundle.exists() or report.exists():
        raise FileExistsError('New validation artifacts require unused paths')
    joblib.dump({**configuration, **provenance}, bundle)
    trace['bundle_sha'] = sha(bundle)
    atomic_json(report, trace)


def summarize_replays(rows):
    return {'exact': float(np.mean([r.exact for r in rows])), 'sources': sum(r.sources for r in rows),
            'source_repairs': sum(r.source_repairs for r in rows), 'joint_repairs': sum(r.joint_repairs for r in rows)}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', nargs='?', choices=('fit', 'develop'), default='fit')
    fields = ('root', 'cache', 'reader', 'parser', 'old', 'output', 'summary')
    for key in fields:
        cli.add_argument('--'+key, type=Path, required=True)
    cli.add_argument('--verifier', type=Path)
    args = cli.parse_args()
    items = tuple(getattr(args, field) for field in fields)
    if args.stage == 'fit':
        fit(*items)
    else:
        if args.verifier is None:
            cli.error('Development requires the fitted verifier')
        development(*items[:5], args.verifier, *items[5:])
