"""Fit the English one-read selector on the original training dialogues only."""

from argparse import ArgumentParser
from pathlib import Path

import joblib
import numpy as np

from benchmarks.replays import artifact_path
from benchmarks import edit_closure_candidate_read_value as acquisition
from benchmarks import edit_closure_read_stability as stability
from benchmarks.edit_closure_crosswoz import ARCHIVES
from benchmarks.edit_closure_holdout_intake import read
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_read_stability as public
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_read_stability_fit as fit
from benchmarks.replays.edit_closure_blind_intake_20261126 import english_read_value as replay
from experiments.io import atomic_json, sha


BASE = replay.previous.BASE
HERE = artifact_path(__file__).parent
JOIN = replay.JOIN
FIT_FRAMES = 1834


def collect_frame(frame, prefix, saved, models):
    masked = public.public_plan.public_frame(frame)
    case = masked.case
    key, fields = (case.dialogue, case.turn), case.fields
    parser, old, _, frozen, _, span_model, *_ = models.fitted
    section = 'ordinary'
    decoder = frozen['configuration'][section]['decoder']
    spans = JOIN.predict_spans(span_model, prefix)
    hints = JOIN.field_text_hints(prefix, fields, spans)
    typed = JOIN.score(*models.route[:2], prefix)
    prior = [replay.previous.trippy.complete.features(masked, q, parser, old, decoder, False) for q in fields]
    votes = {m: fields.index(q) for m, q in JOIN.other_queries(masked.rank).items()}
    paid = frozen['select'].choose(prior, votes)
    selected = {**{m: votes[m] for m in ('ec2', 'mi', 'analytic')}, 'frozen': paid}
    if fields != saved['fields'] or any(q[1] >= key[1] for q in fields):
        raise ValueError(f'The frozen training address menu changed at {key}')
    if any(i != saved['controls'][m] for m, i in selected.items()):
        raise ValueError(f'The frozen training anchor choices changed at {key}')
    inputs = np.column_stack((JOIN.query_features(masked, fields, spans, hints, False), prior, frozen['select'].scores(prior)))
    names = public.proposals(prefix, fields, (), models)
    simulations, laws, proxies = [], [], []
    for i, (q, nomination) in enumerate(zip(fields, names, strict=True)):
        alphabet, lexical = case.priors[q]
        seed = nomination if nomination is not None else alphabet[int(lexical.argmax())]
        simulated = replay.add_label(masked, q, seed)
        observation, predictions = replay.table(simulated, key, prefix, (), i, inputs, spans, hints, typed, section, models)
        if observation.names != tuple(alphabet):
            raise ValueError(f'The training response alphabet changed at {key}/{q}')
        uniform = {v: predictions[v] for v in alphabet}
        proxies.append(acquisition.forecast(masked.rank, observation, lexical, uniform))
        laws.append(stability.response_laws(predictions, alphabet, lexical, nominated=nomination))
        simulations.append((uniform, predictions))
    witnessed = [name is not None for name in names]
    robust = stability.features(laws, fields, paid, witnessed)

    # The log values and terminal resolution are first consulted for training labels.
    expected, factual, hits = [], [], []
    for i, (q, (uniform, simulated)) in enumerate(zip(fields, simulations, strict=True)):
        actual = frame.case.hidden[q]
        if actual not in simulated:
            witness = replay.add_label(masked, q, actual)
            _, simulated = replay.table(witness, key, prefix, (), i, inputs, spans, hints, typed, section, models)
            if any(simulated[v] != p for v, p in uniform.items()):
                raise ValueError(f'A training response changed other counterfactual predictions at {key}/{q}')
        scored = {**uniform, actual: simulated[actual]}
        pair, clean = replay.score(frame, q, tuple(uniform), scored)
        expected.append(pair.tolist())
        factual.append(clean)
        hits.append(names[i] == actual)
    endpoints = sum(source >= 0 for source in frame.case.sources)
    if endpoints != saved['endpoints']:
        raise ValueError(f'The training endpoint budget changed at {key}')
    return {'key': key, 'fields': fields, 'selected': selected, 'public_value': np.asarray(proxies).tolist(),
            'stability': robust.tolist(), 'witnessed': witnessed, 'witnessed_exact': hits,
            'expected': expected, 'clean': factual, 'endpoints': endpoints}


def collect(paths):
    locations = {
        'catalog': 'edit_closure_venue_alias_catalog_20261125/catalog.json',
        'reference': 'edit_closure_full_read_forecast_20261124/fields.joblib',
        'training': 'edit_closure_venue_crossfit_20261124/development.json',
        'joint': 'edit_closure_joint_venues_20261125/development.json',
    }
    for name, rel in locations.items():
        setattr(paths, name, BASE/rel)
    models = replay.load(paths)
    archived = joblib.load(paths.reference)['rows']['train']
    originals = {r['key']: r for r in archived}
    if len(archived) != len(originals) or len(originals) != FIT_FRAMES:
        raise ValueError('The locked training roster changed')
    parser, _, _, selector, reader = models.fitted[:5]
    rows = []
    for _, section, raw, frames in JOIN.old.partitions(paths, 'train', parser, selector, reader['vectorizer']):
        if section != 'ordinary' or len(frames) != FIT_FRAMES:
            raise ValueError('Expected exactly the original ordinary training frames')
        dialogues = {d['dialogue_id']: d for d in raw}
        for i, frame in enumerate(frames, 1):
            case = frame.case
            key = case.dialogue, case.turn
            prefix = JOIN.visible_prefix(dialogues[key[0]], key[1])
            rows.append(collect_frame(frame, prefix, originals.pop(key), models))
            if i % 100 == 0 or i == len(frames):
                print('Scored training address menus', i, '/', len(frames), flush=True)
    if originals or len(rows) != FIT_FRAMES:
        raise ValueError('Incomplete training replay')
    atomic_json(paths.output, {'stage': 'original_train_one_read_labels', 'read_budget': 1, 'source': sha(__file__),
                               'release': ARCHIVES['train'], 'mpnet': parser['weight_sha'], 'venue': sha(replay.MODELS),
                               'catalog': sha(paths.catalog), 'reference': sha(paths.reference),
                               'decoder_source': sha(replay.__file__), 'stability_source': sha(stability.__file__),
                               'rows': rows})


def features(row, view):
    fields, consensus = np.asarray(row['fields']), np.asarray(row['public_value'])
    choices = row['selected']
    paid = choices['frozen']
    n = len(fields)
    if view.shape != (n, 11) or not np.isfinite(view).all():
        raise ValueError('Invalid stability feature matrix')
    age = 1. / (1. + row['key'][1]-fields[:, 1])
    types = fields[:, 0, None] == np.arange(3)
    votes = np.arange(n)[:, None] == [choices[c] for c in fit.earlier.CONTROLS[1:]]
    x = np.column_stack((consensus, consensus-consensus[paid], types, age, age-age[paid], votes, np.full(n, n)))
    return x, np.column_stack((x, view, view-view[paid]))


def fit_training(rows):
    labels = [fit.earlier.original_dialogue(r) for r in rows]
    matrices = [features(r, np.asarray(r['stability'])) for r in rows]
    truth = [fit.targets(r) for r in rows]
    models = []
    for design in zip(*matrices, strict=True):
        scale, model = fit.train(design, truth, range(len(rows)), labels, rows)
        models.append({'mean': scale.mean_.tolist(), 'scale': scale.scale_.tolist(),
                       'coefficients': model.coef_.tolist(), 'intercept': model.intercept_.tolist()})
    return models, sorted(set(labels))


def use(model, x):
    normalized = (x-model['mean'])/model['scale']
    return normalized@np.asarray(model['coefficients']).T+model['intercept']


def evaluation(model, row, public_record):
    paid = row['selected']['frozen']
    if public_record['frozen'] != paid or public_record['fields'] != row['fields']:
        raise ValueError('The evaluation read roster changed')
    view = np.asarray(public_record['stability'])
    old, extra = (use(m, x) for m, x in zip(model, features(row, view), strict=True))
    return {'choices': {'peer_agreement': fit.peer_agreement(view, paid),
                        'split_targets': fit.choose(old, paid, guard=False),
                        'split_features': fit.choose(extra, paid, guard=False),
                        'split_guarded': fit.choose(extra, paid, guard=True)},
            'base_forecasts': old.tolist(), 'feature_forecasts': extra.tolist()}


def evaluate(paths):
    training = read(paths.address_training)
    if (training['stage'] != 'original_train_one_read_labels' or training['release'] != ARCHIVES['train']
            or training['read_budget'] != 1 or training['source'] != sha(__file__) or len(training['rows']) != FIT_FRAMES):
        raise ValueError('Expected the original one-read training replay')
    models, training_dialogues = fit_training(training['rows'])
    lock = {'stage': 'original_train_only_selector', 'source': sha(__file__), 'training': sha(paths.address_training),
            'scoring': sha(fit.__file__), 'read_budget': 1, 'training_dialogues': training_dialogues,
            'fit_frames': len(training['rows']), 'models': models}
    atomic_json(paths.freeze, lock)
    # The model receipt is written before opening any development scores.
    score, feature, prior, earlier = map(read, (HERE/'english-read-value-development.json',
                                               HERE/'english-read-stability-features.json',
                                               HERE/'english-read-value-crossfit.json',
                                               HERE/'english-read-stability-crossfit.json'))
    if (earlier['address_scores'] != sha(HERE/'english-read-value-development.json')
            or earlier['features'] != sha(HERE/'english-read-stability-features.json')
            or earlier['crossfit'] != sha(HERE/'english-read-value-crossfit.json') or earlier['source'] != sha(fit.__file__)):
        raise ValueError('The archived development replay changed')
    family = earlier['family']+len(score['groups'])*2*len(fit.POLICIES)*len(fit.CONTROLS)
    results = {}
    training_ids = set(training_dialogues)
    for group, val in score['groups'].items():
        rows = val['records']
        if training_ids & {fit.earlier.original_dialogue(r) for r in rows}:
            raise ValueError('The evaluation dialogues overlap the original training dialogues')
        if len(rows) != len(feature['groups'][group]):
            raise ValueError('Unexpected number of evaluation frames')
        before_read = {tuple(r['key']): r for r in feature['groups'][group]}
        choices = {tuple(r['key']): evaluation(models, r, before_read.pop(tuple(r['key']))) for r in rows}
        baseline = {tuple(r['key']): r['choices']['guarded_gain'] for r in prior['groups'][group]['records']}
        result = fit.summarize(rows, choices, baseline, family)
        results[group] = result
        print(group, 'disjoint original development', len(rows), result['accuracy'], flush=True)
    atomic_json(paths.output, {'stage': 'disjoint_development_diagnostic', 'source': sha(__file__), 'family': family,
                               'freeze': sha(paths.freeze), 'earlier': sha(HERE/'english-read-stability-crossfit.json'),
                               'groups': results})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True)
    build, test = modes.add_parser('collect'), modes.add_parser('evaluate')
    build.set_defaults(action=collect)
    test.set_defaults(action=evaluate)
    for parser, options in ((build, ('data', 'features', 'weights', 'cache', 'output')),
                            (test, ('address-training', 'freeze', 'output'))):
        for name in options:
            parser.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    outputs = (args.output, args.freeze) if args.action is evaluate else (args.output,)
    if any(path.exists() for path in outputs) or len(set(outputs)) != len(outputs):
        cli.error('Use distinct, unused output paths')
    args.action(args)
