"""Calibrate post-read COPY replanning and confirm on a new CrossWOZ-EN test set."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_json, sha
from .edit_closure_crosswoz import ARCHIVES, REVISION, load, read_split
from .edit_closure_entities import SLOTS, learn_vocabulary, training_labels
from .edit_closure_entity_belief import calibrate, valid
from .edit_closure_multiwoz import actual_draw
from .edit_closure_multiwoz_reader import MODEL_REVISION, train_heads, transcript_hash
from .edit_closure_noisy_dialogue import SEEDS
from .edit_closure_open_replan import materialize, opening, replan_open, supervise_open, with_open_fields
from .edit_closure_replan import build_cases, replan, resolve, slot_source
from .edit_closure_taxi_activity import ActivityThresholds, activity_probabilities, fit_activity
from .edit_closure_taxi_pairs import RoutePolicy, fit_pair_heads, route_matrix
from .edit_closure_taxi_state import StatePolicy, context_matrix, fit, prepare


RATE = .25
RATES = (0., .10, RATE, .40)
L2 = (.05, .20)
TRUST = (.3, .7, 1.)
OPEN_STRENGTHS = (.15, .45)
OPEN_TRUST = (.4, .8, 1.)
GUARDS = (('any', 0.), ('related', 0.), ('new_source', 0.), ('related', .35),
          ('new_source', .35), ('new_source', .9), ('any', .6), ('any', 1.2))
CONTROLS = ('independent', 'ec2')
METHODS = ('replan', *CONTROLS, 'mi', 'same_read_fixed', 'no_read')
SOURCES = ('benchmark_edit_closure_replan.py', 'edit_closure_replan.py', 'edit_closure_open_replan.py', 'edit_closure_crosswoz.py',
           'edit_closure_taxi_state.py', 'edit_closure_taxi_activity.py', 'edit_closure_taxi_pairs.py',
           'edit_closure_entities.py', 'edit_closure_entity_belief.py', 'edit_closure_entity_context.py',
           'benchmark_edit_closure_entities.py', 'edit_closure_multiwoz_reader.py', 'edit_closure_multiwoz.py',
           'edit_closure_noisy_dialogue.py')


def manifest(reader, previous):
    model = joblib.load(previous)
    return {'release': REVISION, 'archives': ARCHIVES, 'mpnet_revision': MODEL_REVISION,
            'weight_sha': model['dev']['weight_sha'], 'reader_sha': sha(reader), 'previous_sha': sha(previous),
            'sources': {name: sha(Path(__file__).with_name(name)) for name in SOURCES}}


def source_signature(world):
    return tuple(slot_source(h) for h in world.plan[3:])


def evaluation(case, model, rate, trust, retain=False, open_mode=False, guard=('any', 0.)):
    if open_mode:
        start_idx, predictions = replan_open(case, model, rate, trust, guard)
    else:
        start_idx, predictions = replan(case, model, rate, trust)
    picked = {name: max(case.fields, key=lambda h: round(predictions[h].scores[i], 14))
              for i, name in enumerate(('replan', 'ec2', 'independent', 'mi'))}
    picked['same_read_fixed'] = picked['replan']
    if retain:
        for world in case.worlds:
            if world.answer != resolve(world.plan, dict(world.assignment)):
                raise ValueError('Candidate plan and materialized state disagree')
    before = case.worlds[start_idx]
    start = source_signature(before)
    expected_groups = case.sources
    exact = np.asarray([valid(w.answer, case.reference) for w in case.worlds], dtype=bool)
    sources = np.asarray([source_signature(w) for w in case.worlds])
    labeled = np.asarray(expected_groups) >= 0
    source_correct = (sources == expected_groups) & labeled[None, :]
    originally_wrong = labeled & ~source_correct[start_idx]
    repaired = source_correct[:, originally_wrong].sum(axis=1)
    ret = {'dialogue': case.dialogue, 'turn': case.turn, 'candidates': case.fields, 'selected': picked,
           'support': bool(exact.any()), 'worlds': len(case.worlds), 'source_labels': int(labeled.sum()),
           'wrong_sources_before': int(originally_wrong.sum()), 'expected': {'no_read': float(exact[start_idx])},
           'source': {'no_read': float(source_correct[start_idx].sum())},
           'repaired_source': {'no_read': 0.}, 'source_and_state': {'no_read': 0.},
           'changed': {'no_read': 0.}, 'sampled': {'no_read': [int(exact[start_idx])]*len(SEEDS)}}
    decisions = {}
    for method, field in picked.items():
        options = predictions[field]
        decoded = options.independent if method == 'independent' else options.fixed if method == 'same_read_fixed' else options.joint
        if method == 'independent' and any(sum(a != b for a, b in zip(case.worlds[i].answer, before.answer, strict=True)) > 1 for i in decoded):
            raise ValueError('Independent decoder changed more than one output coordinate')
        if method == 'same_read_fixed' and any(case.worlds[i].plan != before.plan for i in decoded):
            raise ValueError('The fixed-plan control changed its program')
        names = case.priors[field][0]
        value = case.hidden[field]
        clean = names.index(value) if value in names else len(names)
        outcomes = decoded[options.response_ids] if open_mode else np.append(decoded, start_idx)
        correct_answer = exact[outcomes].copy()
        paid = (*names, value)
        if open_mode:
            for i in np.unique(outcomes):
                world = case.worlds[i]
                if opening(world) is not None:
                    for j in np.flatnonzero(outcomes == i):
                        correct_answer[j] = valid(materialize(world, field, paid[j]), case.reference)
        trials = [actual_draw(case.dialogue, field, clean, len(names), rate, seed) for seed in SEEDS]
        indicators = (correct_answer, source_correct.sum(axis=1)[outcomes], repaired[outcomes],
                      (repaired[outcomes] > 0) & correct_answer, (sources != start).any(axis=1)[outcomes])
        for label, scores in zip(('expected', 'source', 'repaired_source', 'source_and_state', 'changed'), indicators, strict=True):
            ret[label][method] = float((1.-rate)*scores[clean]+rate*scores[:-1].mean())
        ret['sampled'][method] = correct_answer[trials].astype(int).tolist()
        if retain:
            world = case.worlds[outcomes[clean]]
            answer = materialize(world, field, value) if open_mode else world.answer
            decisions[method] = {'field': field, 'paid_value': value, 'plan': world.plan, 'answer': answer,
                                 'sources': source_signature(world), 'correct': bool(correct_answer[clean]),
                                 'grounded_paid_name': opening(world) is not None}
    if retain:
        ret.update({'reference': [sorted(values) for values in case.reference], 'reference_sources': expected_groups,
                    'start': {'plan': before.plan, 'answer': before.answer, 'sources': start}, 'clean': decisions})
    return ret


def summarize(records):
    if not records:
        raise ValueError('Fixed public cohort is empty')
    groups = defaultdict(lambda: np.zeros(len(CONTROLS)+1))
    for row in records:
        group = groups[row['dialogue']]
        group[0] += 1
        group[1:] += [row['expected']['replan']-row['expected'][m] for m in CONTROLS]
    array = np.array([count for _, count in sorted(groups.items())])
    generator = np.random.default_rng(37501)
    replays = np.concatenate([array[generator.integers(len(array), size=(100, len(array)))].sum(axis=1)
                              for _ in range(120)])
    n, labels, wrong = len(records), sum(r['source_labels'] for r in records), sum(r['wrong_sources_before'] for r in records)
    coefficients = {}
    for i, control in enumerate(CONTROLS, 1):
        effects = replays[:, i]/replays[:, 0]
        coefficients[control] = {'difference': float(array[:, i].sum()/n),
                                 'ci95': np.quantile(effects, [.025, .975]).tolist(),
                                 'adjusted_ci95': np.quantile(effects, [.025/2., 1.-.025/2.]).tolist()}
    aggregates = {stat: {m: sum(r[stat][m] for r in records) for m in METHODS}
                  for stat in ('expected', 'source', 'repaired_source', 'source_and_state', 'changed')}
    return {'frames': n, 'dialogues': len(groups), 'labels': labels, 'wrong_sources_before': wrong,
            'reachable': sum(r['support'] for r in records), 'accuracy': {m: val/n for m, val in aggregates['expected'].items()},
            'source_accuracy': {m: val/labels for m, val in aggregates['source'].items()} if labels else {},
            'expected_counts': aggregates,
            'sampled': {m: np.mean([r['sampled'][m] for r in records], axis=0).tolist() for m in METHODS},
            'contrasts': coefficients}


def prefix_features(dialogues, text, routes):
    augmented, evidence = route_matrix(dialogues, text, routes['vocab'])
    examples = list(prepare(dialogues, text, augmented, evidence, routes))
    return context_matrix(dialogues, augmented, evidence), examples


def make_cases(dialogues, text, routes, parsers, overlay=None):
    context, examples = prefix_features(dialogues, text, routes)
    presence = activity_probabilities(text, context, examples, parsers['activity'])
    return list(build_cases(context, examples, parsers['state'], parsers['policy'], presence,
                            parsers['thresholds'], routes['vocab'], overlay))


def develop(data, cache, reader, previous, bundle, result):
    identities = manifest(reader, previous)
    frozen_reader = joblib.load(reader)['vectorizer']
    release = read_split(data, 'train')
    vocab, places = learn_vocabulary(release[0], release[1])
    train, text, train_trace, all_train, _ = load(data, cache, 'train', frozen_reader, identities['weight_sha'], vocab, places, release)
    augmented, _ = route_matrix(train, text, vocab)
    route_heads, route_info = fit_pair_heads(train, augmented)
    routes = {'heads': train_heads(text, training_labels(train)), 'fitted': route_heads,
              'joint': RoutePolicy(.70, 1.4, 1.5), 'vocab': vocab, 'places': places}
    context, examples = prefix_features(train, text, routes)
    parsers = {'state': fit(train, context, examples), 'policy': StatePolicy(.65, .55),
               'activity': fit_activity(text, context, examples), 'thresholds': ActivityThresholds(.5, .5, .5)}
    presence = activity_probabilities(text, context, examples, parsers['activity'])
    fit_cases = list(build_cases(context, examples, parsers['state'], parsers['policy'], presence,
                                 parsers['thresholds'], vocab))
    print('train prefixes', len(examples), 'eligible supervised frames', len(fit_cases), 'route supervision', route_info, flush=True)
    del train, text, context, presence, examples
    dev, text, dev_trace, all_dev, _ = load(data, cache, 'val', frozen_reader, identities['weight_sha'], vocab, places)
    dev_cases = make_cases(dev, text, routes, parsers)
    train_text = {transcript_hash(d) for d in all_train}
    dev_text = {transcript_hash(d) for d in all_dev}
    train_ids = {d['dialogue_id'] for d in all_train}
    dev_ids = {d['dialogue_id'] for d in all_dev}
    if train_text & dev_text or train_ids & dev_ids:
        raise ValueError('CrossWOZ-EN training dialogues overlap the development split')
    settings, models = {}, {}
    for penalty in L2:
        model = calibrate(fit_cases, penalty, 1.5)
        for trust in TRUST:
            key = f'{penalty}/{trust}'
            models[key] = model, trust
            setting = summarize([evaluation(case, model, RATE, trust) for case in dev_cases])
            settings[key] = setting
            print('development', key, 'coverage', setting['reachable'], '/', setting['frames'], setting['accuracy'], flush=True)
    best = max(settings, key=lambda key: settings[key]['accuracy']['replan'])
    model, trust = models[best]
    if bundle.exists() or result.exists():
        raise FileExistsError('Use new names for frozen artifacts')
    joblib.dump({'routes': routes, 'parsers': parsers, 'prior': model, 'trust': trust, 'chosen': best,
                 'seen_text': train_text|dev_text, 'seen_ids': train_ids|dev_ids,
                 'train': train_trace, 'dev': dev_trace, **identities}, bundle, compress=3)
    atomic_json(result, {'selected': best, 'bundle_sha': sha(bundle), 'development': settings, 'train': train_trace,
                         'dev': dev_trace, 'train_frames': len(fit_cases), 'route_train': route_info, **identities})


def develop_open(data, cache, reader, previous, bundle, result, initializer):
    identities = manifest(reader, previous)
    fitted = joblib.load(initializer)
    if any(fitted[k] != v for k, v in identities.items() if k != 'sources'):
        raise ValueError('The open-plan variant must share the finite experiment inputs')
    vectorizer = joblib.load(reader)['vectorizer']
    routes, parsers = fitted['routes'], fitted['parsers']
    vocab, places = routes['vocab'], routes['places']
    cases = {}
    for split in ('train', 'val'):
        d, x, trace, _, _ = load(data, cache, split, vectorizer, identities['weight_sha'], vocab, places)
        if trace != fitted['train' if split == 'train' else 'dev']:
            raise ValueError('Opening names must preserve train and development membership')
        cases[split] = make_cases(d, x, routes, parsers)
    settings, trained = {}, {}
    for strength in OPEN_STRENGTHS:
        training = [supervise_open(with_open_fields(c, strength)) for c in cases['train']]
        supported = sum(any(valid(w.answer, c.reference) for w in c.worlds) for c in training)
        learned = calibrate(training, .20, 1.5)
        dev = [with_open_fields(c, strength) for c in cases['val']]
        for trust in OPEN_TRUST:
            key = f'{strength}/{trust}'
            out = summarize([evaluation(c, learned, RATE, trust, open_mode=True) for c in dev])
            trained[key] = learned, strength, trust
            settings[key] = out
            print('development open', key, 'groundable training', supported, '/', len(training), out['accuracy'],
                  'joint source and whole-state fixes', out['expected_counts']['source_and_state']['replan'], flush=True)
    best = max(settings, key=lambda label: settings[label]['accuracy']['replan'])
    if bundle.exists() or result.exists():
        raise FileExistsError('Use new names for open-plan artifacts')
    model, strength, trust = trained[best]
    joblib.dump({**fitted, 'prior': model, 'trust': trust, 'open_strength': strength, 'chosen': best,
                 'initializer_sha': sha(initializer), **identities}, bundle, compress=3)
    atomic_json(result, {'selected': best, 'bundle_sha': sha(bundle), 'development': settings,
                         'train_frames': len(cases['train']), 'initializer_sha': sha(initializer), **identities})


def develop_guard(data, cache, reader, previous, bundle, result, initializer):
    identities = manifest(reader, previous)
    fitted = joblib.load(initializer)
    if any(fitted[k] != v for k, v in identities.items() if k != 'sources'):
        raise ValueError('Guard tuning must preserve the frozen open-plan inputs')
    routes, parsers = fitted['routes'], fitted['parsers']
    vectorizer = joblib.load(reader)['vectorizer']
    d, x, trace, _, _ = load(data, cache, 'val', vectorizer, identities['weight_sha'], routes['vocab'], routes['places'])
    if trace != fitted['dev']:
        raise ValueError('Guard tuning requires the original development split')
    dev = [with_open_fields(c, fitted['open_strength']) for c in make_cases(d, x, routes, parsers)]
    scores = []
    for guard in GUARDS:
        selected = summarize([evaluation(c, fitted['prior'], RATE, fitted['trust'], open_mode=True, guard=guard) for c in dev])
        print('development guard', guard, selected['accuracy'], 'source repairs', selected['expected_counts']['repaired_source']['replan'],
              'whole-state/source repairs', selected['expected_counts']['source_and_state']['replan'], flush=True)
        scores.append(selected)
    chosen = max(range(len(GUARDS)), key=lambda i: scores[i]['accuracy']['replan'])
    guard = GUARDS[chosen]
    if bundle.exists() or result.exists():
        raise FileExistsError('Use a fresh path for the final freeze')
    joblib.dump({**fitted, 'guard': guard, 'open_initializer_sha': sha(initializer), **identities}, bundle, compress=3)
    atomic_json(result, {'selected': chosen, 'guard': guard, 'bundle_sha': sha(bundle), 'development': scores,
                         'initializer_sha': sha(initializer), **identities})


def confirm(data, cache, reader, previous, bundle, result, past_data):
    identities = manifest(reader, previous)
    fitted = joblib.load(bundle)
    if any(fitted[k] != v for k, v in identities.items()):
        raise ValueError('Fit and confirmation must share the frozen code, text encoder and corpus release')
    vectorizer = joblib.load(reader)['vectorizer']
    vocab, places = fitted['routes']['vocab'], fitted['routes']['places']
    test, text, test_trace, all_test, _ = load(data, cache, 'test', vectorizer, identities['weight_sha'], vocab, places)
    prior_text = {transcript_hash(d) for p in sorted(past_data.glob('*/dialogues_*.json')) for d in json.loads(p.read_bytes())}
    new_text = {transcript_hash(d) for d in all_test}
    new_ids = {d['dialogue_id'] for d in all_test}
    if not prior_text or len(new_text) != len(all_test) or new_text & (fitted['seen_text']|prior_text) or new_ids & fitted['seen_ids']:
        raise ValueError('The official test has a duplicate transcript or overlaps a previously accessed corpus')
    cases = make_cases(test, text, fitted['routes'], fitted['parsers'])
    open_mode = 'open_strength' in fitted
    if open_mode:
        cases = [with_open_fields(c, fitted['open_strength']) for c in cases]
    measurements = {}
    for rate in RATES:
        rows = [evaluation(case, fitted['prior'], rate, fitted['trust'], retain=True, open_mode=open_mode,
                           guard=fitted.get('guard', ('any', 0.))) for case in cases]
        estimates = summarize(rows)
        print('test', rate, estimates['frames'], estimates['accuracy'], estimates['contrasts'], flush=True)
        measurements[str(rate)] = {'rows': rows, 'summary': estimates}
    atomic_json(result, {'selected': fitted['chosen'], 'guard': fitted.get('guard'), 'bundle_sha': sha(bundle), 'traces': test_trace,
                         'previous_texts_checked': len(prior_text), 'test_dialogues': len(all_test),
                         'rates': measurements, 'source_slots': SLOTS, **identities})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('develop', 'open-develop', 'guard-develop', 'confirm'))
    for name in ('data', 'cache', 'reader', 'previous', 'bundle', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--past-data', type=Path)
    parser.add_argument('--initializer', type=Path)
    args = parser.parse_args()
    shared = (args.data, args.cache, args.reader, args.previous, args.bundle, args.output)
    if args.stage == 'develop':
        develop(*shared)
    elif args.stage == 'open-develop':
        if args.initializer is None:
            parser.error('opening names requires the finite-plan fit')
        develop_open(*shared, args.initializer)
    elif args.stage == 'guard-develop':
        if args.initializer is None:
            parser.error('guard tuning requires the open-plan fit')
        develop_guard(*shared, args.initializer)
    else:
        if args.past_data is None:
            parser.error('confirmation requires --past-data for the independent transcript audit')
        confirm(*shared, args.past_data)
