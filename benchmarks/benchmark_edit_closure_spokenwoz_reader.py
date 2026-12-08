"""Fit an open-name reader and evaluate matched single-read closed updates."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import product
import json
from math import log1p
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_json, sha
from .benchmark_edit_closure_entities import prior
from .benchmark_edit_closure_replan import RATE, evaluation
from .edit_closure_crosswoz import public_frames, read_split
from .edit_closure_entities import SLOTS, TAXI, VENUE_REFERENCES, build_dialogues, canonical, release_values
from .edit_closure_open_replan import OPEN, opening
from .edit_closure_open_spans import visible_prefix
from .edit_closure_replan import ReplanCase, resolve
from .edit_closure_entity_belief import World
from .edit_closure_venue_evidence import VenueEvidence
from . import edit_closure_spokenwoz_reader_split as partition
from . import benchmark_edit_closure_spokenwoz_dev as previous


BASE = Path(__file__).parent/'results'
PARSER = BASE/'edit_closure_complete_20261124/parser.joblib'
ARMS = ('replan', 'ec2', 'independent', 'mi', 'same_read_fixed', 'no_read')
LITERALS = 3
MAX_WORLDS = 48


class ProposalPrior:
    def world_probabilities(self, case):
        weights = np.asarray([w.proposal_mass for w in case.worlds])
        return weights / weights.sum()


@dataclass(frozen=True)
class Frame:
    dialogue: dict
    user_turn: dict
    turn: object
    public: dict
    hidden: dict
    vector: np.ndarray

    @property
    def key(self):
        return self.dialogue['dialogue_id'], self.turn.timestamp

    @property
    def fields(self):
        return tuple(q for group in self.turn.log_keys for q in group)


def frames(raw, acts, names, places, embeddings, eligible):
    index = 0
    for source, dialogue in zip(raw, build_dialogues(raw, acts, names, places), strict=True):
        turns = {int(t['turn_id']): t for t in source['turns'] if t['speaker'] == 'USER'}
        for t in dialogue.prefixes:
            dense = embeddings[index]
            index += 1
            if t.timestamp in eligible[dialogue.key]:
                yield Frame(source, turns[t.timestamp], t, dialogue.public, dialogue.hidden, dense)
    if index != len(embeddings):
        raise ValueError('Frozen MPNet rows do not align to user turns')


def feature_reader(frame, prefix):
    when = frame.turn.timestamp
    values = [log1p(when), log1p(len(prefix))]
    recent = prefix[-8:]
    channels = (*VENUE_REFERENCES, TAXI)
    for i, expression in enumerate(channels):
        for role in (True, False):
            mentions = [t for t, user, text in recent if user == role and expression.search(text)]
            values.extend((len(mentions), 1/(1+when-mentions[-1]) if mentions else 0.))
        if i < 3:
            keys = frame.turn.log_keys[i]
            values.extend((len(keys), 1/(1+when-keys[0][1]) if keys else 0.,
                           any(frame.public[q].speaker == 'USER' for q in keys)))
    return np.r_[frame.vector, values]


def fit(rows, extractor):
    x, labels, features = [], [], [[] for _ in SLOTS]
    targets = [[] for _ in SLOTS]
    rng = np.random.default_rng(83911)
    for number, frame in enumerate(rows, 1):
        prefix = visible_prefix(frame.dialogue, frame.turn.timestamp)
        x.append(feature_reader(frame, prefix))
        reference = release_values(frame.user_turn)
        labels.append(['' not in ref for ref in reference])
        names, features_for_names = extractor.features(prefix)
        for i, ref in enumerate(reference):
            hit = np.asarray([name in ref for name in names])
            negatives = np.flatnonzero(~hit)
            recent = negatives[np.argsort(features_for_names[negatives, 1], kind='stable')[:48]]
            sampled = rng.choice(negatives, min(len(negatives), 32), replace=False)
            keep = np.unique(np.r_[0, np.flatnonzero(hit), recent, sampled])
            features[i].append(features_for_names[keep].astype(np.float32))
            targets[i].append(hit[keep])
        if number % 450 == 0:
            print('prepared fit frames', number, flush=True)
    y = np.asarray(labels)
    scaler = StandardScaler().fit(x)
    activity = [LogisticRegression(C=.05, max_iter=350).fit(scaler.transform(x), truth) for truth in y.T]
    ranks = [HistGradientBoostingClassifier(max_iter=85, max_leaf_nodes=16, min_samples_leaf=40,
              learning_rate=.08, l2_regularization=3., early_stopping=False, random_state=83911).fit(
              np.concatenate(matrix), np.concatenate(label)) for matrix, label in zip(features, targets, strict=True)]
    return {'scaler': scaler, 'activity': activity, 'ranks': ranks, 'frames': len(x)}


def candidates(frame, prefix, extractor, model):
    x = model['scaler'].transform(feature_reader(frame, prefix)[None])
    activity = tuple(float(h.predict_proba(x)[0, 1]) for h in model['activity'])
    names, matrix = extractor.features(prefix)
    options = []
    for active, rank in zip(activity, model['ranks'], strict=True):
        weights = rank.predict_proba(matrix)[:, 1]
        selected = [i for i in np.argsort(-weights, kind='stable') if names[i]][:LITERALS]
        total = float(weights[selected].sum())
        options.append({None: 1.-active, **{names[i]: active*float(weights[i])/total for i in selected}})
    return activity, options


def support_plans(fields, options, prefix):
    def mass(plan):
        return float(np.prod([slot[v] for slot, v in zip(options, plan, strict=True)]))
    literals = sorted(product(*options), key=mass, reverse=True)[:MAX_WORLDS]
    closed = [World(resolve(plan, {}), (), plan, max(1e-15, mass(plan))) for plan in literals]
    by_time = {t: ' '+canonical(s)+' ' for t, _, s in prefix}
    for field in fields:
        possible = {field[0]: max((p for n, p in options[field[0]].items() if n), default=0.)*.22}
        line = by_time[field[1]]
        for i, slot in enumerate(options):
            if i < 3 and i != field[0]:
                continue
            match = max((p for n, p in slot.items() if n and ' '+n+' ' in line), default=0.)
            if match:
                possible[i] = max(possible.get(i, 0.), match*.62)
        possible = {i: p for i, p in possible.items() if p > 0.}
        for uses in range(1, 2**len(possible)):
            group = {i for j, i in enumerate(possible) if uses & (1 << j)}
            branches = dict.fromkeys(tuple(None if i in group else v for i, v in enumerate(x)) for x in literals[:4])
            for literal in branches:
                plan = tuple(field if i in group else v for i, v in enumerate(literal))
                weight = float(np.prod([possible[i] if i in group else options[i][v] for i, v in enumerate(literal)]))
                assigned = {field: (OPEN, field)}
                closed.append(World(resolve(plan, assigned), tuple(assigned.items()), plan, max(weight, 1e-15)))
    return tuple(closed)


def predict(frame, extractor, model, vocabulary):
    fields = frame.fields
    if len(fields) < 2 or any(q[1] >= frame.turn.timestamp for q in fields):
        raise ValueError('The new reader must not alter the one-read address roster')
    prefix = visible_prefix(frame.dialogue, frame.turn.timestamp)
    activity, options = candidates(frame, prefix, extractor, model)
    worlds = support_plans(fields, options, prefix)
    priors = {q: prior(frame.public[q], vocabulary[q[0]], .9) for q in fields}
    return fields, worlds, priors, activity, options


def score(frame, extractor, model, parser):
    fields, worlds, priors, active, options = predict(frame, extractor, model, parser['routes']['vocab'])
    # Labels and the hidden log enter only after the visible hypotheses are fixed.
    sources = tuple(SLOTS.index(v) if v in SLOTS[:3] else -1 for v in frame.turn.explicit[3:])
    case = ReplanCase(frame.key[0], frame.key[1], priors, fields, worlds, np.empty((len(worlds), 0)),
                      frame.turn.reference, {q: frame.hidden[q] for q in fields}, sources)
    # Existing exact finite-channel decision and EC²/MI/independent policies.
    outcome = evaluation(case, ProposalPrior(), RATE, parser['trust'], retain=True, open_mode=True, guard=('any', 0.))
    if any(tuple(q) not in fields for q in outcome['selected'].values()):
        raise ValueError('Unmatched one-read selection')
    if any(opening(w) is not None and sum(isinstance(v, tuple) for _, v in w.assignment) != 1 for w in worlds):
        raise ValueError('An output consumed two independent reads')
    outcome['active_gold'] = ['' not in r for r in case.reference]
    outcome['active_prediction'] = [p >= .5 for p in active]
    outcome['supported_slots'] = [any(v in ref for v in slot if v is not None) if '' not in ref else True
                                  for ref, slot in zip(case.reference, options, strict=True)]
    return outcome


def read(path):
    return json.loads(path.read_bytes())


def frame_index(roster):
    return {r['dialogue']: frozenset(r['turns']) for r in roster}


def embedding(path, digest, weight_sha):
    with np.load(path, allow_pickle=False) as bundle:
        if str(bundle['text_sha']) != digest or str(bundle['weight_sha']) != weight_sha:
            raise ValueError(f'Invalid frozen embedding at {path}')
        return bundle['features']


def corpus(split_dir, embedding_root, role, roster, parser):
    source = read(split_dir/f'{role}.json')
    file = embedding_root/role/'dstc9-250.npz'
    if source['roster'] != sha(split_dir/'roster.json') or source['embedding_sha'] != sha(file):
        raise ValueError(f'Stale partition receipt for {role}')
    vectors = embedding(file, source['text_sha'], parser['weight_sha'])
    routes = parser['routes']
    return frames(source['raw'], source['acts'], routes['vocab'], routes['places'], vectors,
                  frame_index(roster['cohorts'][role]))


def record_metrics(rows):
    return {name: np.asarray([[r['expected'][name], int(r['clean'][name]['correct']) if name != 'no_read'
                      else int(r['expected'][name])] for r in rows]) for name in ARMS}


def compare(all_rows):
    reader_names = ('crosswoz', 'spokenwoz')
    result = {}
    for name, screen in (('all', lambda r: True), ('active', lambda r: any(r['active_gold'])),
                         ('multi_active', lambda r: sum(r['active_gold']) >= 2)):
        groups = {k: [r for r in rows if screen(r)] for k, rows in all_rows.items()}
        keys = [(r['dialogue'], r['turn']) for r in groups['crosswoz']]
        if keys != [(r['dialogue'], r['turn']) for r in groups['spokenwoz']]:
            raise ValueError('Shared reader cohorts are not paired')
        values = {reader: record_metrics(rows) for reader, rows in groups.items()}
        descriptions, delta = [], []
        for reader in reader_names:
            vals = values[reader]
            for baseline in ARMS[1:]:
                descriptions.append(f'{reader}/replan_minus_{baseline}')
                delta.append(vals['replan']-vals[baseline])
        descriptions.append('spokenwoz_minus_crosswoz/replan')
        delta.append(values['spokenwoz']['replan']-values['crosswoz']['replan'])
        matrix = np.column_stack(delta)
        matrix[np.abs(matrix) < 1e-12] = 0.
        counts, totals = previous.independent_units(keys, matrix)
        bounds = previous.intervals(counts, totals)
        result[name] = {'frames': len(keys), 'dialogues': len(counts),
                        'methods_percent': {k: {m: (100*arr.mean(axis=0)).tolist() for m, arr in x.items()} for k, x in values.items()},
                        'paired_differences_pp': dict(zip(descriptions, bounds.tolist(), strict=True)),
                        'coverage': {k: {'joint': sum(r['support'] for r in rows),
                             'activity_exact': sum(r['active_gold'] == r['active_prediction'] for r in rows),
                             'activity_errors': np.sum(np.asarray([r['active_gold'] for r in rows]) !=
                                                       np.asarray([r['active_prediction'] for r in rows]), axis=0).tolist()}
                                     for k, rows in groups.items()}}
        print(name, len(keys), len(counts), result[name]['methods_percent'], flush=True)
    return result


def run(paths):
    parser = joblib.load(PARSER)
    routes = parser['routes']
    prior_freeze = read(BASE/'edit_closure_postread_source_20261125/history/freeze.json')
    if prior_freeze['parser'] != sha(PARSER):
        raise ValueError('The original MPNet-derived tokenizer and route contract changed')
    roster = read(paths.split/'roster.json')
    if roster['source'] != sha(partition.__file__):
        raise ValueError('The predeclared split changed')
    training_ids = frame_index(roster['cohorts']['fit'])
    held_ids = frame_index(roster['cohorts']['fresh'])
    if training_ids.keys() & held_ids.keys() or len(held_ids) != partition.FRESH_DIALOGUES:
        raise ValueError('Overlap between held and fit dialogues')
    paths.output.mkdir()
    source_raw, source_acts, _ = read_split(paths.crosswoz, 'train')
    from .edit_closure_multiwoz_reader import text_bundle
    _, source_digest = text_bundle(source_raw)
    x_file = paths.original_features/'embeddings/train.npz'
    if sha(x_file) != parser['train']['cache_sha']:
        raise ValueError('The original training MPNet embeddings have changed')
    source_embeddings = embedding(x_file, source_digest, parser['weight_sha'])
    source_eligible = {d['dialogue_id']: frozenset(public_frames(d, source_acts[d['dialogue_id']])) for d in source_raw}
    source = frames(source_raw, source_acts, routes['vocab'], routes['places'], source_embeddings, source_eligible)
    target = corpus(paths.split, paths.cache, 'fit', roster, parser)
    extractor = VenueEvidence(routes['places'], routes['vocab'])
    fit_sha = {}
    for name, data in (('crosswoz', source), ('spokenwoz', target)):
        print('Training matched reader', name, flush=True)
        model = fit(data, extractor)
        if model['frames'] != partition.FIT_FRAMES:
            raise ValueError(f'Changed label budget in {name}')
        path = paths.output/f'{name}-reader.joblib'
        joblib.dump(model, path)
        fit_sha[name] = sha(path)
    freeze = paths.output/'freeze.json'
    atomic_json(freeze, {'source': sha(__file__), 'split': sha(paths.split/'roster.json'), 'fit': fit_sha,
                'budget': 1, 'fit_frames_per_reader': partition.FIT_FRAMES, 'rate': RATE, 'arm_roster': ARMS,
                'mpnet_sha': parser['weight_sha'], 'parser': sha(PARSER), 'correction_family': previous.FAMILY})
    # The fresh target transcripts and references are opened only after both readers are frozen.
    fresh = list(corpus(paths.split, paths.cache, 'fresh', roster, parser))
    expected = {(k, t) for k, times in held_ids.items() for t in times}
    if len(fresh) != len(expected) or {f.key for f in fresh} != expected:
        raise ValueError('The frozen fresh cohort changed')
    scores = {}
    for reader in fit_sha:
        path = paths.output/f'{reader}-reader.joblib'
        if sha(path) != fit_sha[reader]:
            raise ValueError('A fitted reader changed after freezing')
        model = joblib.load(path)
        scores[reader] = [score(frame, extractor, model, parser) for frame in fresh]
        atomic_json(paths.output/f'{reader}-records.json', {'freeze': sha(freeze), 'records': scores[reader]})
        print('Scored', reader, len(scores[reader]), 'fresh frames', flush=True)
    result = compare(scores)
    atomic_json(paths.output/'results.json', {'stage': 'fresh_spokenwoz_development', 'freeze': sha(freeze), 'results': result})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('crosswoz', 'split', 'cache', 'original_features', 'output'):
        cli.add_argument('--'+name.replace('_', '-'), dest=name, required=True, type=Path)
    run(cli.parse_args())
