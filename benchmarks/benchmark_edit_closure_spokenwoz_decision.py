"""Fit a direct exact-state decision after a single paid response."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from experiments.io import atomic_json, sha
from . import benchmark_edit_closure_spokenwoz_lexicon as lex
from .benchmark_edit_closure_copy_rank import other_queries
from .edit_closure_copy_rank import fit_reranker, read_view, witness_text
from .edit_closure_entities import canonical
from .edit_closure_entity_belief import valid
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import visible_prefix


reader, study, guard = lex.reader, lex.study, lex.guard
CONTROLS = ('closed', 'ec2', 'independent', 'mi', 'same_read_independent')
ARMS = (*CONTROLS, 'closed_without_guard', 'original_closed', 'previous_closed', 'previous_ec2',
        'previous_independent', 'previous_mi')
NEGATIVE_LIMIT = 8


@dataclass(frozen=True)
class PrefixEvidence:
    text: tuple
    user: str
    system: str
    options: tuple
    turn: int

    def name_features(self, name, address):
        if not name:
            return (0., 0., 0., 0.)
        token = ' '+name+' '
        stamps = [(turn, user) for turn, user, line in self.text if token in line]
        recent = max((1./(1.+self.turn-turn) for turn, _ in stamps), default=0.)
        recent_user = max((1./(1.+self.turn-turn) for turn, user in stamps if user), default=0.)
        return (recent, recent_user, float(any(t == address[1] for t, _ in stamps)), float(bool(stamps)))


def public_evidence(raw, options):
    text = tuple((turn, user, ' '+canonical(line)+' ')
                 for turn, user, line in visible_prefix(raw.dialogue, raw.turn.timestamp))
    return PrefixEvidence(text, ' '+canonical(raw.turn.user)+' ', ' '+canonical(raw.turn.system)+' ',
                          options, raw.turn.timestamp)


@dataclass(frozen=True)
class DecisionView:
    frame: object
    read: object
    prefix: PrefixEvidence
    base: np.ndarray
    changes: np.ndarray
    consumers: np.ndarray


def decision_view(frame, field, trust, prefix):
    read = read_view(frame, field, guard.NOISE, trust)
    worlds = frame.case.worlds
    start = worlds[frame.start].answer
    feature_cache = {}
    changes, rows = [], []
    for world in worlds:
        materials = []
        for slot, atom in enumerate(world.plan):
            key = (slot, atom)
            if key not in feature_cache:
                fixed = atom if isinstance(atom, str) else ''
                feature_cache[key] = (prefix.options[slot].get(fixed, 0.), *prefix.name_features(fixed, field))
            materials.extend(feature_cache[key])
        rows.append([sum(atom is not None for atom in world.plan), *materials])
        changes.append([int(actual != before) for actual, before in zip(world.answer, start, strict=True)])
    consumers = np.asarray([[atom == field for atom in world.plan] for world in worlds])
    return DecisionView(frame, read, prefix, np.asarray(rows), np.asarray(changes), consumers)


def response_context(view, returned):
    read, prefix = view.read, view.prefix
    evidence = witness_text(prefix.user, prefix.system, returned)
    metadata = prefix.name_features(returned, read.key)
    support = tuple(options.get(returned, 0.) for options in prefix.options)
    comparison = tuple(returned == value for value in view.frame.case.worlds[view.frame.start].answer)
    key = (read.buckets.get(returned, read.buckets[None]), returned in view.frame.allowed_names[read.key],
           evidence, metadata, support, comparison)
    return key


def response_design(view, context):
    bucket, listed, text_evidence, metadata, support, same_value = context
    read, consumers = view.read, view.consumers
    observed = read.emission[bucket]
    changes = np.where(consumers, ~np.asarray(same_value), view.changes).sum(axis=1)
    activity = view.frame.case.features[:, 2::5]
    values = np.column_stack((read.features, view.base, np.log(np.maximum(observed, 1e-14)),
                              read.pending[:, None]*np.asarray((*text_evidence, *metadata)),
                              consumers*np.asarray(support), changes, (consumers*activity).sum(axis=1)))
    eligible = read.allowed & (~read.pending | (not listed))
    return values, eligible, changes


def sample_outcomes(view, value, rng):
    layout, allowed, _ = response_design(view, response_context(view, value))
    feasible = np.flatnonzero(allowed)
    labels = np.fromiter((valid(materialize(view.frame.case.worlds[i], view.read.key, value), view.frame.case.reference)
                          for i in feasible), dtype=bool, count=len(feasible))
    answer_mass = view.frame.prior[feasible] * view.read.emission[view.read.buckets.get(value, view.read.buckets[None]), feasible]
    negatives = np.flatnonzero(~labels)
    high = negatives[np.argsort(-answer_mass[negatives], kind='stable')[:NEGATIVE_LIMIT]]
    rest = np.setdiff1d(negatives, high, assume_unique=True)
    sampled = rng.choice(rest, min(NEGATIVE_LIMIT, len(rest)), replace=False)
    keep = np.r_[np.flatnonzero(labels), high, sampled]
    weights = np.ones(len(keep), dtype=float)
    if len(sampled):
        weights[-len(sampled):] = len(rest)/len(sampled)
    return layout[feasible[keep]], labels[keep], weights/len(feasible)


def fit(training, trust):
    rng = np.random.default_rng(89304)
    x, y, weights = [], [], []
    for raw, (frame, _, _, options, _) in training:
        prefix = public_evidence(raw, options)
        for q in frame.case.fields:
            view = decision_view(frame, q, trust, prefix)
            sampled = view.read.names[rng.integers(len(view.read.names))]
            for returned, chance in ((frame.case.hidden[q], 1.-guard.NOISE), (sampled, guard.NOISE)):
                rows, labels, base = sample_outcomes(view, returned, rng)
                x.append(rows.astype(np.float32))
                y.append(labels)
                weights.append(base*chance/len(frame.case.fields))
    targets = np.concatenate(y)
    model = HistGradientBoostingClassifier(max_iter=100, learning_rate=.08, max_leaf_nodes=20,
                                           min_samples_leaf=45, l2_regularization=2., early_stopping=False,
                                           random_state=89304).fit(np.concatenate(x), targets,
                                                                  sample_weight=np.concatenate(weights)*32.)
    return model, {'candidate_examples': len(targets), 'exact_positives': int(targets.sum())}


def replay(frame, q, trust, prefix, model, activity, requests, local):
    view = decision_view(frame, q, trust, prefix)
    read = view.read
    worlds = frame.case.worlds
    factual = frame.case.hidden[q]
    values = (*read.names, factual)
    keyed = [response_context(view, value) for value in values]
    representatives = tuple(dict.fromkeys(keyed))
    designs = [response_design(view, k) for k in representatives]
    response_scores = model.predict_proba(np.concatenate([features for features, _, _ in designs]))[:, 1]
    choices = {}
    for context, (_, eligible, changes), scores in zip(representatives, designs,
                                                     response_scores.reshape(len(designs), len(worlds)), strict=True):
        admissible = eligible & (changes <= 1) if local else eligible
        if not admissible.any():
            raise ValueError('The common one-read candidate set has no feasible plan')
        valid_score = np.where(admissible, scores, -np.inf)
        ties = valid_score == valid_score.max()
        choices[context] = int(np.where(ties, frame.prior * read.emission[context[0]], -np.inf).argmax())
    initial = frame.previous[q]
    anchors = initial.independent if local else initial.joint
    peak = worlds[frame.start].answer
    guarded, unguarded = [], []
    for value, context in zip(values, keyed, strict=True):
        proposal = worlds[choices[context]]
        fallback = worlds[anchors[context[0]]]
        next_state = materialize(proposal, q, value)
        original = materialize(fallback, q, value)
        stopped = any(not a and b and not guard.supports_fill(i, b, proposal.plan, activity, requests, q, value, context[2])
                      for i, (a, b) in enumerate(zip(original, next_state, strict=True)))
        if local and (sum(a != b for a, b in zip(next_state, peak, strict=True)) > 1
                      or sum(a != b for a, b in zip(original, peak, strict=True)) > 1):
            raise ValueError('The matched local decoder changed multiple slots')
        guarded.append((fallback, original) if stopped else (proposal, next_state))
        unguarded.append((proposal, next_state))

    def measured(rows):
        exact = np.asarray([valid(result, frame.case.reference) for _, result in rows], dtype=float)
        plan, result = rows[-1]
        return {'plan': plan.plan, 'answer': result, 'score': [(1.-guard.NOISE)*exact[-1]+guard.NOISE*exact[:-1].mean(), exact[-1]]}

    return measured(guarded), measured(unguarded)


def evaluate(raw, prepared, old, legacy, model, trust):
    frame, activity, requests, options, _ = prepared
    if old['addresses'] != [list(q) for q in frame.case.fields] or old['reference'] != [sorted(v) for v in frame.case.reference]:
        raise ValueError('A read receipt or reference differs from the frozen control')
    old_check = guard.evaluate(frame, (activity, requests), legacy, trust)[1]
    names = (*CONTROLS, 'original_closed')
    for method in names:
        np.testing.assert_allclose(old_check['scores'][method], old['scores'][method], atol=1e-12, rtol=0.)
    queries = other_queries(frame)
    fields = dict(zip(CONTROLS, (queries[k] for k in ('analytic', 'ec2', 'local_analytic', 'mi', 'analytic')), strict=True))
    if any(tuple(old['reads'][k]) != q or q[1] >= raw.turn.timestamp for k, q in fields.items()):
        raise ValueError('An acquisition policy changed its fixed physical address')
    prefix = public_evidence(raw, options)
    cache, predictions = {}, {}
    for method, q in fields.items():
        local = method in ('independent', 'same_read_independent')
        key = q, local
        if key not in cache:
            cache[key] = replay(frame, q, trust, prefix, model, activity, requests, local)
        predictions[method] = cache[key][0]
        if method == 'closed':
            predictions['closed_without_guard'] = cache[key][1]
    q = fields['closed']
    for arm in ('closed', 'closed_without_guard'):
        prediction = predictions[arm]
        if any(isinstance(atom, tuple) and atom != q for atom in prediction['plan']):
            raise ValueError('One closed plan attempted to consume a second address')
        if any(x > y+1e-12 for x, y in zip(prediction['score'], old['support']['at_selected'], strict=True)):
            raise ValueError('A decoder exceeded the fixed one-read support envelope')
    scores = {m: r['score'] for m, r in predictions.items()}
    scores.update({f'previous_{m}': old['scores'][m] for m in ('closed', 'ec2', 'independent', 'mi')})
    scores['original_closed'] = old['scores']['original_closed']
    return {'key': raw.key, 'active': old['active'], 'addresses': frame.case.fields, 'reads': fields,
            'reference': old['reference'], 'fixed_upper': old['support']['at_selected'], 'scores': scores,
            'clean': {k: {'plan': v['plan'], 'answer': v['answer']} for k, v in predictions.items()}}


def summarize(records):
    panels = {}
    for label, accept in lex.SLICES.items():
        rows = [r for r in records if accept(r['active'])]
        values = {m: np.asarray([r['scores'][m] for r in rows]) for m in ARMS}
        deltas = np.column_stack([values['closed']-values[m] for m in ARMS[1:]])
        deltas[np.abs(deltas) < 1e-12] = 0.
        counts, totals = reader.previous.independent_units([r['key'] for r in rows], deltas)
        intervals = reader.previous.intervals(counts, totals)
        switched = Counter((int(r['scores']['previous_closed'][1]), int(r['scores']['closed'][1])) for r in rows)
        panels[label] = {'frames': len(rows), 'dialogues': len(counts),
                         'percent': {m: (100*value.mean(axis=0)).tolist() for m, value in values.items()},
                         'paired_pp': dict(zip(ARMS[1:], intervals.tolist(), strict=True)),
                         'clean_repairs': switched[0, 1], 'clean_regressions': switched[1, 0],
                         'selected_address_upper_percent': (100*np.asarray([r['fixed_upper'] for r in rows]).mean(axis=0)).tolist()}
    return panels


def run(paths):
    prior_file = paths.prior/'freeze.json'
    reference = reader.read(prior_file)
    fit_roster = paths.split/'roster.json'
    if (reference['source'] != sha(lex.__file__) or sha(fit_roster) != reference['split']
            or reference['catalog_source'] != sha(Path(lex.__file__).parent/'edit_closure_route_evidence.py')
            or reference['read_budget'] != 1 or reference['noise'] != .25):
        raise ValueError('The frozen lexical reader or read protocol has changed')
    parser = joblib.load(reader.PARSER)
    routes = parser['routes']
    rows = list(reader.corpus(paths.split, paths.cache, 'fit', reader.read(fit_roster), parser))
    groups = [r.key[0] for r in rows]
    folds = list(GroupKFold(guard.FOLDS).split(rows, groups=groups))
    manifest = [{'fit': sorted({groups[i] for i in a}), 'held_out': sorted({groups[i] for i in b})} for a, b in folds]
    if len(rows) != 1834 or manifest != reference['folds']:
        raise ValueError('The original group split or supervision budget has changed')
    folders = [paths.prior/f'fold-{i}.json' for i in range(1, len(folds)+1)]
    paths.output.mkdir()
    lock = paths.output/'freeze.json'
    atomic_json(lock, {'source': sha(__file__), 'reader': sha(lex.__file__), 'parser': sha(reader.PARSER),
                       'prior': sha(prior_file), 'split': sha(fit_roster), 'prior_folds': [sha(f) for f in folders],
                       'folds': manifest, 'stage': 'grouped_training_development', 'read_budget': 1, 'rate': .25,
                       'ci_family': reader.previous.FAMILY, 'negative_limit': NEGATIVE_LIMIT})
    all_records = []
    for j, ((train, held), old_path) in enumerate(zip(folds, folders, strict=True), 1):
        prior = reader.read(old_path)
        targets = {tuple(r['key']): r for r in prior['records']}
        if set(targets) != {rows[i].key for i in held} or prior['freeze'] != sha(prior_file):
            raise ValueError('The held validation labels changed')
        learn = [rows[i] for i in train]
        names = lex.lexicon(learn)
        if sorted(names) != prior['learned_names']:
            raise ValueError('A lexical candidate was trained with different supervision')
        vocabulary = names | routes['places'] | set().union(*routes['vocab'])
        extractor = lex.ExactNames(vocabulary, routes['vocab'])
        print('fit fold', j, len(learn), 'frames', flush=True)
        fit_reader = reader.fit(learn, extractor)
        masks = study.fit_masks(learn, fit_reader['scaler'])
        training = [(raw, study.prepare(raw, extractor, fit_reader, masks, parser)) for raw in learn]
        previous, pairs = fit_reranker([item[0] for _, item in training], parser['trust'], guard.NOISE)
        if pairs != prior['training_pairs']:
            raise ValueError('The original read-after training pairs differ')
        print('fitting direct decision:', j, flush=True)
        model, stats = fit(training, parser['trust'])
        del training
        print('trained direct decision', j, stats, flush=True)
        held_records = []
        for i in held:
            raw = rows[i]
            frame = study.prepare(raw, extractor, fit_reader, masks, parser)
            held_records.append(evaluate(raw, frame, targets[raw.key], previous, model, parser['trust']))
        atomic_json(paths.output/f'fold-{j}.json', {'freeze': sha(lock), 'training': stats, 'records': held_records})
        all_records.extend(held_records)
        print('sealed held frames', j, len(held_records), flush=True)
    results = summarize(all_records)
    atomic_json(paths.output/'results.json', {'freeze': sha(lock), 'records': len(all_records), 'panels': results})
    print({k: p['paired_pp']['previous_closed'] for k, p in results.items()}, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('split', 'cache', 'prior', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
