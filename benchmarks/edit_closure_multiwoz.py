"""Same-budget historical log replay with coupled or independent slot beliefs."""

import argparse
from collections import defaultdict
from itertools import accumulate
import json
from math import prod
from pathlib import Path
import re

import numpy as np
from scipy.special import xlogy

from experiments.io import atomic_json, sha
from .edit_closure_linked import (
    advance_anchors, condition_availability, independent_edits, observation_joint, open_anchor, overwrite,
)
from .edit_closure_multiwoz_reader import (
    COPY_CUE, DATA_REVISION, GROUPS, MODEL_REVISION, NORMAL, action_labels, annotations, labels_report,
    predict_heads, raw_split, read_schema, text_bundle, text_matrix, train_heads,
)
from .edit_closure_noisy_dialogue import SEEDS, ec2_remaining, hash_rng


METHODS = ('editclosure', 'independent', 'ec2', 'mutual_information', 'independent_same_read', 'no_read_joint', 'no_read_independent')
RATES = (0., .10, .25, .40)
COPY_SCALES = (.5, 1., 2.)
GATED_WEIGHTS = ((1., 1.), (.35, 12.), (1., 16.), (1., 64.), (2., 32.))
GROUP_CUES = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r'\b(?:same (?:day|date)|(?:day|date) as)\b',
    r'\b(?:same (?:group|number|party|people|guests|\d+ people)|(?:group|party) as)\b',
    r'\b(?:same (?:area|part of town|side of town|location)|(?:area|location) as)\b',
    r'\b(?:same (?:price|budget|cost)|(?:price range|budget) as)\b',
))
OFFSETS = (0, *accumulate(map(len, GROUPS)))
SLOTS = sum(map(len, GROUPS))


def fit_channels(train, vocabularies):
    counts, pairs = [], defaultdict(lambda: [0, 0])
    for domain, group in zip(vocabularies, GROUPS, strict=True):
        size = len(domain)
        matrices = np.ones((len(group), size, size-NORMAL))
        matrices[:, NORMAL:, :] += 12.*np.eye(size-NORMAL)
        counts.append(matrices)
    for d in train:
        for t in d.turns:
            for g, i, value in t.log:
                truth = t.reference[OFFSETS[g]+i]
                for target in truth:
                    counts[g][i, target, value-NORMAL] += 1./len(truth)
                stat = pairs[GROUPS[g][i]]
                stat[0] += (value in truth)
                stat[1] += 1
    return [m/m.sum(axis=2, keepdims=True) for m in counts], dict(pairs)


def flat_marginal(probabilities, slot):
    axes = tuple(i for i in range(1, probabilities.ndim) if i != slot+1)
    return probabilities.sum(axis=axes)


def maps(joint, prior):
    candidates = joint.reshape(joint.shape[0], -1)
    best = candidates.argmax(axis=1)
    best[candidates.sum(axis=1) == 0] = prior.argmax()
    return np.column_stack(np.unravel_index(best, prior.shape))


def scores(prior, observations, other_norm):
    table = observations.reshape(observations.shape[0], -1)
    mass = table.sum(axis=1)
    conditional = np.divide(table, mass[:, None], out=np.zeros_like(table), where=mass[:, None] > 0.)
    entropy_drop = (xlogy(conditional, conditional).sum(axis=1) @ mass)-xlogy(prior, prior).sum()
    return (float(table.max(axis=1).sum()/prior.max()),
            -ec2_remaining(table, mass, other_norm), float(entropy_drop))


def predict_frame(priors, marginals, anchors, independent_anchors, channels, rate):
    """All inputs here are public. The returned policy fixes the field before its value is read."""
    joint_base = tuple(tuple(np.unravel_index(p.argmax(), p.shape)) for p in priors)
    ind_base = tuple(tuple(int(p.argmax()) for p in group) for group in marginals)
    norms = [float(np.vdot(p, p)) for p in priors]
    seen = []
    for g, group in enumerate(anchors):
        for i, anchor in sorted(group.items()):
            sensor = (1.-rate)*channels[g][i]+rate/channels[g].shape[-1]
            joint = observation_joint(anchor, sensor)
            single = sensor.T@independent_anchors[g][i]
            same = flat_marginal(joint, i)
            ndim = joint.ndim-1
            independent = np.tile(ind_base[g], (len(joint), 1))
            independent[:, i] = single.argmax(axis=1)
            independent[single.sum(axis=1) == 0, i] = ind_base[g][i]
            same_read = np.tile(joint_base[g], (len(joint), 1))
            same_read[:, i] = same.argmax(axis=1)
            same_read[same.sum(axis=1) == 0, i] = joint_base[g][i]
            full = maps(joint, priors[g]).reshape(len(joint), ndim)
            confidence = single.max(axis=1).sum()/marginals[g][i].max()
            objective = (*scores(priors[g], joint, prod(norms[:g]+norms[g+1:])), float(confidence))
            seen.append(((g, i, anchor.turn), objective, full, independent, same_read))
    selected = {}
    if seen:
        for method, objective in (('editclosure', 0), ('independent', 3), ('ec2', 1), ('mutual_information', 2)):
            selected[method] = max(range(len(seen)), key=lambda i: seen[i][1][objective])
        selected['independent_same_read'] = selected['editclosure']
    return joint_base, ind_base, selected, seen


def correct_values(prediction, reference):
    return tuple(v in allowed for v, allowed in zip(prediction, reference, strict=True))


def actual_draw(conversation, key, value, n, rate, seed):
    rng = hash_rng('multiwoz-log-corruption', conversation, *key, seed)
    return rng.randrange(n) if rate and rng.random() < rate else value


def integrate(result, value, rate):
    return float((1.-rate)*result[value]+rate*np.mean(result))


def replay_frame(priors, marginals, anchors, independent_anchors, channels, rate, context, turn, history):
    joint, independent, selected, seen = predict_frame(priors, marginals, anchors, independent_anchors, channels, rate)
    flat = tuple(v for group in joint for v in group)
    joint_ok = correct_values(flat, turn.reference)
    ind_ok = correct_values(tuple(v for group in independent for v in group), turn.reference)
    joint_errors = SLOTS-sum(joint_ok)
    outcomes = {'no_read_joint': float(all(joint_ok)), 'no_read_independent': float(all(ind_ok))}
    sampled = {m: [int(v)]*len(SEEDS) for m, v in outcomes.items()}
    activities = {}
    decisions = {}
    if not seen:
        for method in METHODS[:-2]:
            base = 'no_read_independent' if method == 'independent' else 'no_read_joint'
            outcomes[method], sampled[method] = outcomes[base], sampled[base]
    for method, chosen in selected.items():
        key, _, joint_map, independent_map, same_read = seen[chosen]
        g, slot, _ = key
        offset, end = OFFSETS[g:g+2]
        if method == 'independent':
            predictions, unchanged = independent_map, ind_ok
        elif method == 'independent_same_read':
            predictions, unchanged = same_read, joint_ok
        else:
            predictions, unchanged = joint_map, joint_ok
        outside_correct = all(unchanged[:offset]+unchanged[end:])
        fits = np.asarray([correct_values(row, turn.reference[offset:end]) for row in predictions])
        final_correct = np.all(fits, axis=1) & outside_correct
        value = history[key]-NORMAL
        obs = [actual_draw(context, key, value, len(predictions), rate, seed) for seed in SEEDS]
        sampled[method] = [int(final_correct[y]) for y in obs]
        outcomes[method] = integrate(final_correct, value, rate)
        decisions[method] = list(key)
        if method == 'editclosure':
            changes = np.any((predictions != joint[g])[:, np.arange(end-offset) != slot], axis=1)
            other_error = ~np.asarray(joint_ok[offset:end])
            other_error[slot] = False
            spill_fix = np.any(fits & other_error, axis=1)
            activities = {'off_slot_change': integrate(changes, value, rate),
                          'off_slot_fix': integrate(spill_fix, value, rate),
                          'multi_slot_exact_fix': integrate(final_correct & (joint_errors >= 2), value, rate),
                          'multi_slot_exact_fix_realized': [int(final_correct[y] and joint_errors >= 2) for y in obs]}
    active = [i for i, options in enumerate(turn.reference) if any(v >= NORMAL for v in options)]
    return {'dialogue': context, 'turn': turn.number, 'fields': len(seen), 'decisions': decisions,
            'expected': outcomes, 'realized': sampled, 'activity': activities, 'joint_errors': joint_errors,
            'copy_cue': bool(COPY_CUE.search(turn.user)), 'slot_correct': sum(joint_ok),
            'active_slots': len(active), 'active_correct': sum(joint_ok[i] for i in active)}


def replay_contexts(dialogues, plans, vocabularies, copy_scale, availability=None):
    cursor = 0
    for d in dialogues:
        priors, marginals, anchors, independent_anchors, history = [], [], [], [], {}
        for group, domain in zip(GROUPS, vocabularies, strict=True):
            block = np.zeros((len(domain),)*len(group))
            block.flat[0] = 1.
            priors.append(block)
            one_hot = np.eye(1, len(domain))[0]
            marginals.append([one_hot]*len(group))
            anchors.append({})
            independent_anchors.append({})
        for turn in d.turns:
            for g, group_plan in enumerate(plans):
                ids = list(anchors[g])
                priors[g], updated = advance_anchors(priors[g], [anchors[g][i] for i in ids], group_plan[cursor],
                                                     NORMAL, copy_scale)
                anchors[g] = dict(zip(ids, updated, strict=True))
                marginals[g], edits = independent_edits(marginals[g], group_plan[cursor], NORMAL, copy_scale)
                for i, tensor in independent_anchors[g].items():
                    independent_anchors[g][i] = overwrite(tensor, 1, *edits[i])
            yield d.key, turn, priors, marginals, anchors, independent_anchors, history
            # Current field identities and values become available only after scoring the prefix.
            if availability is not None:
                for g, i, _ in turn.log:
                    likelihood = availability[g][i]
                    priors[g], anchors[g] = condition_availability(priors[g], anchors[g], i, likelihood)
                    adjusted = marginals[g][i]*likelihood
                    mass = adjusted.sum()
                    marginals[g][i] = adjusted/mass
                    if i in independent_anchors[g]:
                        independent_anchors[g][i] = independent_anchors[g][i]*likelihood[None]/mass
            for g, i, value in turn.log:
                previous = anchors[g].get(i)
                if previous is not None:
                    del history[g, i, previous.turn]
                anchors[g][i] = open_anchor(priors[g], i, turn.number)
                independent_anchors[g][i] = np.diag(marginals[g][i])
                history[g, i, turn.number] = value
            cursor += 1
    if any(len(group) != cursor for group in plans):
        raise ValueError('Text actions disagree with evaluated dialogue turns')


def evaluate(dialogues, plans, channels, vocabularies, rates, copy_scale):
    records = {rate: [] for rate in rates}
    for key, turn, priors, marginals, anchors, independent_anchors, history in replay_contexts(
            dialogues, plans, vocabularies, copy_scale):
        for rate in rates:
            records[rate].append(replay_frame(priors, marginals, anchors, independent_anchors, channels,
                                               rate, key, turn, history))
    return records


def summarize(rows):
    if not rows:
        return {'frames': 0}
    controls = METHODS[1:5]
    total = len(rows)
    batches = defaultdict(lambda: np.zeros(1+len(controls)))
    realized = {}
    reads = {}
    for row in rows:
        eligible = row['fields'] > 0
        if set(row['decisions']) != (set(METHODS[:-2]) if eligible else set()):
            raise ValueError('Exactly one query is required of every read policy at eligible prefixes')
        if any(key[2] >= row['turn'] for key in row['decisions'].values()):
            raise ValueError('Observed a current or future field')
        g = batches[row['dialogue']]
        g[0] += 1
        g[1:] += [row['expected']['editclosure']-row['expected'][m] for m in controls]
    grouped = np.asarray([batches[k] for k in sorted(batches)])
    rng = np.random.default_rng(1973)
    resampled = grouped[rng.integers(len(grouped), size=(5000, len(grouped)))].sum(axis=1)
    for m in METHODS:
        realized[m] = np.mean([r['realized'][m] for r in rows], axis=0).tolist()
        reads[m] = sum(m in r['decisions'] for r in rows)
    return {'frames': total, 'dialogues': len(grouped), 'reads': reads,
            'accuracy': {m: float(np.mean([r['expected'][m] for r in rows])) for m in METHODS}, 'realized': realized,
            'contrasts': {m: {'difference': float(grouped[:, j+1].sum()/total),
                              'ci95': np.quantile(resampled[:, j+1]/resampled[:, 0], [.025, .975]).tolist(),
                              'family_ci95': np.quantile(resampled[:, j+1]/resampled[:, 0],
                                                         [.025/(len(RATES)*len(controls)),
                                                          1-.025/(len(RATES)*len(controls))]).tolist()}
                          for j, m in enumerate(controls)},
            'activities': {metric: float(sum(r['activity'].get(metric, 0.) for r in rows))
                           for metric in ('off_slot_change', 'off_slot_fix', 'multi_slot_exact_fix')},
            'multi_slot_exact_fix_realized': np.sum([r['activity'].get('multi_slot_exact_fix_realized', [0]*len(SEEDS))
                                                     for r in rows], axis=0).tolist(),
            'two_or_more_wrong_without_read': sum(r['joint_errors'] >= 2 for r in rows)}


def reader_quality(rows):
    return {'frames': len(rows), 'joint_no_read': np.mean([r['expected']['no_read_joint'] for r in rows]),
            'slot_accuracy': sum(r['slot_correct'] for r in rows)/(len(rows)*SLOTS),
            'active_slot_accuracy': sum(r['active_correct'] for r in rows)/sum(r['active_slots'] for r in rows)}


def load_split(data, cache, split, action_log, domains):
    raw, files = raw_split(data, split)
    texts, digest = text_bundle(raw)
    feature_file = cache/f'{split}.npz'
    with np.load(feature_file, allow_pickle=False) as saved:
        emb = saved['features']
        if len(emb) != len(texts) or str(saved['text_sha']) != digest:
            raise ValueError('Frozen MPNet features disagree with the causal text inputs')
        manifest = {'weights': str(saved['weight_sha']), 'cache_sha': sha(feature_file), 'text_sha': digest,
                    'files': {f.name: sha(f) for f in files}}
    conversations = annotations(raw, action_log, domains)
    if sum(len(d.turns) for d in conversations) != len(texts):
        raise ValueError('Annotation and text records are misaligned')
    return conversations, texts, emb, manifest


def condition_copy(dialogues, predictions, domains, weights):
    """Refine COPY versus WRITE while leaving the frozen reader's KEEP unchanged."""
    turns = [t.user for dialogue in dialogues for t in dialogue.turns]
    default, explicit = weights
    result = []
    for actions, domain, cue in zip(predictions, domains, GROUP_CUES, strict=True):
        factors = np.array([explicit if cue.search(user) else default for user in turns])
        adjusted = actions.copy()
        edits = adjusted[..., 1:]
        total = edits.sum(axis=-1, keepdims=True)
        adjusted[..., 1+len(domain):] *= factors[:, None, None]
        normalized = edits.sum(axis=-1, keepdims=True)
        edits *= np.divide(total, normalized, out=np.ones_like(normalized), where=normalized > 0.)
        result.append(adjusted)
    return result


def route(dialogues, predictions, domains, routing, setting):
    if routing == 'gated':
        return condition_copy(dialogues, predictions, domains, setting), 1.
    return predictions, setting


def tune(dev, texts, emb, heads, vectorizer, channels, domains, routing):
    matrix, _ = text_matrix(texts, emb, vectorizer)
    predictions = predict_heads(heads, matrix, domains)
    scores = {}
    for setting in GATED_WEIGHTS if routing == 'gated' else COPY_SCALES:
        actions, scale = route(dev, predictions, domains, routing, setting)
        rows = evaluate(dev, actions, channels, domains, (.25,), scale)[.25]
        competing = [r for r in rows if r['fields'] >= 2]
        scores[setting] = {'primary_dev_accuracy': np.mean([r['expected']['editclosure'] for r in competing]),
                           'frames': len(competing), 'reader_quality': reader_quality(rows),
                           'cross_slot_fixes': sum(r['activity'].get('off_slot_fix', 0.) for r in competing),
                           'multiple_slot_fixes': sum(r['activity'].get('multi_slot_exact_fix', 0.) for r in competing)}
        print('dev copy setting', setting, scores[setting], flush=True)
    chosen = max(scores, key=lambda value: scores[value]['primary_dev_accuracy'])
    return chosen, {str(k): v for k, v in scores.items()}


def run(data, cache, output, routing, reserve):
    action_path = data/'dialog_acts.json'
    revision = json.loads((data/'revision.json').read_bytes())['sha']
    if revision != DATA_REVISION:
        raise ValueError('Use the official pinned MultiWOZ commit')
    act_annotations = json.loads(action_path.read_bytes())
    domains = read_schema(data)
    train, t_texts, t_emb, t_info = load_split(data, cache, 'train', act_annotations, domains)
    dev, d_texts, d_emb, d_info = load_split(data, cache, 'dev', act_annotations, domains)
    labels = action_labels(train, domains)
    channels, log_stats = fit_channels(train, domains)
    matrix, vectorizer = text_matrix(t_texts, t_emb)
    heads = train_heads(matrix, labels)
    print('reader frozen', len(train), len(labels), labels_report(labels, domains), log_stats, flush=True)
    setting, development = tune(dev, d_texts, d_emb, heads, vectorizer, channels, domains, routing)
    lexical, _ = text_matrix(t_texts, None, vectorizer)
    lexical_heads = train_heads(lexical, labels)
    d_lexical, _ = text_matrix(d_texts, None, vectorizer)
    lexical_predictions = predict_heads(lexical_heads, d_lexical, domains)
    adjusted, scale = route(dev, lexical_predictions, domains, routing, setting)
    lexical_quality = reader_quality(evaluate(dev, adjusted, channels, domains, (0.,), scale)[0.])
    print('dev selection frozen', setting, 'lexical dev control', lexical_quality, flush=True)
    seen = {d.key for d in train}
    if seen & {d.key for d in dev}:
        raise ValueError('Training and development share dialogue IDs')
    seen.update(d.key for d in dev)
    partitions = {}
    for split in ('test', 'reserve') if reserve else ('test',):
        test, e_texts, e_emb, e_info = load_split(data, cache, split, act_annotations, domains)
        if seen & {d.key for d in test}:
            raise ValueError('An original dialogue occurs in multiple partitions')
        seen.update(d.key for d in test)
        if len({m['weights'] for m in (t_info, d_info, e_info)}) != 1:
            raise ValueError('Transformer snapshot differs across partitions')
        matrix, _ = text_matrix(e_texts, e_emb, vectorizer)
        predictions = predict_heads(heads, matrix, domains)
        adjusted, scale = route(test, predictions, domains, routing, setting)
        results = evaluate(test, adjusted, channels, domains, RATES, scale)
        summaries = {}
        for rate, rows in results.items():
            scenarios = {'all': rows, 'has_log': [r for r in rows if r['fields']],
                         'competing': [r for r in rows if r['fields'] >= 2],
                         'copy_cue_with_log': [r for r in rows if r['fields'] and r['copy_cue']]}
            summaries[str(rate)] = {name: summarize(cohort) for name, cohort in scenarios.items()}
            frame = summaries[str(rate)]['competing']
            print(split, rate, frame['frames'], frame['accuracy'], frame['contrasts'], frame['activities'], flush=True)
        partitions[split] = {'dataset': e_info, 'reader_quality': reader_quality(results[0.]), 'results': summaries,
                             'records': {str(r): rows for r, rows in results.items()}}
    sources = ('edit_closure_multiwoz.py', 'edit_closure_multiwoz_reader.py', 'edit_closure_linked.py',
               'edit_closure_noisy_dialogue.py', 'edit_closure_value.py')
    atomic_json(output, {'dataset_commit': revision, 'dataset': {'train': t_info, 'dev': d_info,
                                                                 'acts_sha': sha(action_path), 'schema_sha': sha(data/'schema.json')},
                         'model_revision': MODEL_REVISION, 'groups': GROUPS, 'vocabularies': domains,
                         'copy_routing': routing, 'copy_setting': setting, 'copy_scale_dev': development,
                         'lexical_dev': lexical_quality, 'train_action_counts': labels_report(labels, domains),
                         'train_log_agreement': log_stats, 'train_dialogues': len(train),
                         'seeds': SEEDS, 'partitions': partitions,
                         'sources': {name: sha(Path(__file__).with_name(name)) for name in sources}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--routing', choices=('original', 'gated'), default='original')
    parser.add_argument('--reserve', action='store_true')
    args = parser.parse_args()
    run(args.data, args.cache, args.output, args.routing, args.reserve)
