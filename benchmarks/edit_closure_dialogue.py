"""Matched, causal observation budgets on Schema-Guided Dialogue categorical state."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import re

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import Ridge, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_json, sha
from .edit_closure_value import advance, compose, observation_value, posterior_after_read


ALGORITHMS = ('greedy', 'belief', 'random', 'entropy', 'myopic', 'lookahead')
DELAYED = ('belief', 'random', 'recent', 'anchor_entropy', 'current_entropy', 'lookahead', 'positive_value')
LEARNED = ('calibrated', 'learned_control')
NO_VALUE, ANY = '', 'dontcare'
NUMBER_WORDS = ('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight',
                'nine', 'ten', 'eleven', 'twelve')
TOKEN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Turn:
    user: str
    system: str
    earlier_call: dict[str, str]
    reference: tuple[int, ...]


@dataclass(frozen=True)
class Dialogue:
    key: str
    cluster: str
    service: str
    slots: tuple[str, ...]
    domains: tuple[tuple[str, ...], ...]
    turns: tuple[Turn, ...]


def read_split(directory, multi=False):
    files = sorted(directory.glob('dialogues_*.json'))
    if not files:
        raise ValueError(f'Missing dialogue shards in {directory}')
    schema = {}
    for entry in json.loads((directory / 'schema.json').read_bytes()):
        schema[entry['service_name']] = {
            s['name']: tuple(dict.fromkeys([NO_VALUE, ANY, *[v.casefold() for v in s['possible_values']]]))
            for s in entry['slots'] if s['is_categorical']
        }

    dialogues = []
    calls_agree = calls_total = 0
    for path in files:
        for raw in json.loads(path.read_bytes()):
            if (len(raw['services']) > 1) != multi:
                continue
            system = ''
            turns = {s: [] for s in raw['services'] if schema[s]}
            pending = dict.fromkeys(turns)
            for step in raw['turns']:
                is_system = step['speaker'] == 'SYSTEM'
                for frame in step['frames']:
                    service = frame['service']
                    if service not in turns:
                        continue
                    specification = schema[service]
                    if is_system:
                        payload = {k: v.casefold() for k, v in frame.get('service_call', {}).get('parameters', {}).items()
                                   if k in specification}
                        if payload and not turns[service]:
                            raise ValueError('An API observation has no earlier predicted user state')
                        # Multiple calls can arrive while the same service state is suspended.
                        if payload:
                            pending[service] = {**(pending[service] or {}), **payload}
                        for name, value in payload.items():
                            index = list(specification).index(name)
                            calls_total += 1
                            calls_agree += specification[name][turns[service][-1].reference[index]] == value
                        continue
                    raw_values = frame['state']['slot_values']
                    state = []
                    for name, domain in specification.items():
                        vals = raw_values.get(name, [NO_VALUE])
                        if len(vals) != 1:
                            raise ValueError('Expected a singleton categorical annotation')
                        state.append(domain.index(vals[0].casefold()))
                    turns[service].append(Turn(step['utterance'], system, pending[service] or {}, tuple(state)))
                    pending[service] = None
                system = step['utterance'] if is_system else ''
            for service, trajectory in turns.items():
                if trajectory:
                    slots = schema[service]
                    base = raw['dialogue_id']
                    dialogues.append(Dialogue(f'{base}:{service}' if multi else base, base, service,
                                              tuple(slots), tuple(slots.values()), tuple(trajectory)))
    if len({d.key for d in dialogues}) != len(dialogues):
        raise ValueError('Duplicate dialogue identifier')
    return dialogues, set(schema), {'call_fields_matching_previous_label': calls_agree, 'call_fields': calls_total,
                                    'files': {p.name: sha(p) for p in [directory / 'schema.json', *files]}}


def mentions(words, value):
    if not value or value == ANY:
        return ()
    forms = [tuple(TOKEN.findall(value))]
    if value.isdigit() and int(value) < len(NUMBER_WORDS):
        forms.append((NUMBER_WORDS[int(value)],))
    result = set()
    for form in forms:
        if form:
            result.update(i for i in range(len(words)-len(form)+1) if words[i:i+len(form)] == form)
    return tuple(sorted(result))


def features(user, system, slot, domain):
    user = tuple(TOKEN.findall(user.casefold()))
    system = tuple(TOKEN.findall(system.casefold()))
    slot_tokens = TOKEN.findall(slot)
    matching = {value: (mentions(user, value), mentions(system, value)) for value in domain}
    user_values = sum(bool(positions) for positions, _ in matching.values())
    system_values = sum(bool(positions) for _, positions in matching.values())
    # Action 0 carries over; action j+1 writes the j-th domain value.
    for action, value in enumerate((NO_VALUE, *domain)):
        kind = 'keep' if action == 0 else 'erase' if value == NO_VALUE else 'any' if value == ANY else 'write'
        seen_user, seen_system = matching[value]
        group = {kind: 1., f'{kind}:slot:{slot}': 1., f'{kind}:u_values': float(user_values),
                 f'{kind}:s_values': float(system_values), f'{kind}:match_user': float(bool(seen_user)),
                 f'{kind}:match_system': float(bool(seen_system))}
        for side, words in (('u', user), ('s', system)):
            group.update({f'{kind}:{side}:{w}': 1. for w in words})
            group.update({f'{kind}:{side}:{a}_{b}': 1. for a, b in zip(words, words[1:])})
        for token in slot_tokens:
            group[f'{kind}:slot_token:{token}'] = 1.
        if kind == 'write':
            group[f'value:{value}'] = 1.
            for token in slot_tokens:
                group[f'value:{value}:slot_token:{token}'] = 1.
            for side, words, found in (('u', user, seen_user), ('s', system, seen_system)):
                for i in found:
                    for token in words[max(0, i-2):i+3]:
                        if token != value:
                            group[f'{side}:matched_near:{token}'] = 1.
                if value in ('true', 'false'):
                    group.update({f'{side}:boolean:{value}:{token}': 1. for token in words})
        yield group


def rows(dialogues, labels=None):
    for dialogue in dialogues:
        previous = (0,) * len(dialogue.slots)
        for turn in dialogue.turns:
            for i, (slot, domain) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True)):
                if labels is not None:
                    action = 0 if turn.reference[i] == previous[i] else 1 + turn.reference[i]
                    labels.extend(int(index == action) for index in range(len(domain) + 1))
                yield from features(turn.user, turn.system, slot, domain)
            if labels is not None:
                previous = turn.reference


def fit_reader(dialogues):
    labels = []
    hasher = FeatureHasher(n_features=2**18, input_type='dict', dtype=np.float32)
    matrix = hasher.transform(rows(dialogues, labels))
    model = SGDClassifier(loss='log_loss', alpha=0.00001, random_state=17, max_iter=25, tol=0.001)
    model.fit(matrix, labels)
    return hasher, model, {'candidate_rows': len(labels), 'slot_updates': int(sum(labels)),
                           'dialogues': len(dialogues), 'fit_iterations': int(model.n_iter_)}


def plans(dialogues, hasher, model):
    logits = model.decision_function(hasher.transform(rows(dialogues)))
    offset = 0
    for dialogue in dialogues:
        turn_plans = []
        for _ in dialogue.turns:
            edits = []
            for domain in dialogue.domains:
                end = offset + 1 + len(domain)
                scores = logits[offset:end]
                weights = np.exp(scores - scores.max()).astype(np.float64)
                weights /= weights.sum()
                edits.append((float(weights[0]), weights[1:]))
                offset = end
            turn_plans.append(tuple(edits))
        yield dialogue, turn_plans
    if offset != len(logits):
        raise ValueError('Candidate feature layout disagrees with slot domains')


def choose(policy, prior, updates, available, seed):
    if not available or policy in ('greedy', 'belief'):
        return None
    if policy == 'random':
        return random.Random(seed).choice(available)
    if policy == 'myopic':
        return min(available, key=lambda i: float(prior[i].max()))
    if policy == 'entropy':
        def entropy(i):
            p = prior[i][prior[i] > 0]
            return float(-p @ np.log(p))
        return max(available, key=entropy)
    return max(available, key=lambda i: observation_value(prior[i], *updates[i]))


def predict(slots, domains, call_history, turn_plans, dialogue_seed):
    """At each turn the chooser sees field names before reading one earlier API value."""
    results = {policy: [] for policy in ALGORITHMS}
    current = {policy: [np.eye(1, len(d), dtype=np.float64)[0] for d in domains]
               for policy in ALGORITHMS}
    for step, (payload, updates) in enumerate(zip(call_history, turn_plans, strict=True)):
        available = [i for i, name in enumerate(slots) if name in payload]
        for policy, prior in current.items():
            chosen = choose(policy, prior, updates, available, f'{dialogue_seed}:{step}')
            after = []
            for i, ((keep, writes), p) in enumerate(zip(updates, prior, strict=True)):
                if policy == 'greedy':
                    index = int(np.argmax(np.r_[keep, writes]))
                    next_p = p if index == 0 else posterior_after_read(len(p), index-1, 1., np.zeros_like(p))
                elif i == chosen:
                    value = domains[i].index(payload[slots[i]])
                    next_p = posterior_after_read(len(p), value, keep, writes)
                else:
                    next_p = advance(p, keep, writes)
                after.append(next_p)
            current[policy] = after
            answer = tuple(int(np.argmax(p)) for p in after)
            confidence = float(np.prod([p.max() for p in after]))
            results[policy].append({'answer': answer, 'confidence': confidence,
                                    'observation': slots[chosen] if chosen is not None else None})
    return results


def evaluate(dialogues, hasher, model, seen):
    output = []
    for dialogue, edits in plans(dialogues, hasher, model):
        pred = predict(dialogue.slots, dialogue.domains, [t.earlier_call for t in dialogue.turns], edits, dialogue.key)
        for step, turn in enumerate(dialogue.turns):
            user = tuple(TOKEN.findall(turn.user.casefold()))
            conflict = any(sum(bool(mentions(user, value)) for value in d) > 1 for d in dialogue.domains)
            output.append({
                'dialogue': dialogue.key, 'service': dialogue.service, 'seen_service': dialogue.service in seen,
                'turn': step, 'available': sorted(turn.earlier_call), 'conflicting_mentions': conflict,
                'reference': turn.reference, 'predictions': {k: v[step] for k, v in pred.items()},
            })
    return output


def counts(records, policies=ALGORITHMS):
    return {policy: {'exact': sum(r['predictions'][policy]['answer'] == r['reference'] for r in records),
                     'observations': sum(r['predictions'][policy]['observation'] is not None for r in records)}
            for policy in policies}


def paired_interval(records, control, treatment='lookahead'):
    clusters = defaultdict(lambda: [0, 0])
    for row in records:
        ref = row['reference']
        delta = int(row['predictions'][treatment]['answer'] == ref) - int(row['predictions'][control]['answer'] == ref)
        cluster = clusters[row['dialogue']]
        cluster[0] += delta
        cluster[1] += 1
    data = np.array([clusters[key] for key in sorted(clusters)])
    if not len(data):
        return None
    rng = np.random.default_rng(1701)
    chosen = rng.integers(len(data), size=(3000, len(data)))
    sampled = data[chosen].sum(axis=1)
    delta = sampled[:, 0] / sampled[:, 1]
    return {'treatment': treatment, 'control': control, 'dialogues': len(data), 'difference': float(data[:,0].sum()/len(records)),
            'interval': np.quantile(delta, (.025, .975)).tolist(), 'resamples': len(delta)}


def report(records):
    subsets = {'all': records, 'multiple_fields': [r for r in records if len(r['available']) >= 2],
               'unseen_service': [r for r in records if not r['seen_service']],
               'conflicting_mentions': [r for r in records if r['conflicting_mentions']]}
    return {name: {'turns': len(data), 'scores': counts(data),
                   'paired': [paired_interval(data, p) for p in ('random', 'entropy', 'myopic')]}
            for name, data in subsets.items()}


def delayed_snapshots(slots, domains, calls, turn_plans):
    prior = [np.eye(1, len(d), dtype=np.float64)[0] for d in domains]
    anchors = {}
    for t, (payload, updates) in enumerate(zip(calls, turn_plans, strict=True)):
        for i, name in enumerate(slots):
            if name in payload:
                anchors[i] = (t, prior[i], 1., np.zeros_like(prior[i]))
        for i, (time, at_anchor, keep, writes) in anchors.items():
            next_keep, next_writes = compose(keep, writes, *updates[i])
            anchors[i] = (time, at_anchor, next_keep, next_writes)
        posterior = [advance(p, *update) for p, update in zip(prior, updates, strict=True)]
        yield t, anchors, posterior
        prior = posterior


def uncertainty(p):
    active = p[p > 0]
    return float(-active @ np.log(active))


def utility_inputs(t, anchor, current, joint_confidence):
    time, prior, keep, writes = anchor
    gain = observation_value(prior, keep, writes)
    return (gain, keep, gain*keep, joint_confidence, float(prior.max()), float(current.max()),
            uncertainty(prior), uncertainty(current), np.log1p(t-time), np.log(len(prior)),
            float(prior.argmax() == current.argmax()))


def control_inputs(features):
    """Use the same number of features without the composed update or its query gain."""
    common = features[3:]
    _, prior_max, current_max, prior_entropy, current_entropy, lag, _, _ = common
    return (abs(prior_max-current_max), prior_entropy*current_entropy, lag*current_entropy, *common)


def fit_utility(dev, hasher, model):
    features, targets = [], []
    for dialogue, edits in plans(dev, hasher, model):
        calls = [t.earlier_call for t in dialogue.turns]
        for t, anchors, posterior in delayed_snapshots(dialogue.slots, dialogue.domains, calls, edits):
            if len(anchors) < 2:
                continue
            answer = [int(p.argmax()) for p in posterior]
            confidence = float(np.prod([p.max() for p in posterior]))
            ref = dialogue.turns[t].reference
            for i, anchor in anchors.items():
                time, _, keep, writes = anchor
                value = dialogue.domains[i].index(calls[time][dialogue.slots[i]])
                read_answer = int(posterior_after_read(len(posterior[i]), value, keep, writes).argmax())
                changed = answer.copy()
                changed[i] = read_answer
                features.append(utility_inputs(t, anchor, posterior[i], confidence))
                targets.append(int(tuple(changed) == ref)-int(tuple(answer) == ref))
    fitted = {}
    for name, design in [('calibrated', features), ('learned_control', [control_inputs(x) for x in features])]:
        regressor = make_pipeline(StandardScaler(), Ridge(alpha=20.))
        fitted[name] = regressor.fit(design, targets)
    return fitted, {'calibration_split': 'dev single-service', 'candidate_outcomes': len(targets),
                    'positive': targets.count(1), 'negative': targets.count(-1), 'features_per_policy': len(features[0]),
                    'ridge_alpha': 20., 'coefficients': {name: model[-1].coef_.tolist() for name, model in fitted.items()}}


def delayed_predictions(slots, domains, calls, turn_plans, seed, utility=None):
    """Independently choose at most one previous API field for each prefix query."""
    policies = (*DELAYED, *LEARNED) if utility is not None else DELAYED
    for t, anchors, posterior in delayed_snapshots(slots, domains, calls, turn_plans):
        available = sorted(anchors)
        base_answer = tuple(int(np.argmax(p)) for p in posterior)
        base_confidence = float(np.prod([p.max() for p in posterior]))
        choices = dict.fromkeys(policies)
        if available:
            values = {i: observation_value(*anchors[i][1:]) for i in available}
            best = max(available, key=values.get)
            choices.update(random=random.Random(f'delayed:{seed}:{t}').choice(available),
                           recent=max(available, key=lambda i: (anchors[i][0], uncertainty(posterior[i]))),
                           anchor_entropy=max(available, key=lambda i: uncertainty(anchors[i][1])),
                           current_entropy=max(available, key=lambda i: uncertainty(posterior[i])),
                           lookahead=best, positive_value=best if values[best] > 1e-12 else None)
            if utility is not None:
                features = [utility_inputs(t, anchors[i], posterior[i], base_confidence) for i in available]
                for name, design in [('calibrated', features), ('learned_control', [control_inputs(x) for x in features])]:
                    choices[name] = available[int(utility[name].predict(design).argmax())]
        predictions = {}
        for policy, i in choices.items():
            if i is None:
                predictions[policy] = {'answer': base_answer, 'confidence': base_confidence, 'observation': None}
                continue
            time, _, keep, writes = anchors[i]
            # Only this field value is accessed. The policies receive the same field names and timestamps.
            observed = domains[i].index(calls[time][slots[i]])
            conditioned = posterior_after_read(len(posterior[i]), observed, keep, writes)
            answer = list(base_answer)
            answer[i] = int(conditioned.argmax())
            predictions[policy] = {'answer': tuple(answer),
                                   'confidence': float(base_confidence * conditioned.max() / posterior[i].max()),
                                   'observation': slots[i], 'lag': t-time+1}
        yield {'turn': t, 'available': [slots[i] for i in available], 'predictions': predictions,
               'max_lag': max((t-anchors[i][0]+1 for i in available), default=0),
               'min_survival': min((anchors[i][2] for i in available), default=1.)}


def evaluate_delayed(dialogues, hasher, model, seen, utility=None):
    output = []
    for dialogue, edits in plans(dialogues, hasher, model):
        call_history = [t.earlier_call for t in dialogue.turns]
        predictions = delayed_predictions(dialogue.slots, dialogue.domains, call_history, edits, dialogue.key, utility)
        for turn, row in zip(dialogue.turns, predictions, strict=True):
            output.append({**row, 'dialogue': dialogue.cluster, 'service': dialogue.service,
                           'seen_service': dialogue.service in seen, 'reference': turn.reference})
    return output


def report_delayed(records, calibrated=False):
    subsets = {
        'all': records,
        'multiple_fields': [r for r in records if len(r['available']) >= 2],
        'multiple_with_older_field': [r for r in records if len(r['available']) >= 2 and r['max_lag'] > 1],
        'multiple_with_low_survival': [r for r in records if len(r['available']) >= 2 and r['min_survival'] < .5],
        'unseen_service': [r for r in records if not r['seen_service']],
    }
    policies = (*DELAYED, *LEARNED) if calibrated else DELAYED
    return {name: {'turns': len(rows), 'scores': counts(rows, policies),
                   'paired': [paired_interval(rows, p, method) for p in ('random', 'recent', 'anchor_entropy', 'current_entropy', 'learned_control')
                              for method in ('lookahead', 'calibrated') if method in policies and p in policies]}
            for name, rows in subsets.items()}


def run(args):
    train, seen, train_manifest = read_split(args.data / 'train')
    dev, _, dev_manifest = read_split(args.data / 'dev')
    test, _, test_manifest = read_split(args.data / 'test', multi=args.transfer)
    train_fingerprints = {sha256('\n'.join(f'{t.system}\n{t.user}' for t in d.turns).encode()).hexdigest()
                          for d in train}
    if any(sha256('\n'.join(f'{t.system}\n{t.user}' for t in d.turns).encode()).hexdigest()
           in train_fingerprints for d in [*dev, *test]):
        raise ValueError('A complete evaluation conversation repeats training text')
    hasher, model, training = fit_reader(train)
    print({'training': training}, flush=True)
    output = {}
    utility, calibration = fit_utility(dev, hasher, model) if args.transfer else (None, None)
    for name, split in [('dev', dev), ('test', test)]:
        result = evaluate_delayed(split, hasher, model, seen, utility) if args.delayed else evaluate(split, hasher, model, seen)
        summary = report_delayed(result, utility is not None) if args.delayed else report(result)
        print(name, {k: {'turns': v['turns'], 'scores': v['scores']} for k, v in summary.items()}, flush=True)
        output[name] = {'summary': summary, 'records': result}
    atomic_json(args.output, {'dataset_revision': (args.data / 'REVISION').read_text().strip(),
                              'delayed': args.delayed,
                              'multi_service_test': args.transfer, 'calibration': calibration,
                              'manifests': {'train': train_manifest, 'dev': dev_manifest, 'test': test_manifest},
                              'training': training, 'results': output,
                              'sources': {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name('edit_closure_value.py'))}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--delayed', action='store_true')
    parser.add_argument('--transfer', action='store_true')
    args = parser.parse_args()
    if args.transfer and not args.delayed:
        parser.error('--transfer requires --delayed')
    run(args)
