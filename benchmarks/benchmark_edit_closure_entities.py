"""One historical read for exact venue/taxi state, using immutable COPY bindings."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path

import joblib
import numpy as np
from scipy.special import xlogy

from experiments.io import atomic_json, sha
from .edit_closure_entities import BindingPolicy, COPY, SLOTS, VENUES, learn_vocabulary, load, state_plans, training_labels
from .edit_closure_multiwoz import actual_draw
from .edit_closure_multiwoz_reader import DATA_REVISION, raw_split, train_heads
from .edit_closure_noisy_dialogue import SEEDS


RATES = (0., .10, .25, .40)
STRENGTHS = (.45, .7, .9)
POLICIES = {'original': BindingPolicy(), 'align': BindingPolicy(align=True),
            'attach': BindingPolicy(align=True, fill=True), 'directions': BindingPolicy(True, True, True),
            'earlier_edit': BindingPolicy(True, True, True, .65), 'earliest_edit': BindingPolicy(True, True, True, .35)}
METHODS = ('joint', 'independent', 'ec2', 'mi', 'same_read_local', 'full_replay')


@dataclass(frozen=True)
class Observation:
    key: tuple
    domain: tuple
    before: str
    output: tuple
    consumers: tuple
    criteria: tuple
    keep_unknown: bool = False


def prior(field, vocab, strength):
    values = tuple(vocab)
    counts = np.array([vocab[v] for v in values], dtype=float)
    original = np.sqrt(counts+1)
    original /= original.sum()
    if field.text_mentions:
        guesses, weight = field.text_mentions, strength
    else:
        guesses, weight = field.recent_text, .35
    if guesses:
        informs = np.asarray([v in guesses for v in values], dtype=float)
        original = (1.-weight)*original+weight*informs/informs.sum()
    return values, original


def predict(state, fields, candidates, rate):
    live = {key for key in state if isinstance(key, tuple)}
    mode = {key: fields[key][0][fields[key][1].argmax()] for key in live}
    initial = tuple(mode[s] if isinstance(s, tuple) else (s or '') for s in state)
    norms = {key: float(fields[key][1]@fields[key][1]) for key in live}
    total_norm = prod(norms.values())
    observations = []
    for key in candidates:
        values, p = fields[key]
        q, retain = rate/len(p), 1.-rate
        mass = q+retain*p
        users = tuple(i for i, var in enumerate(state) if var == key)
        mode_index = int(np.argmax(p))
        diagonal = (q+retain)*p
        background = q*p[mode_index]
        indices = np.arange(len(p))
        pick = (diagonal > background) | ((diagonal == background) & (indices < mode_index))
        top = np.where(pick, indices, mode_index)
        gain = np.maximum(diagonal, background).sum()/p[mode_index] if users else 1.
        if users:
            norm = q*q*norms[key] + (2*q*retain+retain*retain)*p*p
            remainder = float(.5*(mass@(mass**2-norm*total_norm/norms[key])))
            joint_log = (len(p)-1)*xlogy(q*p, q*p).sum()+xlogy(diagonal, diagonal).sum()
            mi = float(joint_log-xlogy(mass, mass).sum()-xlogy(p, p).sum())
        else:
            remainder = float(.5*(1-total_norm)*np.sum(mass**3))
            mi = 0.
        observations.append(Observation(key, values, values[mode_index], tuple(values[j] for j in top), users,
                                        (float(gain), -remainder, mi)))
    return initial, observations


def select(observations, public):
    if not observations:
        return {}
    def prefer(item, measure):
        return item.criteria[measure], len(item.consumers) if measure == 0 else 0, public[item.key].timestamp

    joint = max(observations, key=lambda item: prefer(item, 0))
    independent = max(observations, key=lambda item: (item.criteria[0], public[item.key].timestamp))
    return {'joint': joint, 'independent': independent,
            'ec2': max(observations, key=lambda item: prefer(item, 1)),
            'mi': max(observations, key=lambda item: prefer(item, 2)), 'same_read_local': joint, 'full_replay': joint}


def replay_value(events, initial_values, target, value):
    """Re-execute the original frozen edit program with one historical value resolved."""
    replayed = [None]*len(SLOTS)
    for commands in events:
        for command in commands:
            command.apply(replayed)
    return tuple((value if k == target else initial_values[k]) if isinstance(k, tuple) else (k or '') for k in replayed)


def outcomes(initial, target, hidden, observation, rate, dialogue):
    value = hidden[observation.key]
    domain = observation.domain
    true = domain.index(value) if value in domain else len(domain)
    decoded = (*observation.output, observation.before if observation.keep_unknown else value)
    allowed = np.asarray([[v in t for v in decoded] for t in target])
    joint = allowed[list(observation.consumers)].all(axis=0) if observation.consumers else np.ones(len(decoded), dtype=bool)
    base_correct = np.array([v in t for v, t in zip(initial, target, strict=True)])
    outside = [i for i in range(len(SLOTS)) if i not in observation.consumers]
    joint &= base_correct[outside].all()
    local = np.full(len(decoded), base_correct.all())
    if observation.consumers:
        i = observation.consumers[0]
        local = allowed[i] & np.delete(base_correct, i).all()
    sampled = [actual_draw(dialogue, observation.key, true, len(domain), rate, seed) for seed in SEEDS]
    def summarize(result):
        return float((1-rate)*result[true]+rate*result[:-1].mean()), result[sampled].astype(int).tolist()
    return summarize(joint), summarize(local), int(base_correct.sum())


def evaluate(dialogues, matrix, heads, vocabularies, rates, strength, policy=BindingPolicy(),
             programs=None, fixed_window=False, predictor=None):
    output = {r: [] for r in rates}
    transcript = defaultdict(list)
    priors = {d.key: {key: prior(f, vocabularies[f.domain], strength) for key, f in d.public.items()} for d in dialogues}
    stream = state_plans(dialogues, matrix, heads, policy) if programs is None else programs
    for d, turn, state, planned, program in stream:
        past = transcript[d.key]
        past.append(program)
        sources = tuple(key for group in turn.log_keys for key in group)
        # Older bound fields remain available even after a newer offer arrives.
        keys = sources if fixed_window else tuple(dict.fromkeys((*sources, *(s for s in state if isinstance(s, tuple)))))
        if any(t >= turn.timestamp for _, t in keys):
            raise ValueError('Evidence must precede the scored prefix')
        for rate in rates:
            if predictor is None:
                initial, choices = predict(state, priors[d.key], keys, rate)
            else:
                initial, choices = predictor(state, priors[d.key], keys, rate, d.public, turn)
            selected = select(choices, d.public)
            base = int(all(v in t for v, t in zip(initial, turn.reference, strict=True)))
            expected = dict.fromkeys(METHODS, float(base))
            sampled = {method: [base]*len(SEEDS) for method in METHODS}
            decisions = {}
            multi_fix = 0.
            all_choices = {o.key: outcomes(initial, turn.reference, d.hidden, o, rate, d.key) for o in choices}
            for method, proposal in selected.items():
                joint, independent, before = all_choices[proposal.key]
                expected[method], sampled[method] = independent if method in ('independent', 'same_read_local') else joint
                decisions[method] = proposal.key
                if method == 'joint' and before <= len(SLOTS)-2:
                    multi_fix = joint[0]
            if selected:
                same = selected['joint']
                values = {k: priors[d.key][k][0][priors[d.key][k][1].argmax()] for k in state if isinstance(k, tuple)}
                visible = d.hidden[same.key]
                if visible in same.domain:
                    visible = same.output[same.domain.index(visible)]
                elif same.keep_unknown:
                    visible = same.before
                composed = tuple(visible if s == same.key else v for s, v in zip(state, initial, strict=True))
                if replay_value(past, values, same.key, visible) != composed:
                    raise ValueError('Full replay disagrees with the composed binding map')
            explicit = [(i, SLOTS.index(source)) for i, source in enumerate(turn.explicit)
                        if i >= len(VENUES) and source in SLOTS[:len(VENUES)]]
            output[rate].append({'dialogue': d.key, 'turn': turn.timestamp, 'public_taxi': turn.taxi_seen,
                                 'official_copy': len(explicit), 'explicit_routes_correct': sum(planned[i] == COPY+j for i, j in explicit),
                                 'copy_actions': sum(p >= COPY for p in planned[len(VENUES):]),
                                 'pickup_annotations': int(any(i == len(VENUES) for i, _ in explicit)),
                                 'pickup_correct': sum(i == len(VENUES) and planned[i] == COPY+j for i, j in explicit),
                                 'candidates': len(keys), 'expected': expected, 'sampled': sampled, 'decisions': decisions,
                                 'no_read': base, 'two_or_more_repaired': multi_fix,
                                 'live_shared_binding': bool(selected and any(len(o.consumers) > 1 for o in choices)),
                                 'read_shared_binding': bool(selected and len(selected['joint'].consumers) > 1),
                                 'selected_consumers': list(selected['joint'].consumers) if selected else [],
                                 'oracle_read': max((v[0][0] for v in all_choices.values()), default=base),
                                 'full_replay_work': sum(map(len, past)) if selected else 0,
                                 'closed_update_work': len(selected['joint'].consumers) if selected else 0})
    return output


def summarize(rows):
    if not rows:
        return {'frames': 0}
    controls = ('independent', 'ec2', 'mi', 'same_read_local')
    grouped = defaultdict(lambda: np.zeros(len(controls)+1))
    for row in rows:
        if set(row['decisions']) != (set(METHODS) if row['candidates'] else set()):
            raise ValueError('One read required of each method in each readable prefix')
        bucket = grouped[row['dialogue']]
        bucket[0] += 1
        bucket[1:] += [row['expected']['joint']-row['expected'][m] for m in controls]
    array = np.asarray([grouped[k] for k in sorted(grouped)])
    rng = np.random.default_rng(413)
    resampled = np.vstack([array[rng.integers(len(array), size=(200, len(array)))].sum(axis=1) for _ in range(25)])
    paired = {m: {'difference': float(array[:, i+1].sum()/len(rows)),
                  'ci95': np.quantile(resampled[:, i+1]/resampled[:, 0], [.025, .975]).tolist(),
                  'adjusted_ci95': np.quantile(resampled[:, i+1]/resampled[:, 0],
                                               [.025/(len(controls)*len(RATES)), 1-.025/(len(controls)*len(RATES))]).tolist()}
              for i, m in enumerate(controls)}
    return {'frames': len(rows), 'dialogues': len(grouped), 'reads': sum(bool(r['candidates']) for r in rows),
            'expected': {m: float(np.mean([r['expected'][m] for r in rows])) for m in METHODS},
            'sampled': {m: np.mean([r['sampled'][m] for r in rows], axis=0).tolist() for m in METHODS},
            'no_read': float(np.mean([r['no_read'] for r in rows])),
            'oracle_read': float(np.mean([r['oracle_read'] for r in rows])), 'contrasts': paired,
            'joint_repairs': sum(r['two_or_more_repaired'] for r in rows),
            **{name: sum(r[name] for r in rows) for name in ('live_shared_binding', 'read_shared_binding', 'official_copy',
                                                            'explicit_routes_correct', 'full_replay_work', 'closed_update_work')}}


def run(data, cache, original, output):
    revision = json.loads((data/'revision.json').read_bytes())['sha']
    if revision != DATA_REVISION:
        raise ValueError('MultiWOZ revision differs from the fixed protocol')
    training, _ = raw_split(data, 'train')
    actions = json.loads((data/'dialog_acts.json').read_bytes())
    vectorizer = joblib.load(original)['vectorizer']
    lexical, places = learn_vocabulary(training, actions)
    train, features, train_info = load(data, cache, 'train', actions, lexical, places, vectorizer)
    labels = training_labels(train)
    heads = train_heads(features, labels)
    print('fitted routing heads', len(train), len(labels), [len(v) for v in lexical], flush=True)
    dev, features, dev_info = load(data, cache, 'dev', actions, lexical, places, vectorizer)
    strengths = {}
    for strength in STRENGTHS:
        replay = evaluate(dev, features, heads, lexical, (.25,), strength)[.25]
        strengths[strength] = summarize([r for r in replay if r['public_taxi'] and r['candidates'] >= 2])
        print('dev', strength, strengths[strength]['frames'], strengths[strength]['expected'], flush=True)
    strength = max(STRENGTHS, key=lambda a: strengths[a]['expected']['joint'])
    development = {}
    for name, policy in POLICIES.items():
        replay = evaluate(dev, features, heads, lexical, (.25,), strength, policy)[.25]
        development[name] = summarize([r for r in replay if r['public_taxi'] and r['candidates'] >= 2])
        print('dev policy', name, {k: development[name][k] for k in ('expected', 'no_read', 'oracle_read', 'joint_repairs', 'live_shared_binding')}, flush=True)
    chosen = max(POLICIES, key=lambda a: development[a]['expected']['joint'])
    print('frozen strength and binding policy', strength, chosen, flush=True)
    results = {}
    for split in ('test', 'fresh'):
        test, features, manifest = load(data, cache, split, actions, lexical, places, vectorizer)
        if len({train_info['weight_sha'], dev_info['weight_sha'], manifest['weight_sha']}) != 1:
            raise ValueError('Text encoder differs across splits')
        all_summaries, records = {}, {}
        for rate, rows in evaluate(test, features, heads, lexical, RATES, strength, POLICIES[chosen]).items():
            public = [r for r in rows if r['public_taxi'] and r['candidates'] >= 2]
            cohorts = {'public_taxi_competing': public, 'explicit_copy_with_history': [r for r in rows if r['official_copy'] and r['candidates']],
                       'all': rows}
            all_summaries[str(rate)] = {name: summarize(view) for name, view in cohorts.items()}
            print(split, rate, {k: (v['frames'], v['expected']) for k, v in all_summaries[str(rate)].items()}, flush=True)
            records[str(rate)] = rows
        results[split] = {'summaries': all_summaries, 'records': records, 'dataset': manifest}
    atomic_json(output, {'data_revision': revision, 'train': train_info, 'dev': dev_info, 'fixed_reader': sha(original),
                         'acts_sha': sha(data/'dialog_acts.json'), 'strength': strength, 'development': strengths,
                         'binding_policy': chosen, 'binding_development': development, 'results': results,
                         'seeds': SEEDS, 'slots': SLOTS, 'domain_sizes': list(map(len, lexical)),
                         'sources': {name: sha(Path(__file__).with_name(name)) for name in (
                             Path(__file__).name, 'edit_closure_entities.py', 'edit_closure_multiwoz_reader.py',
                             'edit_closure_multiwoz.py', 'edit_closure_noisy_dialogue.py')}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.cache, args.reader, args.output)
