"""Budget-matched historical reads with corrupted SGD API logs and held-out error bounds."""
import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import math
from pathlib import Path
import random

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.io import atomic_json, sha
from .edit_closure_dialogue import (
    control_inputs, delayed_snapshots, fit_reader, plans, read_split, uncertainty, utility_inputs,
)


SCENARIOS = (('clean', 0., 'iid'), ('iid10', .10, 'iid'), ('iid25', .25, 'iid'),
             ('iid40', .40, 'iid'), ('burst25', .25, 'burst'), ('shift25', .25, 'shift'))
SEEDS = (17, 41, 73)
METHODS = ('none', 'random', 'recent', 'entropy', 'ec2', 'analytic',
           'learned_control', 'calibrated', 'frozen_clean', 'blind_decoder')
ALPHA = .05


@dataclass(frozen=True)
class Prefix:
    cluster: str
    service: str
    turn: int
    posterior: tuple
    anchors: tuple
    # Ground truth and actual call values are only used for calibration labels and scoring.
    reference: tuple
    fields: tuple


def collect(dialogues, hasher, reader):
    if not dialogues:
        return []
    examples = []
    for dialogue, edits in plans(dialogues, hasher, reader):
        calls = [t.earlier_call for t in dialogue.turns]
        for t, anchors, posterior in delayed_snapshots(dialogue.slots, dialogue.domains, calls, edits):
            entries = tuple(sorted(anchors.items()))
            fields = tuple(dialogue.domains[i].index(calls[anchor[0]][dialogue.slots[i]])
                           for i, anchor in entries)
            if any(value < 2 for value in fields):
                raise ValueError('Noise protocol requires history values in the public categorical vocabulary')
            examples.append(Prefix(dialogue.cluster, dialogue.service, t, tuple(posterior), entries,
                                   dialogue.turns[t].reference, fields))
    return examples


FLOORS = (0., .05, .10, .20, .35, .50, .65, .80, .95, 1.)


def valid_prior(prior, floor):
    """Condition on a listed API field having a reportable value, with a dev-fitted floor."""
    output = np.zeros(len(prior))
    mass = prior[2:].sum()
    uniform = 1 / (len(prior)-2)
    output[2:] = (1-floor)*prior[2:]/mass + floor*uniform if mass else uniform
    return output


def fit_floor(dev):
    # Count each source API field once, even when it is accessible in multiple user prefixes.
    anchors = {}
    for p in dev:
        for y, (i, anchor) in zip(p.fields, p.anchors, strict=True):
            time, prior, _, _ = anchor
            anchors[p.cluster, p.service, time, i] = (prior, y)
    losses = {str(f): -sum(math.log(max(1e-300, valid_prior(p, f)[y])) for p, y in anchors.values())/len(anchors)
              for f in FLOORS}
    chosen = min(FLOORS, key=lambda f: losses[str(f)])
    return chosen, {'labels': len(anchors), 'floor': chosen, 'anchor_nll_by_floor': losses}


def condition(prefix, floor):
    posterior = list(prefix.posterior)
    anchors = []
    for i, (time, prior, keep, writes) in prefix.anchors:
        conditioned = valid_prior(prior, floor)
        posterior[i] = writes+keep*conditioned
        anchors.append((i, (time, conditioned, keep, writes)))
    return replace(prefix, posterior=tuple(posterior), anchors=tuple(anchors))


def joint_readout(prior, keep, writes, rate):
    """Unnormalized [observed value, terminal value] and one label per possible reading."""
    prior = np.asarray(prior)
    weights = np.zeros(len(prior))
    weights[2:] = 1 / (len(prior)-2)
    mass = (1-rate)*prior + rate*weights
    joint = np.outer(mass, writes) + rate*keep*np.outer(weights, prior)
    joint.flat[::len(prior)+1] += (1-rate)*keep*prior
    one_hot_update = np.tile(writes, (len(prior), 1))
    one_hot_update.flat[::len(prior)+1] += keep
    blind = np.argmax(one_hot_update, axis=1)
    aware = np.argmax(joint, axis=1) if rate else blind
    if rate:
        aware[mass == 0] = int(np.argmax(writes+keep*prior))
    return joint, mass, aware, blind


def ec2_remaining(joint, masses, other_squared_norms):
    """Uniform-budget EC2 with terminal-answer classes and noisy observations."""
    edges = .5*(masses**2 - np.sum(joint**2, axis=1)*other_squared_norms)
    return float(masses @ edges)


def design(prefix, rate):
    """Compute ranks and possible answers without reading actual logged values."""
    posterior = prefix.posterior
    peaks = [p.max() for p in posterior]
    confidence = float(np.prod(peaks))
    norms = [p @ p for p in posterior]
    product = float(np.prod(norms))
    features, clean, ranks, decoders = [], [], [], []
    for i, anchor in prefix.anchors:
        _, prior, keep, writes = anchor
        j, mass, aware, blind = joint_readout(prior, keep, writes, rate)
        gain = max(0., float(j.max(axis=1).sum()/peaks[i]-1))
        u = utility_inputs(prefix.turn, anchor, posterior[i], confidence)
        clean.append(u)
        features.append((gain, keep, gain*keep, *u[3:]) if rate else u)
        gain = features[-1][0]
        ranks.append((anchor[0], uncertainty(posterior[i]), -ec2_remaining(j, mass, product/norms[i]), gain))
        decoders.append((aware, blind))
    return features, clean, ranks, decoders


def future_outcomes(prefix, decoders):
    base = tuple(int(p.argmax()) for p in prefix.posterior)
    correct = int(base == prefix.reference)
    aware_outcome, blind_outcome = [], []
    for (i, _), (aware, blind) in zip(prefix.anchors, decoders, strict=True):
        unchanged_ok = all(x == y for j, (x, y) in enumerate(zip(base, prefix.reference, strict=True)) if j != i)
        aware_outcome.append((aware == prefix.reference[i]).astype(float)*unchanged_ok)
        blind_outcome.append((blind == prefix.reference[i]).astype(float)*unchanged_ok)
    return correct, aware_outcome, blind_outcome


def actual_expected(outcomes, true_value, rate, kind):
    """Integrate the prescribed corruption channel after predictions are frozen."""
    if kind == 'shift':
        next_value = 2+(true_value-2+1) % (len(outcomes)-2)
        changed = outcomes[next_value]
    else:
        changed = float(outcomes[2:].mean())
    return float((1-rate)*outcomes[true_value]+rate*changed)


def hash_rng(*parts):
    key = '\x1f'.join(map(str, parts))
    return random.Random(int.from_bytes(sha256(key.encode()).digest(), 'big'))


def reading(prefix, position, count, rate, kind, seed):
    true = prefix.fields[position]
    if not rate:
        return true
    slot, anchor = prefix.anchors[position]
    per_field = hash_rng('noise', seed, prefix.cluster, prefix.service, slot, anchor[0])
    event = hash_rng('burst', seed, prefix.cluster) if kind == 'burst' else per_field
    if event.random() >= rate:
        return true
    if kind == 'shift':
        return 2+(true-2+1) % (count-2)
    return per_field.randrange(2, count)


def regress(features, targets):
    return make_pipeline(StandardScaler(), Ridge(alpha=20.)).fit(features, targets)


def fit(fit_set, rate):
    features, gains = [], []
    for prefix in fit_set:
        if len(prefix.anchors) < 2:
            continue
        x, _, _, decoders = design(prefix, rate)
        base, aware, _ = future_outcomes(prefix, decoders)
        features.extend(x)
        gains.extend(actual_expected(row, y, rate, 'iid')-base for row, y in zip(aware, prefix.fields, strict=True))
    treatment = regress(features, gains)
    control = regress([control_inputs(x) for x in features], gains)
    return treatment, control, {'labels': len(gains), 'features': len(features[0]), 'alpha': 20.}


def upper(values, width, alpha):
    """One-sided empirical Bernstein upper bound for independent bounded samples."""
    data = np.asarray(values, dtype=float)
    if data.size < 2:
        raise ValueError('At least two audit dialogues required')
    log = math.log(2/alpha)
    n = len(data)
    radius = math.sqrt(2*float(data.var(ddof=1))*log/n) + 7*width*log/(3*(n-1))
    return {'n': n, 'mean': float(data.mean()), 'upper': min(width, float(data.mean())+radius)}


def certificate(rows, alpha):
    """One eligible prefix per dialogue, selected independently of API values and correctness."""
    grouped = defaultdict(list)
    for row in rows:
        if row.get('audit') is not None:
            grouped[row['dialogue']].append(row)
    selected = [hash_rng('certificate-selection', 2718, group).choice(items)
                for group, items in sorted(grouped.items())]
    values = [r['audit'] for r in selected]
    terms = {key: upper([v[key] for v in values], width, alpha)
             for key, width in [('chosen_error', 2.), ('max_error', 2.), ('oracle_gap', 1.)]}
    terms['regret_upper'] = min(1., 2*terms['max_error']['upper'], terms['oracle_gap']['upper'])
    terms['sample'] = [[r['dialogue'], r['service'], r['turn']] for r in selected]
    return terms


def predict(prefix, rate, kind, model, control, frozen, capture_audit):
    scores, clean, ranks, decoders = design(prefix, rate)
    row = {'dialogue': prefix.cluster, 'service': prefix.service, 'turn': prefix.turn,
           'fields': len(ranks), 'expected': {}, 'seeds': {}, 'observed_changed': {}}
    if not ranks:
        base = int(tuple(int(p.argmax()) for p in prefix.posterior) == prefix.reference)
        for method in METHODS:
            row['expected'][method] = base
            row['seeds'][method] = [base]*len(SEEDS)
            row['observed_changed'][method] = [0]*len(SEEDS)
        return row
    selection = range(len(ranks))
    estimates = np.clip(model.predict(scores), -1., 1.)
    chosen = {
        'none': None,
        'random': hash_rng('rank-random', prefix.cluster, prefix.service, prefix.turn).randrange(len(ranks)),
        'recent': max(selection, key=lambda i: ranks[i][0:2]),
        'entropy': max(selection, key=lambda i: ranks[i][1]),
        'ec2': max(selection, key=lambda i: ranks[i][2]),
        'analytic': max(selection, key=lambda i: ranks[i][3]),
        'calibrated': int(estimates.argmax()),
        'learned_control': int(np.clip(control.predict([control_inputs(x) for x in scores]), -1., 1.).argmax()),
        'frozen_clean': int(np.clip(frozen.predict(clean), -1., 1.).argmax()),
        'blind_decoder': int(estimates.argmax()),
    }
    base, aware, blind = future_outcomes(prefix, decoders)
    expected = [actual_expected(x, y, rate, kind) for x, y in zip(aware, prefix.fields, strict=True)]
    readings = {i: [reading(prefix, i, len(aware[i]), rate, kind, seed) for seed in SEEDS]
                for i in set(chosen.values())-{None}}
    row['chosen'] = chosen
    for method, i in chosen.items():
        if i is None:
            row['expected'][method] = base
            row['seeds'][method] = [base]*len(SEEDS)
            row['observed_changed'][method] = [0]*len(SEEDS)
            continue
        outcomes = blind[i] if method == 'blind_decoder' else aware[i]
        row['expected'][method] = (actual_expected(outcomes, prefix.fields[i], rate, kind)
                                   if method == 'blind_decoder' else expected[i])
        seen = readings[i]
        row['seeds'][method] = [int(outcomes[val]) for val in seen]
        row['observed_changed'][method] = [int(val != prefix.fields[i]) for val in seen]
    if capture_audit and len(ranks) >= 2:
        index = chosen['calibrated']
        errors = np.abs(estimates-(np.asarray(expected)-base))
        row['audit'] = {'chosen_error': float(errors[index]), 'max_error': float(errors.max()),
                        'oracle_gap': max(base, *expected)-expected[index]}
    return row


def result(rows, draws):
    outcomes = {}
    count = len(rows)
    contrasts = (('calibrated', 'learned_control'), ('calibrated', 'ec2'),
                 ('analytic', 'learned_control'), ('analytic', 'ec2'), ('calibrated', 'blind_decoder'))
    for method in METHODS:
        acc = [r['expected'][method] for r in rows]
        reads = sum(r.get('chosen', {}).get(method) is not None for r in rows)
        if reads != (sum(bool(r['fields']) for r in rows) if method != 'none' else 0):
            raise ValueError('Observed read count differs from the matched budget')
        outcomes[method] = {
            'expected_correct': sum(acc),
            'accuracy': sum(acc)/count,
            'reads': reads,
            'realized_correct': np.sum([r['seeds'][method] for r in rows], axis=0).tolist(),
            'changed_reads': np.sum([r['observed_changed'][method] for r in rows], axis=0).tolist(),
        }
    grouped = defaultdict(lambda: [0.]*(len(contrasts)+1))
    for row in rows:
        g = grouped[row['dialogue']]
        g[0] += 1
        for i, (method, baseline) in enumerate(contrasts, 1):
            g[i] += row['expected'][method]-row['expected'][baseline]
    arr = np.asarray([grouped[k] for k in sorted(grouped)])
    rng = np.random.default_rng(1701)
    ids = rng.integers(len(arr), size=(draws, len(arr)))
    totals = arr[ids].sum(axis=1)
    return {'frames': count, 'dialogues': len(arr), 'methods': outcomes,
            'paired_cluster_bootstrap': {f'{method}_vs_{baseline}': {'difference': float(arr[:, j].sum()/count),
                                                  'ci95': np.quantile(totals[:, j]/totals[:, 0], [.025, .975]).tolist()}
                                         for j, (method, baseline) in enumerate(contrasts, 1)}}


def fingerprint(dialogue):
    return sha256('\n'.join(f'{x.system}\n{x.user}' for x in dialogue.turns).encode()).hexdigest()


def run(data, output, presence=False):
    train, _, train_manifest = read_split(data/'train')
    dev, _, dev_manifest = read_split(data/'dev')
    audit_partition = 'train' if presence else 'dev'
    audit, _, audit_manifest = read_split(data/audit_partition, multi=True)
    test, _, test_manifest = read_split(data/'test', multi=True)
    single, _, single_manifest = read_split(data/'test') if presence else ([], set(), None)
    if presence:
        groups = set(sorted({d.cluster for d in audit},
                            key=lambda key: (hash_rng('audit-dialogues', 8392, key).random(), key))[:2400])
        audit = [d for d in audit if d.cluster in groups]
        if {d.cluster for d in train} & groups:
            raise ValueError('Reader fitting and proof audit share an original dialogue')
    train_text = {fingerprint(d) for d in [*train, *dev]}
    if not presence and {d.cluster for d in dev} & {d.cluster for d in audit}:
        raise ValueError('Audit dialogues overlap with utility fitting')
    heldout_text = {fingerprint(d) for d in [*audit, *test, *single]}
    if train_text & heldout_text:
        raise ValueError('A complete service trajectory repeats fitting text')
    if {fingerprint(d) for d in audit} & {fingerprint(d) for d in test}:
        raise ValueError('Audit and test share a complete service trajectory')
    hasher, reader, training = fit_reader(train)
    print('Fitted original text reader', training, flush=True)
    fit_set, audit_set, test_set, single_set = [collect(d, hasher, reader) for d in (dev, audit, test, single)]
    floor_meta = None
    if presence:
        floor, floor_meta = fit_floor(fit_set)
        fit_set, audit_set, test_set, single_set = ([condition(p, floor) for p in split]
                                                    for split in (fit_set, audit_set, test_set, single_set))
        print('Fitted categorical prior floor', floor_meta, flush=True)
    models = {r: fit(fit_set, r) for r in sorted({rate for _, rate, _ in SCENARIOS})}
    report = {}
    for scenario, rate, kind in SCENARIOS:
        treatment, control, match = models[rate]
        audit_rows = [predict(p, rate, kind, treatment, control, models[0.][0], True)
                      for p in audit_set if len(p.anchors) >= 2]
        test_rows = [predict(p, rate, kind, treatment, control, models[0.][0], False) for p in test_set]
        bounds = certificate(audit_rows, ALPHA/(3*len(SCENARIOS)))
        data_rows = {'all': result(test_rows, 3000),
                     'multiple_fields': result([r for r in test_rows if r['fields'] >= 2], 3000)}
        singles = []
        if presence:
            singles = [predict(p, rate, kind, treatment, control, models[0.][0], False)
                       for p in single_set if len(p.anchors) >= 2]
            data_rows['single_service_multiple'] = result(singles, 3000)
        print(scenario, {k: round(v['accuracy']*100, 3)
                         for k, v in data_rows['multiple_fields']['methods'].items()},
              {k: bounds[k]['upper'] for k in ('chosen_error', 'max_error', 'oracle_gap')}, flush=True)
        report[scenario] = {'rate': rate, 'corruption': kind, 'match': match, 'test': data_rows,
                            'audit_certificate': bounds,
                            'audit_records': [{'id': [r['dialogue'], r['service'], r['turn']], **r['audit']}
                                              for r in audit_rows],
                            'multiple_field_test_records': [r for r in test_rows if r['fields'] >= 2],
                            'single_service_multiple_records': singles}
    atomic_json(output, {'results': report, 'seeds': SEEDS, 'family_alpha': ALPHA,
                         'datasets': {'train_single': train_manifest, 'fit_dev_single': dev_manifest,
                                      'audit_multi': audit_manifest, 'audit_partition': audit_partition,
                                      'test_multi': test_manifest, 'test_single': single_manifest},
                         'prior_floor': floor_meta,
                         'dataset_revision': (data/'REVISION').read_text().strip(), 'training': training,
                         'sources': {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name('edit_closure_dialogue.py'),
                                                             Path(__file__).with_name('edit_closure_value.py'))}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--presence-aware', action='store_true')
    args = parser.parse_args()
    run(args.data, args.output, args.presence_aware)
