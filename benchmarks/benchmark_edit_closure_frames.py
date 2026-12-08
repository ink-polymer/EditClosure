"""Run one-read EditClosure and matched controls on locked Microsoft Frames."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import edit_closure_frames_data as data
from . import edit_closure_frames_model as models
from . import edit_closure_frames_native as native
from . import edit_closure_fresh_dialogue_gate as stats


def fits(args, conversations, lock, vectors):
    samples, alphabet = [], defaultdict(set)
    for public, previous, turn in native.observations(conversations, lock['roster']['train'], vectors):
        chosen = native.query(public)
        wanted = native.target(turn, public)
        reply = native.read_log(previous, chosen)
        samples.append((public, chosen, reply, wanted))
        for frame in previous:
            for slot, value in native.info(frame['info']).items():
                alphabet[slot].add(value)
        for s, v in wanted[0].items():
            alphabet[s].add(v)
    if len(samples) != len(lock['roster']['train']):
        raise ValueError('Missing locked training frames')
    vocabulary = {s: tuple(sorted(v)) for s, v in sorted(alphabet.items())}
    print('Fitting matched heads on', len(samples), 'train frames', flush=True)
    model, receipt = models.fit(samples, vocabulary)
    atomic_json(args.output/'fit-receipt.json', {
        **receipt, 'frames': len(samples), 'dialogues': len(lock['split_dialogues']['train']),
        'alphabet_sizes': {s: len(v) for s, v in vocabulary.items()},
        'roster_lock': sha(args.output/'roster-lock.json'), 'mpnet': data.mpnet.FILES,
    })
    return model, vocabulary


def tally(public, snapshots, row, vocabulary, model):
    address = native.query(public)
    if address not in public.menu:
        raise ValueError('Attempted to read outside the earlier index')
    clean = native.read_log(snapshots, address)
    signature, respond = models.predict(public, address, vocabulary, model)
    slot = address[1]
    alphabet = set(vocabulary.get(slot, (native.EMPTY,)))
    signatures = defaultdict(list)
    for value in sorted(alphabet | {clean}):
        signatures[signature(value)].append(value)
    outcomes = [(responses, respond(responses[0])) for responses in signatures.values()]
    # The current turn's official state and source IDs are accessed for scoring
    # only after all frozen methods' response-conditioned outputs are computed.
    state, sources = native.target(row, public)
    copy_count = sum(bool(s) for s in sources)
    alternative_count = len(alphabet)
    totals = {method: [[0, 0], [0, 0]] for method in models.METHODS}
    disagreements = dict.fromkeys(models.CONTRASTS, 0)
    for responses, arms in outcomes:
        if set(arms) != set(models.METHODS):
            raise ValueError('A matched control is missing')
        uniform, factual = alphabet.intersection(responses), clean in responses
        for method, (plan, refs) in arms.items():
            pred = {s: opt.value for s, opt in plan.items() if opt.value}
            bound = slot in plan and plan[slot].frame == address[0]
            if bound:
                outside = {s: v for s, v in pred.items() if s != slot}
                want = {s: v for s, v in state.items() if s != slot}
                other_correct, paid_label = outside == want, state.get(slot, native.EMPTY)
                state_uniform = other_correct and paid_label in uniform
                state_factual = other_correct and paid_label == clean
            else:
                state_uniform = len(uniform) if pred == state else 0
                state_factual = pred == state
            origin_hits = sum(y != 0 and p == y for p, y in zip(refs, sources, strict=True))
            totals[method][1][0] += int(state_uniform)
            totals[method][1][1] += len(uniform)*origin_hits
            if factual:
                totals[method][0] = [int(state_factual), origin_hits]
        for contrast, coeff in models.CONTRASTS.items():
            if len(coeff) == 2:
                a, b = (arms[m] for m in coeff)
                disagreements[contrast] += len(responses)*(a != b)
    return {'key': public.key, 'address': address, 'menu_size': len(public.menu),
            'copy_labels': copy_count, 'alphabet': alternative_count, 'outcomes': totals,
            'ablation_prediction_disagreements': disagreements}


def points(records):
    values = []
    for r in records:
        def arm(m):
            factual, uniform = r['outcomes'][m]
            if (len(factual) != 2 or len(uniform) != 2
                    or not all(0 <= n <= bound for n, bound in zip(factual, (1, r['copy_labels']), strict=True))
                    or not all(0 <= n <= r['alphabet']*b
                               for n, b in zip(uniform, (1, r['copy_labels']), strict=True))):
                raise ValueError('Invalid expected-score counts')
            return [float(Fraction(3*a, 4) + Fraction(b, 4*r['alphabet']))
                    for a, b in zip(factual, uniform, strict=True)]
        values.append([arm(m) for m in models.METHODS])
    return np.asarray(values)


def score(records, lock):
    if (list(map(tuple, lock['roster']['test'])) != [tuple(r['key']) for r in records]
            or len({r['key'][0] for r in records if r['copy_labels']}) < 2):
        raise ValueError('Score requires complete paired state and source coverage')
    rows = [{'key': [tuple([r['key'][0]])], 'endpoints': r['copy_labels']} for r in records]
    values = points(records)
    metrics = ['state', 'copy_source']
    primary = stats.comparisons(rows, values[:, :1+len(models.PRIMARY)],
                                {'metrics': metrics, 'controls': list(models.PRIMARY)}, lock['family'])
    index = {name: i for i, name in enumerate(models.METHODS)}
    diffs = np.stack([sum(c*values[:, index[m]] for m, c in pair.items())
                      for pair in models.CONTRASTS.values()], axis=1)
    clean, units, endpoints = stats.paired_differences(rows, np.concatenate((np.zeros_like(values[:, :1]), -diffs), axis=1))
    bands = stats.english_intervals(rows, clean, lock['family']).transpose(1, 2, 0)
    bands = stats.guard_mixed_tail(units, endpoints, stats.bootstrap_tail.guard_zero(rows, clean, bands, lock['family']),
                                  lock['family'])
    bands = stats.integer_tail.guard_integer_tail(units, endpoints, bands, lock['family'])
    bands[np.abs(bands) < 1e-10] = 0.
    denom = [len(records), sum(r['copy_labels'] for r in records)]
    absolute = 100.*values.sum(axis=0)/denom
    return {'stage': 'native_frames_test_scores', 'frames': len(records),
            'dialogues': len({r['key'][0] for r in records}), 'native_history_links': denom[1],
            'link_dialogues': len({r['key'][0] for r in records if r['copy_labels']}),
            'metric_order': metrics, 'scores_percent': dict(zip(models.METHODS, absolute.tolist(), strict=True)),
            'candidate_vs_controls': primary, 'family': lock['family'], 'bootstrap_draws': lock['bootstrap_draws'],
            'factorial_paired_pp': {k: dict(zip(metrics, matrix.tolist(), strict=True))
                                    for k, matrix in zip(models.CONTRASTS, bands, strict=True)},
            'factorial_prediction_change_frames': {
                k: sum(r['ablation_prediction_disagreements'].get(k, 0) > 0 for r in records)
                for k, c in models.CONTRASTS.items() if len(c) == 2},
            'read_slots': dict(Counter(r['address'][1] for r in records)),
            'passed': all(primary[m]['comparisons'][c]['passed'] for m in metrics for c in models.PRIMARY)}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run', 'score'))
    for name in ('archive', 'weights', 'cache', 'output'):
        cli.add_argument('--'+name, type=Path, required=name == 'output')
    args = cli.parse_args()
    lock_path = args.output/'roster-lock.json'
    lock = data.intake.read(lock_path)
    if (lock['budget'], lock['noise_rate'], lock['family'], lock['bootstrap_draws'],
            lock['strict_positive_lower_bound']) != (1, .25, data.FAMILY, 500_000, True):
        raise ValueError('The locked experimental budget or statistic changed')
    record_path = args.output/'paired-outcomes.json.gz'
    if args.action == 'run':
        start = perf_counter()
        conv = data.original(args.archive)
        if sha(args.archive) != lock['source'] or lock['implementation'] != sha(data.__file__):
            raise ValueError('The source and locked roster must match')
        vectors, digest = data.encode_public(conv, lock, args.weights, args.cache)
        re = data.intake.read(args.output/'encoder-receipt.json')
        if re['text_sha256'] != digest or re['features_sha256'] != sha(args.cache/'dstc9-250.npz'):
            raise ValueError('The public MPNet cache changed after locking')
        model, vocabulary = fits(args, conv, lock, vectors)
        with atomic_binary(args.output/'frozen-heads.joblib', replace=False) as f:
            joblib.dump((model, vocabulary), f, compress=3)
        model_lock = args.output/'model-lock.json'
        atomic_json(model_lock, {'roster_lock': sha(lock_path), 'fit': sha(args.output/'fit-receipt.json'),
                                'implementation': {Path(m.__file__).name: sha(m.__file__) for m in (models, native, stats)},
                                'runner': sha(__file__), 'frozen_heads': sha(args.output/'frozen-heads.joblib'),
                                'encoder_receipt': sha(args.output/'encoder-receipt.json'),
                                'controls': list(models.PRIMARY), 'factorial': models.CONTRASTS})
        print('Frozen heads locked. Predicting held-out responses.', flush=True)
        records = []
        for public, snapshots, row in native.observations(conv, lock['roster']['test'], vectors):
            records.append(tally(public, snapshots, row, vocabulary, model))
            if len(records) % 200 == 0:
                print('Scored', len(records), 'of', len(lock['roster']['test']), 'held-out frames', flush=True)
        with atomic_binary(record_path, replace=False) as stream:
            stream.write(gzip.compress(json.dumps({'model_lock': sha(model_lock), 'records': records},
                                                   separators=(',', ':'), allow_nan=False).encode(), mtime=0))
        result = score(records, lock)
        result['runtime_seconds_after_cache'] = perf_counter()-start
    else:
        packet = json.loads(gzip.decompress(record_path.read_bytes()))
        if packet['model_lock'] != sha(args.output/'model-lock.json'):
            raise ValueError('The paired outcomes are from a different model lock')
        result = score(packet['records'], lock)
    result['roster_lock'] = sha(lock_path)
    result['paired_outcomes'] = sha(record_path)
    name = 'test-scores.json' if args.action == 'run' else 'rescores.json'
    atomic_json(args.output/name, result)
    print('Scores written to', args.output/name, flush=True)


if __name__ == '__main__':
    main()
