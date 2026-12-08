"""Rescore the locked BiToD response plans and check dialogue influence, without fitting."""

from argparse import ArgumentParser
from collections import defaultdict
from fractions import Fraction
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.io import atomic_json, sha
from . import prepare_edit_closure_bitod_splits as prepared


RATES = tuple(map(Fraction, ('0', '.10', '.25', '.40', '.60', '1')))


def load(path):
    return json.loads(path.read_bytes())


def response_hits(arm, fields, frame, reference, target):
    (slot, event), = arm['reads']
    field = list(fields)[slot]
    if [field, event] not in frame['addresses'] or event >= frame['event']:
        raise ValueError('The paid address is not a legal earlier field')
    alphabet = fields[field]
    factual = next(r['value'] for r in reference['readings'] if (r['slot'], r['event']) == (field, event))
    predictions = [(value, int(branch['state'] == target))
                   for branch in arm['branches'] for value in branch['responses']]
    hits = dict(predictions)
    if len(hits) != len(predictions) or set(hits) != set(range(2, 2+len(alphabet))):
        raise ValueError('Response plans must cover the legal alphabet exactly once')
    return hits[2+alphabet.index(factual)], Fraction(sum(hits.values()), len(hits))


def dialogue_influence(clusters, method, frame_count):
    totals = [(size, scores['candidate'] - scores[method]) for size, scores in clusters.values()]
    total = sum(delta for _, delta in totals)
    omitted = [100 * (total - delta) / (frame_count - size) for size, delta in totals]
    positives = [delta for _, delta in totals if delta > 0]
    return {'positive_dialogues': len(positives), 'negative_dialogues': sum(d < 0 for _, d in totals),
            'zero_dialogues': sum(d == 0 for _, d in totals),
            'leave_one_dialogue_out_range_pp': [float(min(omitted)), float(max(omitted))],
            'largest_share_of_positive_mass_pct': float(100 * max(positives) / sum(positives)) if positives else None}


def run(test, apis, case, output):
    saved = case/'bitod-paper-run'
    paths = {'policy': case/'lock.json', 'receipt': saved/'test-data/receipt.json',
             'predictions': saved/'test-predictions.json', 'report': saved/'test-scores.json'}
    fingerprints = {key: sha(path) for key, path in paths.items()}
    lock, receipt, predictions, report = (load(paths[key]) for key in ('policy', 'receipt', 'predictions', 'report'))
    expected = receipt['splits']['test']
    if (fingerprints['policy'] != report['policy_sha256'] or fingerprints['policy'] != predictions['policy_sha256']
            or fingerprints['predictions'] != report['prediction_sha256']
            or fingerprints['receipt'] != report['dataset_sha256'] or fingerprints['receipt'] != lock['dataset_sha256']
            or predictions['input_sha256'] != expected['public_input_sha256'] or report['read_budget'] != 1
            or report['iid_replacement_rate'] != .25 or report['comparison_family'] != lock['comparison_family']):
        raise ValueError('Locked test fingerprints or protocol do not agree')

    release, schema = prepared.bitod.verified_inputs(test, apis, load(prepared.bitod.AUDIT))
    frames, gold, _, _ = prepared.bitod.materialize(release, schema, prepared.eligible_roster(release, schema))
    with TemporaryDirectory() as directory:
        public_path = Path(directory)/'public.json'
        gold_path = Path(directory)/'gold.json'
        atomic_json(public_path, {'source': 'BiToD-English-test', 'read_budget': 1,
                                 'categorical_schema': schema, 'frames': frames})
        public_sha = sha(public_path)
        atomic_json(gold_path, {'public_input_sha256': public_sha, 'frames': gold})
        if public_sha != expected['public_input_sha256'] or sha(gold_path) != expected['reference_sha256']:
            raise ValueError('Rebuilt official examples differ from the locked test receipt')

    methods = ('candidate', *lock['controls'])
    sums = {rate: defaultdict(Fraction) for rate in RATES}
    sizes = defaultdict(int)
    clusters = defaultdict(lambda: defaultdict(Fraction))
    for frame, reference, prediction in zip(frames, gold, predictions['frames'], strict=True):
        dialogue = frame['dialogue']
        if ([dialogue, frame['api'], frame['event']] != prediction['key'] or set(methods) != set(prediction['arms'])):
            raise ValueError('Prediction roster or arms differ')
        fields = schema[frame['api']]
        target = [0 if reference['state'][field] is None else 2 + values.index(reference['state'][field])
                  for field, values in fields.items()]
        sizes[dialogue] += 1
        for method in methods:
            arm = prediction['arms'][method]
            if method in lock['same_address'] and arm['reads'] != prediction['arms']['candidate']['reads']:
                raise ValueError('Matched read address differs')
            clean, replacement = response_hits(arm, fields, frame, reference, target)
            for rate in RATES:
                sums[rate][method] += (1-rate) * clean + rate * replacement
            clusters[dialogue][method] += Fraction(3, 4) * clean + Fraction(1, 4) * replacement

    frame_count = len(frames)
    if (frame_count, len(sizes), sum(len(f['addresses']) for f in frames)) != (349, 193, 841):
        raise ValueError('Unexpected roster counts')
    sensitivity = {}
    for rate, scores in sums.items():
        against = {m: float(100 * (scores['candidate'] - scores[m]) / frame_count) for m in methods[1:]}
        sensitivity[str(float(rate))] = {'candidate_pct': float(100 * scores['candidate'] / frame_count),
                                        'candidate_minus_control_pp': against}
    original = report['state']
    recounted = sensitivity['0.25']
    if not (isclose(recounted['candidate_pct'], original['candidate_pct'], abs_tol=1e-9)
            and all(isclose(recounted['candidate_minus_control_pp'][m], v['delta_pp'], abs_tol=1e-9)
                    for m, v in original['comparisons'].items())):
        raise ValueError('Exact rational recalculation differs from the locked primary results')
    grouped = {d: (sizes[d], scores) for d, scores in clusters.items()}
    atomic_json(output, {'kind': 'post-hoc fixed-policy sensitivity and dialogue deletion',
                'fitting_or_policy_selection': False, 'frames': frame_count, 'dialogues': len(sizes),
                'source_sha256': {**fingerprints, 'audit_code': sha(__file__), 'raw_release': sha(test),
                                  'public_input': public_sha, 'reference': expected['reference_sha256']},
                'sensitivity': sensitivity, 'dialogue_influence_at_0.25': {
                    method: dialogue_influence(grouped, method, frame_count) for method in methods[1:]}}, replace=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('test', 'apis', 'case', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
