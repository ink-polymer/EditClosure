"""Run the held-fold Frames state-ranking and replan-gate experiment."""

from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np

from experiments.io import atomic_binary, atomic_json, sha
from . import benchmark_edit_closure_frames as base
from . import benchmark_edit_closure_frames_dev as dev
from . import edit_closure_frames_data as data
from . import edit_closure_frames_confidence as confidence
from . import edit_closure_frames_binding as binding
from . import edit_closure_frames_model as models
from . import edit_closure_frames_native as native
from . import edit_closure_frames_repair as repair
from . import edit_closure_frames_state_rank as state_rank
from . import edit_closure_frames_source_rank as source_rank
from . import edit_closure_frames_switch as switch


ROOT = data.RESULTS/'edit_closure_frames_dev_20261206'
FAMILY = 428
SALT = 'frames-state-rank-read-confidence-20261206'


def load_inputs(args, *, outer=False):
    parent_file = dev.ROOT/'roster-lock.json'
    parent = data.intake.read(parent_file)
    lock = data.intake.read(ROOT/'inner-lock.json')
    if dev.development_split(parent) != lock:
        raise ValueError('The internal data split changed')
    corpus = data.original(args.archive)
    vec, text_id = data.encode_public(corpus, parent, args.weights, args.cache)
    receipt = data.intake.read(dev.ROOT/'encoder-receipt.json')
    if (text_id != receipt['text_sha256']
            or sha(args.cache/'dstc9-250.npz') != receipt['features_sha256']):
        raise ValueError('The original MPNet feature cache must be used')
    wanted = set(parent['split_dialogues']['test' if outer else 'train'])
    return ({k: d for k, d in corpus.items() if k in wanted},
            {k: z for k, z in vec.items() if k[0] in wanted}, lock, parent)


def lock_split(original):
    order = sorted(original['dialogues']['dev'],
                   key=lambda key: sha256(f'{SALT}/{key}'.encode()).digest())
    groups = {'rank_fit': set(original['dialogues']['fit']),
              'gate_fit': set(order[::2]), 'select': set(order[1::2]),
              'confirm': set(original['dialogues']['confirm'])}
    if len(set().union(*groups.values())) != sum(map(len, groups.values())):
        raise ValueError('A dialogue appears across model fitting and selection partitions')
    frames = original['roster']['dev']
    return {'stage': 'frames_confidence_split', 'salt': SALT, 'base': sha(ROOT/'inner-lock.json'),
            'roster': {'rank_fit': original['roster']['fit'], 'confirm': original['roster']['confirm'],
                       **{name: [[d, t] for d, t in frames if d in groups[name]]
                          for name in ('gate_fit', 'select')}},
            'dialogues': {name: sorted(ids) for name, ids in groups.items()},
            'weights': data.mpnet.FILES, 'read_budget': 1, 'family': FAMILY, 'noise_rate': .25}


def upstream():
    previous = ROOT/'switch-ranked-source'
    lock = data.intake.read(previous/'freeze.json')
    heads = previous/'heads.joblib'
    if sha(heads) != lock['heads']:
        raise ValueError('The original inner-fit read selector or reference head changed')
    return joblib.load(heads), sha(heads)


def rank_training(case, train_keys, vec, old):
    lexicon, chooser, references, _, vocabulary = old
    samples = []
    for public, history, turn in repair.observations(case, train_keys, vec, lexicon):
        q = binding.choose(public, vocabulary, chooser)
        samples.append((public, q, native.read_log(history, q), native.target(turn, public)))
    return samples


def fit_state(args, corpus, vectors, split):
    old, model_digest = upstream()
    folder = args.output
    if args.structured:
        lx, read, ref, original, vocab = old
        read = binding.ReferenceRead(read, ref)
        old = lx, read, ref, original, vocab
        reference_rows = rank_training(corpus, split['roster']['rank_fit'], vectors, old)
        conditions = []
        for public, q, report, target in reference_rows:
            alphabet = vocab.get(q[1], (native.EMPTY,))
            index = int.from_bytes(sha256(f'{public.key}/ref-noise'.encode()).digest()[:4], 'little')
            conditions.extend(((public, q, None, target), (public, q, report, target)))
            if index % 4 == 0:
                conditions.append((public, q, alphabet[index % len(alphabet)], target))
        ref, receipt = source_rank.fit(conditions)
        old = lx, read, ref, original, vocab
        with atomic_binary(folder/'structured-upstream.joblib', replace=False) as f:
            joblib.dump(old, f, compress=3)
        atomic_json(folder/'reference-fit.json', {**receipt, 'head_sha': sha(folder/'structured-upstream.joblib'),
                                                  'binding_code': sha(binding.__file__)})
    samples = rank_training(corpus, split['roster']['rank_fit'], vectors, old)
    print('Fitting within-pool state ranker on', len(samples), 'frames', flush=True)
    model, receipt = state_rank.fit_ranker(samples, old[-1], old[2])
    with atomic_binary(folder/'state-head.joblib', replace=False) as f:
        joblib.dump(model, f, compress=3)
    atomic_json(folder/'state-fit.json', {'fit': receipt, 'state_ranker': sha(folder/'state-head.joblib'),
                                         'frozen_upstream': model_digest, 'roster': sha(folder/'split.json'),
                                         'implementation': sha(state_rank.__file__)})


def frozen_rank(folder):
    old, digest = upstream()
    fit = data.intake.read(folder/'state-fit.json')
    if (fit['frozen_upstream'] != digest or fit['state_ranker'] != sha(folder/'state-head.joblib')
            or fit['implementation'] != sha(state_rank.__file__) or fit['roster'] != sha(folder/'split.json')):
        raise ValueError('The fixed state ranking fit changed')
    structured = folder/'structured-upstream.joblib'
    if structured.exists():
        receipt = data.intake.read(folder/'reference-fit.json')
        if receipt['head_sha'] != sha(structured) or receipt['binding_code'] != sha(binding.__file__):
            raise ValueError('The trained one-read binding model changed')
        old = joblib.load(structured)
    return old, joblib.load(folder/'state-head.joblib')


def run_cases(corpus, vectors, keys, assets):
    return repair.observations(corpus, keys, vectors, assets[0])


def point_table(records):
    totals = base.points(records).sum(axis=0)
    denom = [len(records), sum(r['copy_labels'] for r in records)]
    return {k: v.tolist() for k, v in zip(models.METHODS, 100.*totals/denom, strict=True)}


def expected_activation(records):
    return (100.*np.asarray([r['accepted_response_mass'] for r in records]).mean(axis=0)).tolist()


def select_gate(args, corpus, vectors, split):
    folder = args.output
    old, state = frozen_rank(folder)
    lexicon, chooser, source, original, vocab = old
    fit = rank_training(corpus, split['roster']['rank_fit'], vectors, old)
    original, trip = confidence.fit_trip(fit, vocab, state, original, source,
                                         structured=isinstance(chooser, binding.ReferenceRead))
    del fit
    assets = lexicon, chooser, source, original, vocab
    gate, receipt = confidence.fit_gate(run_cases(corpus, vectors, split['roster']['gate_fit'], assets), assets, state)
    variants = {f'policy-{i}': ab for i, ab in enumerate(confidence.CUTOFFS)}
    all_cases = confidence.calculate(run_cases(corpus, vectors, split['roster']['select'], assets),
                                     assets, state, gate, {**variants, 'ungated': None})
    options = {}
    for name, records in all_cases.items():
        points = point_table(records)
        s, r = np.asarray(points['candidate'])-points['fixed_plan']
        worst = np.max([points[m] for m in models.PRIMARY], axis=0)
        margins = np.asarray(points['candidate'])-worst
        active = expected_activation(records)
        options[name] = {'thresholds': variants.get(name), 'points': points, 'activation_percent': active,
                         'gain_against_locked': [float(s), float(r)], 'margin_against_strongest': margins.tolist()}
    eligible = [name for name, p in options.items() if name in variants
                and min(p['gain_against_locked']) >= -1e-10 and max(p['activation_percent']) > 0.]
    if not eligible:
        eligible = [name for name in variants if max(options[name]['activation_percent']) > 0.]
    # Require nonnegative development estimates against fixed when possible.
    # A conservative threshold wins an exact tie after comparing the margins.
    name = max(eligible, key=lambda k: (min(options[k]['margin_against_strongest']),
                                         sum(options[k]['margin_against_strongest']), sum(variants[k]))) if eligible else (
        'policy-'+str(len(variants)-1))
    with atomic_binary(folder/'final-heads.joblib', replace=False) as f:
        joblib.dump((assets, state, gate), f, compress=3)
    atomic_json(folder/'gate-selection.json', {'stage': 'gate_frozen_before_confirm',
        'choice': name, 'thresholds': variants[name], 'gate_fit': receipt, 'same_start_trip': trip,
        'model_sha': sha(folder/'final-heads.joblib'), 'split_sha': sha(folder/'split.json'),
        'implementation': {Path(m.__file__).name: sha(m.__file__) for m in (state_rank, confidence, binding)},
        'selection': options, 'original_outer_used': False, 'confirmation_used': False})
    dev.write_records(folder/'selection-paired.json.gz', all_cases[name])
    print('Gate frozen at', variants[name], 'calibration', receipt,
          'selection', options[name]['points']['candidate'], flush=True)


def extra_comparison(a, b, name, family):
    if [(x['key'], x['copy_labels']) for x in a] != [(x['key'], x['copy_labels']) for x in b]:
        raise ValueError('Paired contrast changed the native roster or denominators')
    rows = [{'key': [(r['key'][0],)], 'endpoints': r['copy_labels']} for r in a]
    points = np.stack((base.points(a)[:, 0], base.points(b)[:, 0]), axis=1)
    return base.stats.comparisons(rows, points, {'metrics': ['state', 'copy_source'], 'controls': [name]}, family)


def score_frozen(args, corpus, vectors, split, parent):
    folder = args.output
    freeze = data.intake.read(folder/'gate-selection.json')
    if (freeze['model_sha'] != sha(folder/'final-heads.joblib') or freeze['split_sha'] != sha(folder/'split.json')
            or freeze['implementation'] != {Path(m.__file__).name: sha(m.__file__) for m in (state_rank, confidence, binding)}):
        raise ValueError('The fitted model or gate changed after selection')
    assets, ranker, gate = joblib.load(folder/'final-heads.joblib')
    phase = args.phase
    keys = split['roster']['confirm'] if phase == 'confirm' else parent['roster']['test']
    config = {'roster': {'test': keys}, 'family': FAMILY, 'bootstrap_draws': 500_000}
    inputs = run_cases(corpus, vectors, keys, assets)
    print('Evaluating', len(keys), phase, 'frames with one frozen read and gate', flush=True)
    policies = {'gated': tuple(freeze['thresholds']), 'ungated': None}
    scored = confidence.calculate(inputs, assets, ranker, gate, policies)
    old, _ = upstream()
    lx, read, source, original, vocabulary = old
    previous = [switch.tally(p, history, row, vocabulary, original, read, source)
                for p, history, row in run_cases(corpus, vectors, keys, old)]
    gated, ungated = scored['gated'], scored['ungated']
    result = base.score(gated, config)
    result.update({'new_rank_without_gate_vs_previous_pipeline': extra_comparison(
                       ungated, previous, 'previous_pipeline', FAMILY+4),
                   'gate_only_vs_ungated': extra_comparison(gated, ungated, 'ungated_replan', FAMILY+4),
                   'gate_acceptance_percent': expected_activation(gated),
                   'previous_pipeline_score': point_table(previous)['candidate'],
                   'ungated_score': point_table(ungated)['candidate'],
                   'gate_selection': sha(folder/'gate-selection.json'),
                   'variant_training_dialogues': len(split['dialogues']['rank_fit'])})
    for name, records in (('gated', gated), ('ungated', ungated), ('previous', previous)):
        dev.write_records(folder/f'{phase}-{name}-paired.json.gz', records)
    atomic_json(folder/f'{phase}-scores.json', result)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('fit-state', 'select', 'confirm', 'outer'))
    cli.add_argument('--structured', action='store_true')
    for n in ('archive', 'weights', 'cache', 'output'):
        cli.add_argument('--'+n, type=Path, required=True)
    args = cli.parse_args()
    corpus, vectors, old, parent = load_inputs(args, outer=args.phase == 'outer')
    locked = lock_split(old)
    if args.phase == 'fit-state':
        atomic_json(args.output/'split.json', locked)
        print({k: (len(locked['dialogues'][k]), len(v)) for k, v in locked['roster'].items()}, flush=True)
        fit_state(args, corpus, vectors, locked)
    elif locked != data.intake.read(args.output/'split.json'):
        raise ValueError('The state, gate, selection and confirmation splits were modified')
    elif args.phase == 'select':
        select_gate(args, corpus, vectors, locked)
    else:
        score_frozen(args, corpus, vectors, locked, parent)


if __name__ == '__main__':
    main()
