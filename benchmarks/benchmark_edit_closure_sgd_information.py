"""Matched terminal mutual information on the pinned SGD observation interface."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import xlogy

from experiments.io import atomic_json, sha
from . import edit_closure_noisy_dialogue as noisy
from .edit_closure_dialogue import control_inputs, fit_reader, read_split


METHODS = ('analytic', 'mi', 'ec2', 'learned_control')
RATES = (.25, 0., .1, .4)


def information(joint, responses):
    terminal = joint.sum(axis=0)
    return float(xlogy(joint, joint).sum()-xlogy(responses, responses).sum()-xlogy(terminal, terminal).sum())


def prediction(prefix, rate, control):
    scores, _, ranks, decoders = noisy.design(prefix, rate)
    candidates = range(len(ranks))
    mutual_information = []
    for _, (_, prior, keep, writes) in prefix.anchors:
        joint, responses, _, _ = noisy.joint_readout(prior, keep, writes, rate)
        mutual_information.append(information(joint, responses))
    selected = {'mi': max(candidates, key=mutual_information.__getitem__),
                'analytic': max(candidates, key=lambda i: ranks[i][3]),
                'ec2': max(candidates, key=lambda i: ranks[i][2]),
                'learned_control': int(np.clip(control.predict([control_inputs(x) for x in scores]), -1., 1.).argmax())}
    _, aware, _ = noisy.future_outcomes(prefix, decoders)
    expected = {m: noisy.actual_expected(aware[i], prefix.fields[i], rate, 'iid') for m, i in selected.items()}
    history = [(slot, anchor[0]) for slot, anchor in prefix.anchors]
    # The service clock indexes the user turn that first receives an earlier call.
    if any(when > prefix.turn for _, when in history):
        raise ValueError('A system-call record arrived after the causal prefix')
    return {'dialogue': prefix.cluster, 'service': prefix.service, 'turn': prefix.turn,
            'chosen': selected, 'history': history, 'expected': expected}


def summarize(rows):
    groups = defaultdict(lambda: np.zeros(4))
    baseline = METHODS[1:]
    for row in rows:
        values = row['expected']
        g = groups[row['dialogue']]
        g[0] += 1.
        g[1:] += [values['analytic']-values[m] for m in baseline]
    matrix = np.asarray([groups[k] for k in sorted(groups)])
    rng = np.random.default_rng(8648)
    runs = np.concatenate([matrix[rng.integers(len(matrix), size=(100, len(matrix)))].sum(axis=1) for _ in range(160)])
    vals = {m: {'delta': float(matrix[:, i].sum()/len(rows)),
                'ci95': np.quantile(runs[:, i]/runs[:, 0], [.025, .975]).tolist(),
                'adjusted_ci95': np.quantile(runs[:, i]/runs[:, 0], [.025/3., 1.-.025/3.]).tolist()}
            for i, m in enumerate(baseline, 1)}
    return {'frames': len(rows), 'dialogues': len(matrix),
            'accuracy': {m: float(np.mean([r['expected'][m] for r in rows])) for m in METHODS}, 'contrasts': vals}


def check_original(rows, archive):
    match = {(r['dialogue'], r['service'], r['turn']): r for r in archive}
    if len(match) != len(rows):
        raise ValueError('Prior and current test cohorts differ')
    for r in rows:
        key = (r['dialogue'], r['service'], r['turn'])
        for m in METHODS:
            if m != 'mi' and (r['chosen'][m] != match[key]['chosen'][m] or r['expected'][m] != match[key]['expected'][m]):
                raise ValueError(f'Prior and current same-budget results differ for {key} and {m}')


def run(root, prior, output):
    import json

    historical = json.loads(prior.read_bytes())
    revision = (root/'REVISION').read_text().strip()
    if revision != historical['dataset_revision']:
        raise ValueError('Use the prior pinned SGD corpus')
    training, _, train_manifest = read_split(root/'train')
    tuning, _, val_manifest = read_split(root/'dev')
    official, _, original_manifest = read_split(root/'test', multi=True)
    reserve, _, reserve_manifest = read_split(root/'train', multi=True)
    prior_audit = set(sorted({d.cluster for d in reserve},
                            key=lambda k: (noisy.hash_rng('audit-dialogues', 8392, k).random(), k))[:2400])
    other_ids = {d.cluster for d in (*training, *tuning, *official)} | prior_audit
    other_text = {noisy.fingerprint(d) for d in (*training, *tuning, *official,
                                               *(d for d in reserve if d.cluster in prior_audit))}
    independent = [d for d in reserve if d.cluster not in other_ids and noisy.fingerprint(d) not in other_text]
    if len(independent) == 0:
        raise ValueError('No unused multi-service dialogues remain')
    hasher, reader, fit_receipt = fit_reader(training)
    fitted = noisy.collect(tuning, hasher, reader)
    floor, estimate = noisy.fit_floor(fitted)
    fitted = [noisy.condition(p, floor) for p in fitted]
    partitions = {k: [noisy.condition(p, floor) for p in noisy.collect(d, hasher, reader) if len(p.anchors) >= 2]
                  for k, d in (('official', official), ('unused_multi_service', independent))}
    results = {}
    old = {'0.0': 'clean', '0.1': 'iid10', '0.25': 'iid25', '0.4': 'iid40'}
    for rate in RATES:
        _, control, counts = noisy.fit(fitted, rate)
        records = {k: [prediction(p, rate, control) for p in rows] for k, rows in partitions.items()}
        check_original(records['official'], historical['results'][old[str(rate)]]['multiple_field_test_records'])
        summary = {k: summarize(v) for k,v in records.items()}
        print(rate, summary, flush=True)
        results[str(rate)] = {'summary': summary, 'records': records, 'fit': counts}
    atomic_json(output, {'results': results, 'prior_sha': sha(prior), 'source': sha(Path(__file__)),
                         'revision': revision, 'floor': estimate, 'training': fit_receipt,
                         'datasets': {'train': train_manifest, 'dev': val_manifest, 'test': original_manifest,
                                      'reserve_archive': reserve_manifest, 'excluded_prior_audit': len(prior_audit),
                                      'reserved_dialogues': len({d.cluster for d in independent})}})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'prior', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    if args.output.exists():
        cli.error('Use a separate output file')
    run(args.data, args.prior, args.output)
