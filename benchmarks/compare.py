"""Run the CPU paired benchmarks without changing the frozen LLM experiments."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .dag import compare_dag
from .datasets import load_cicm, load_statebench, load_statebench_arithmetic
from .fetch_inputs import MANIFEST, verify_inputs
from .parity import compare_parity
from .reviseqa import compare_reviseqa
from .updaters import ADD, COPY, decode, encode, fit_gated_delta, fit_local_writers, select_operands


SEEDS = (17, 41, 73)
MODULUS = 100
BITS = 7


def symbolic_step(state, edit):
    kind, target, old, value = select_operands(state, edit)
    output = state.clone()
    incremented = encode((decode(old) + decode(value)) % MODULUS, state.shape[-1])
    output[torch.arange(len(edit)), target] = torch.where((kind == ADD)[:, None], incremented, value)
    return output


@torch.no_grad()
def evaluate_batch(model, traces, slots):
    lengths = torch.tensor([len(case.edits) for case in traces])
    steps = int(lengths.max())
    edits = torch.full((steps, len(traces), 3), -1, dtype=torch.long)
    for i, case in enumerate(traces):
        edits[:len(case.edits), i] = torch.tensor(case.edits)
    truth = torch.zeros(len(traces), slots, dtype=torch.long)
    known = torch.zeros_like(truth, dtype=torch.bool)
    state = encode(truth, BITS)
    trajectory_exact = torch.ones(len(traces), dtype=torch.bool)
    scores = torch.zeros(len(traces), 4, dtype=torch.long)
    update_ns = 0
    for edit in edits:
        active = torch.nonzero(edit[:, 0] >= 0).flatten()
        inputs = state[active]
        ops = edit[active]
        start = perf_counter_ns()
        after = model(inputs, ops)
        update_ns += perf_counter_ns() - start
        state[active] = after
        kind, target, arg = ops.T
        previous = truth[active].clone()
        already_known = known[active].clone()
        source = torch.where(kind == COPY, arg, 0)
        if torch.any((kind == COPY) & ~known[active, source]):
            raise ValueError('Invalid copy from an uninitialized register')
        value = torch.where(kind == COPY, truth[active, source], arg)
        value = torch.where(kind == ADD, (truth[active, target] + arg) % MODULUS, value)
        truth[active, target] = value
        known[active, target] = True
        matches = decode(after) == truth[active]
        changed = already_known & (previous != truth[active])
        unchanged = already_known & (previous == truth[active])
        trajectory_exact[active] &= (matches | ~known[active]).all(-1)
        scores[active] += torch.stack(((matches & changed).sum(-1), changed.sum(-1),
                                       (matches & unchanged).sum(-1), unchanged.sum(-1)), -1)
    final = decode(state).tolist()
    rows = []
    for i, case in enumerate(traces):
        observed = tuple(final[i][j] for j in case.query)
        rows.append({'case_id': case.case_id, 'pair': case.paired_id, 'group': case.group,
                     'steps': len(case.edits), 'slots': case.slots, 'final_exact': observed == case.expected,
                     'trajectory_exact': bool(trajectory_exact[i]),
                     'changed_correct': int(scores[i, 0]), 'changed_total': int(scores[i, 1]),
                     'unchanged_correct': int(scores[i, 2]), 'unchanged_total': int(scores[i, 3])})
    return rows, update_ns


def compare_model(model, traces, slots):
    groups = defaultdict(list)
    for case in traces:
        groups[case.group].append(case)
    result = {}
    for name, cases in sorted(groups.items()):
        rows = []
        elapsed = 0
        # Similar lengths reduce wasted work and keep the same batches across methods.
        cases.sort(key=lambda case: (len(case.edits), case.case_id))
        for offset in range(0, len(cases), 64):
            measured, elapsed_ns = evaluate_batch(model, cases[offset:offset + 64], slots)
            rows.extend(measured)
            elapsed += elapsed_ns
        result[name] = {'cases': len(rows), 'steps': sum(row['steps'] for row in rows),
                        'final_exact': sum(row['final_exact'] for row in rows),
                        'trajectory_exact': sum(row['trajectory_exact'] for row in rows),
                        'changed_correct': sum(row['changed_correct'] for row in rows),
                        'changed_total': sum(row['changed_total'] for row in rows),
                        'unchanged_correct': sum(row['unchanged_correct'] for row in rows),
                        'unchanged_total': sum(row['unchanged_total'] for row in rows),
                        'batched_update_seconds': elapsed / 1e9, 'rows': rows}
    return result


def paired_delta(candidate, baseline, group):
    a = {row['pair']: row for row in candidate[group]['rows']}
    b = {row['pair']: row for row in baseline[group]['rows']}
    if set(a) != set(b) or len(a) != len(candidate[group]['rows']) or len(b) != len(baseline[group]['rows']):
        raise ValueError('Paired interval requires the same independent sources')
    differences = np.array([int(a[k]['trajectory_exact']) - int(b[k]['trajectory_exact']) for k in sorted(a)])
    draws = np.random.default_rng(20261123).choice(differences, size=(2000, len(differences)), replace=True).mean(1)
    return {'sources': len(differences), 'difference': float(differences.mean()),
            'paired_bootstrap_95_interval': np.quantile(draws, [0.025, 0.975]).tolist()}


@torch.no_grad()
def verify_modular_pairs(model):
    pairs = torch.cartesian_prod(torch.arange(MODULUS), torch.arange(MODULUS))
    before = encode(pairs, BITS)
    edit = torch.stack((torch.full_like(pairs[:, 0], ADD), torch.zeros_like(pairs[:, 0]), pairs[:, 1]), -1)
    expected = pairs.clone()
    expected[:, 0] = pairs.sum(-1) % MODULUS
    correct = (decode(model(before, edit)) == expected).all(-1).sum().item()
    if correct != len(pairs):
        raise RuntimeError('Certified local arithmetic disagrees with the finite domain')
    return {'pairs': len(pairs), 'correct': correct}


def run(data, steps):
    torch.set_num_threads(1)
    verify_inputs(data)
    statebench, statebench_metadata = load_statebench(data/'statebench')
    arithmetic, arithmetic_metadata = load_statebench_arithmetic(data/'statebench-rendered')
    cicm, cicm_metadata = load_cicm(data/'cicm.jsonl')
    traces = {'statebench': statebench, 'statebench_arithmetic': arithmetic, 'cicm_annotated': cicm}
    slots = max(t.slots for cases in traces.values() for t in cases)
    print(f'StateBench {len(statebench)} paired + {len(arithmetic)} modular cases; CICM {len(cicm)} dialogues; {slots} slots', flush=True)
    companion = {name: compare_model(symbolic_step, cases, slots) for name, cases in traces.items()}
    for corpora in companion.values():
        for group in corpora.values():
            if group['trajectory_exact'] != group['cases'] or group['final_exact'] != group['cases']:
                raise RuntimeError('Symbolic stream disagrees with the benchmark oracle')
    results = []
    for seed in SEEDS:
        soft, projected, certificate = fit_local_writers(seed, MODULUS)
        delta, delta_info = fit_gated_delta(seed, slots, MODULUS, BITS, False, steps)
        routed, routed_info = fit_gated_delta(seed, slots, MODULUS, BITS, True, steps)
        models = {'local_soft': soft, 'local_projected': projected, 'gated_delta': delta, 'gated_delta_routed': routed}
        runs = {model_name: {name: compare_model(model, cases, slots) for name, cases in traces.items()}
                for model_name, model in models.items()}
        intervals = {name: paired_delta(runs['local_projected']['statebench'], runs['gated_delta_routed']['statebench'], name)
                     for name in sorted(runs['local_projected']['statebench'])}
        results.append({'seed': seed, 'local_gate_diagnostics': certificate,
                        'modular_pairs_verified': verify_modular_pairs(projected),
                        'gated_delta_training': delta_info, 'gated_delta_routed_training': routed_info,
                        'neural': runs, 'statebench_projected_minus_routed_trajectory': intervals})
        print(f'Finished seed {seed}', flush=True)
    return {'scope': 'CPU typed-edit mechanisms; original Qwen3 experiment untouched',
            'seeds': list(SEEDS), 'float32_state_slots': slots, 'bits_per_slot': BITS,
            'state_bytes_per_case': slots * BITS * 4,
            'statebench': statebench_metadata, 'statebench_arithmetic': arithmetic_metadata, 'cicm': cicm_metadata,
            'symbolic_oracle': companion, 'runs': results,
            'dag': compare_dag(), 'parity': compare_parity(SEEDS),
            'reviseqa': {'revision': '9a5778655a7a44793036cbe0a29e391ca8baa990',
                         **compare_reviseqa(data/'reviseqa')},
            'versions': {'torch': torch.__version__, 'numpy': np.__version__},
            'input_manifest_sha256': sha256(MANIFEST.read_bytes()).hexdigest(),
            'dag_reference_sha256': sha256((Path(__file__).resolve().parents[1]/'experiments/data.py').read_bytes()).hexdigest(),
            'source_sha256': {p.name: sha256(p.read_bytes()).hexdigest()
                              for p in sorted(Path(__file__).parent.glob('*.py'))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--delta-steps', type=int, default=600)
    args = parser.parse_args()
    if args.delta_steps < 1 or args.output.exists():
        parser.error('Use a positive training budget and a new output path')
    result = run(args.data_dir, args.delta_steps)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
