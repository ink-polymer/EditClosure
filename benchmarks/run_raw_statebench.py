"""Run raw-text StateBench with an audited, passing Qwen3 encoder on A100."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.integrity import completion
from experiments.io import atomic_json, read_frozen_run, sha
from experiments.quality import validate_quality
from experiments.run import restore_encoder
from .compare import BITS, SEEDS, symbolic_step
from .qwen_edit_reader import decode_heads, extract_features, fit_reader
from .raw_statebench_data import IGNORED, NAMES, SLOTS, VALUES, exact_execute, exact_grammar, frame_text, load_raw_cases
from .updaters import ADD, COPY, SET, decode, encode, fit_gated_delta, fit_local_writers, select_operands


def passing_encoder(run):
    _, cfg, data, _ = read_frozen_run(run)
    encoder = run/'seed_17'/'encoder'
    train = completion(run, cfg, data, 17)
    gate_path = encoder/'initial_validation_quality.json'
    record = json.loads(gate_path.read_bytes())
    original = {'accuracy_min': .95, 'exact_case_min': .50, 'majority_gain_min': .15,
                'programs': 32, 'replicates': 4}
    if not cfg['quality_gate']['enabled'] or any(cfg['quality_gate'][key] != v for key, v in original.items()):
        raise ValueError('Encoder quality policy differs from the frozen thresholds')
    if not validate_quality(run, cfg, data, 17, record):
        raise ValueError('Frozen Qwen3 encoder gate must pass before raw StateBench execution')
    return cfg, data, encoder/'best.pt', {
        'encoder_sha256': sha(encoder/'best.pt'), 'quality_sha256': sha(gate_path), 'steps': train['steps'],
        'accuracy': record['accuracy'], 'exact_case_accuracy': record['exact_case_accuracy'],
        'majority_gain': record['accuracy'] - record['majority_label_reference_accuracy'],
    }


@torch.no_grad()
def read_cases(core, head, cases, batch_size):
    # Frames are derived only from the raw prompt. Release annotations never enter the reader.
    frames = [frame for case in cases for frame in case.frames]
    predictions = []
    tokens = 0
    torch.cuda.synchronize(core.device)
    started = perf_counter()
    for offset in range(0, len(frames), batch_size):
        features, count = extract_features(core, frames[offset:offset + batch_size])
        predictions.extend(tuple(x) for x in decode_heads(head(features)).cpu().tolist())
        tokens += count
    torch.cuda.synchronize(core.device)
    ended = perf_counter()
    by_case = []
    offset = 0
    for case in cases:
        by_case.append(tuple(predictions[offset:offset + len(case.frames)]))
        offset += len(case.frames)
    return by_case, {'frames': len(frames), 'unpadded_tokens': tokens, 'seconds': ended - started,
                     'cross_case_batch_limit': batch_size}


def reader_counts(cases, predictions):
    rows = []
    for case, predicted in zip(cases, predictions, strict=True):
        pairs = list(zip(case.reference_edits, predicted, strict=True))
        rows.append({'case': case.case_id, 'family': case.family, 'frames': len(pairs),
                     'exact_frames': sum(a == b for a, b in pairs),
                     'true_edits': sum(a[0] != IGNORED for a, _ in pairs),
                     'correct_edits': sum(a[0] != IGNORED and a == b for a, b in pairs),
                     'spurious_edits': sum(a[0] == IGNORED and b[0] != IGNORED for a, b in pairs)})
    return rows


class AffineWriter:
    """Exact set/copy and per-increment least-squares affine writes on the same code."""
    def __init__(self, device):
        integers = torch.arange(VALUES)
        before = encode(integers, BITS)
        design = torch.cat((before, torch.ones(VALUES, 1)), -1).double()
        targets = encode((integers[None, :] + integers[:, None]) % VALUES, BITS)
        self.matrices = (torch.linalg.pinv(design) @ targets.double()).float().to(device)

    def __call__(self, state, edits):
        kind, target, old, operand = select_operands(state, edits)
        inc = edits[:, 2].clamp_max(VALUES - 1)
        augmented = torch.cat((old, torch.ones_like(old[:, :1])), -1)
        incremented = torch.bmm(augmented[:, None, :], self.matrices[inc]).squeeze(1)
        new = state.clone()
        new[torch.arange(len(state), device=state.device), target] = torch.where(
            (kind == ADD)[:, None], incremented, operand)
        return new


def symbolic_replay(edits):
    # Source reads before a (predicted) first write have the same default zero code as the learned models.
    state = [0] * SLOTS
    written = set()
    for kind, target, arg in edits:
        if kind == IGNORED:
            continue
        if kind == SET:
            state[target] = arg
        elif kind == COPY:
            state[target] = state[arg]
        else:
            state[target] = (state[target] + arg) % VALUES
        written.add(target)
    return {NAMES[i]: state[i] for i in sorted(written)}


def evaluate_replay(cases, predicted):
    started = perf_counter()
    outputs = [symbolic_replay(edits) for edits in predicted]
    seconds = perf_counter() - started
    return {'query_seconds': seconds,
            'serialized_raw_utf8_bytes': [len(case.text.encode()) for case in cases],
            'rows': [{'case': c.case_id, 'family': c.family, 'prediction': y, 'correct': c.expected == y}
                     for c, y in zip(cases, outputs, strict=True)]}


def grammar_reference(cases):
    start = perf_counter()
    predictions = [exact_execute(map(exact_grammar, frame_text(case.text))) for case in cases]
    elapsed = perf_counter() - start
    return {'seconds_including_exact_grammar': elapsed,
            'rows': [{'case': case.case_id, 'prediction': prediction, 'correct': prediction == case.expected}
                     for case, prediction in zip(cases, predictions, strict=True)]}


@torch.no_grad()
def rollout_batch(method, cases, predicted, device):
    total = len(cases)
    steps = max(len(case.frames) for case in cases)
    pred = torch.full((steps, total, 3), IGNORED, dtype=torch.long)
    oracle = pred.clone()
    for i, (case, edits) in enumerate(zip(cases, predicted, strict=True)):
        pred[:len(edits), i] = torch.tensor(edits)
        oracle[:len(case.frames), i] = torch.tensor(case.reference_edits)
    # Precompute the active addresses so the GPU performs no per-frame scalar filtering.
    planned = [(torch.where(p[:, 0] != IGNORED)[0].to(device), p[p[:, 0] != IGNORED].to(device),
                torch.where(y[:, 0] != IGNORED)[0], y[y[:, 0] != IGNORED]) for p, y in zip(pred, oracle)]
    values = torch.zeros(total, SLOTS, dtype=torch.long)
    known = torch.zeros_like(values, dtype=torch.bool)
    written = known.to(device)
    state = encode(values, BITS).to(device)
    whole = torch.ones(total, dtype=torch.bool, device=device)
    counts = torch.zeros(total, 4, dtype=torch.long, device=device)
    torch.cuda.synchronize(device)
    start = perf_counter()
    timing = []
    for rows, edits, gt_rows, gt_edits in planned:
        if rows.numel():
            tick = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            tick.record()
            state[rows] = method(state[rows], edits)
            written[rows, edits[:, 1]] = True
            end.record()
            timing.append((tick, end))
        previous = values.clone()
        before_known = known.clone()
        if len(gt_rows):
            kind, target, argument = gt_edits.T
            source = torch.where(kind == COPY, argument, 0)
            replacement = torch.where(kind == COPY, values[gt_rows, source], argument)
            replacement = torch.where(kind == ADD, (values[gt_rows, target] + argument) % VALUES, replacement)
            values[gt_rows, target] = replacement
            known[gt_rows, target] = True
        same = (decode(state) == values.to(device)) & written
        # The first or later hallucinated write to an absent variable invalidates the trajectory.
        whole &= (same | ~known.to(device)).all(1) & ~(written & ~known.to(device)).any(1)
        if len(gt_rows):
            changed = (before_known & (previous != values)).to(device)
            stable = (before_known & (previous == values)).to(device)
            counts[gt_rows.to(device)] += torch.stack(((same & changed).sum(1), changed.sum(1),
                                                        (same & stable).sum(1), stable.sum(1)), dim=1)[gt_rows.to(device)]
    torch.cuda.synchronize(device)
    observed = decode(state).cpu().tolist()
    flags = written.cpu().tolist()
    whole = whole.cpu().tolist()
    counts = counts.cpu().tolist()
    rows = []
    for case, prediction, mask, trajectory, count in zip(cases, observed, flags, whole, counts, strict=True):
        result = {name: prediction[i] for i, name in enumerate(NAMES) if mask[i]}
        rows.append({'case': case.case_id, 'source': case.source_id, 'family': case.family,
                     'final_exact': result == case.expected, 'whole_trajectory_exact': trajectory,
                     'prediction': result, 'changed_correct': count[0], 'changed_total': count[1],
                     'retained_correct': count[2], 'retained_total': count[3]})
    return rows, sum(first.elapsed_time(last) for first, last in timing) / 1000, perf_counter() - start


def evaluate_stream(method, cases, predicted, device):
    results = []
    update_time = 0.
    wall_time = 0.
    order = sorted(range(len(cases)), key=lambda i: (len(cases[i].frames), cases[i].case_id))
    for offset in range(0, len(order), 48):
        ids = order[offset:offset + 48]
        rows, update, wall = rollout_batch(method, [cases[i] for i in ids], [predicted[i] for i in ids], device)
        results.extend(rows)
        update_time += update
        wall_time += wall
    return {'resident_bytes_per_case': SLOTS * (BITS * 4 + 1), 'gpu_update_seconds': update_time,
            'suite_wall_with_scorer_seconds': wall_time, 'rows': results}


def summarize(rows):
    hits = defaultdict(lambda: [0, 0, 0])
    for row in rows:
        group = hits[row['family']]
        group[0] += 1
        group[1] += int(row['final_exact'])
        group[2] += int(row['whole_trajectory_exact'])
    return dict(hits)


def execute(args):
    if args.output.exists() or args.reader_weights.exists():
        raise FileExistsError('Use a new output and reader weights path')
    torch.set_num_threads(1)
    cfg, data, weights, gate = passing_encoder(args.encoder)
    device = torch.device('cuda:0')
    name = torch.cuda.get_device_name(device)
    if not name.startswith('NVIDIA A100'):
        raise ValueError(f'This evaluation requires A100, found {name}')
    core, _ = restore_encoder(cfg, 17, device, weights, False, data['sha256'])
    core.freeze()
    head, training = fit_reader(core)
    torch.save(head.cpu().state_dict(), args.reader_weights)
    head.to(device)
    cases, provenance = load_raw_cases(args.data)
    torch.cuda.reset_peak_memory_stats(device)
    predicted, raw = read_cases(core, head, cases, 256)
    raw['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
    counts = reader_counts(cases, predicted)
    raw['exact_frames'] = sum(r['exact_frames'] for r in counts)
    raw['true_edits'] = sum(r['true_edits'] for r in counts)
    raw['correct_edits'] = sum(r['correct_edits'] for r in counts)
    raw['spurious_edits'] = sum(r['spurious_edits'] for r in counts)
    print({'raw_text_reader': raw}, flush=True)
    replay_edits, replay_reader = read_cases(core, head, cases, 256)
    if replay_edits != predicted:
        raise RuntimeError('Non-identical event prediction under text replay')
    replay = evaluate_replay(cases, replay_edits)
    symbolic = evaluate_stream(symbolic_step, cases, predicted, device)
    replay_results = {r['case']: r['prediction'] for r in replay['rows']}
    if replay_results != {r['case']: r['prediction'] for r in symbolic['rows']}:
        raise RuntimeError('Streaming and replay symbolic execution differ')
    exact = grammar_reference(cases)
    affine = evaluate_stream(AffineWriter(device), cases, predicted, device)
    print({'affine': summarize(affine['rows']), 'symbolic': summarize(symbolic['rows'])}, flush=True)
    runs = []
    for seed in SEEDS:
        soft, projected, certificate = fit_local_writers(seed, VALUES)
        delta, delta_training = fit_gated_delta(seed, SLOTS, VALUES, BITS, False, 600)
        routed, routed_training = fit_gated_delta(seed, SLOTS, VALUES, BITS, True, 600)
        methods = {'local_projected': projected, 'local_soft': soft,
                   'gated_delta': delta, 'gated_delta_routed': routed}
        results = {}
        for key, method in methods.items():
            results[key] = evaluate_stream(method.to(device), cases, predicted, device)
        runs.append({'seed': seed, 'methods': results, 'certificate': certificate,
                     'delta_training': delta_training, 'routed_training': routed_training})
        print({'seed': seed, 'raw_statebench': {method: summarize(x['rows']) for method, x in results.items()}}, flush=True)
    atomic_json(args.output, {
        'scope': 'Raw integer-code-modular input; one common learned Qwen3 event reader and a fixed late all-variable query',
        'device': name, 'torch': torch.__version__, 'numpy': np.__version__, 'encoder_gate': gate,
        'data': provenance, 'cases': len(cases), 'reader_weights_sha256': sha(args.reader_weights),
        'reader_training': training, 'reader_eval': raw, 'reader_rows': counts,
        'reader_replay': replay_reader, 'symbolic_with_learned_reader': symbolic,
        'symbolic_text_replay': replay, 'affine_with_learned_reader': affine,
        'symbolic_exact_grammar': exact, 'runs': runs,
        'source_sha256': {p.name: sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path(__file__).parent.glob('*.py'))},
    }, replace=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reader-weights', type=Path, required=True)
    execute(parser.parse_args())
