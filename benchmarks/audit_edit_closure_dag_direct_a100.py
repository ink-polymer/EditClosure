"""Compare original and regrouped direct queries on archived A100 trajectories."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from experiments.data import Program, context_text
from experiments.io import atomic_json, read_frozen_run, sha, source_manifest, sync, versions
from experiments.run import restore_encoder, validate_trajectory
from . import audit_edit_closure_dag_direct_reuse as direct


SEED, ARM = 17, 'fresh_direct'


def archive_inputs(root):
    manifest, config, data, _ = read_frozen_run(root)
    if (manifest['hardware']['gpu_name'] != direct.formal.GPU
            or source_manifest() != manifest['source_sha256']):
        raise ValueError('Use the archived A100 run with its original source snapshot')
    checkpoint = root/f'seed_{SEED}/encoder/best.pt'
    evaluation = root/f'seed_{SEED}/evaluation/{ARM}.json'
    summary = json.loads(evaluation.read_bytes())
    if (summary['method'] != ARM or summary['seed'] != SEED or summary['status'] != 'complete'
            or summary['data_sha256'] != data['sha256'] or summary['encoder_sha256'] != sha(checkpoint)):
        raise ValueError('The archived direct evaluation has different inputs or weights')
    schedules = config['evaluation']['schedules']
    steps = max(config['evaluation']['horizons'])
    groups = {}
    for group in direct.formal.GROUPS:
        entry = data['splits'][group][0]
        trajectories = {}
        for schedule in schedules:
            path = evaluation.parent/f'{ARM}_shards/{group}_{entry["id"]}_{schedule}.json'
            digest = sha(path)
            if digest != summary['raw_shards'][path.relative_to(root).as_posix()]:
                raise ValueError(f'The archived direct trajectory changed for {group}/{schedule}')
            shard = json.loads(path.read_bytes())
            validate_trajectory(shard, entry, config, SEED, ARM, group, schedule, 0, summary['identity'])
            trajectories[schedule] = {'archive_sha256': digest, 'archive_vectors': shard['prediction_trace'],
                'meter': shard['cost']['meter'], 'batches': list(direct.logical_batches(config, entry, (schedule,), steps))}
        groups[group] = (entry, trajectories)
    binding = {'archive_manifest': sha(root/'manifest.json'), 'archive_evaluation': sha(evaluation),
               'archive_encoder': sha(checkpoint), 'data_sha256': data['sha256'], 'steps': steps,
               'archived_versions': manifest['versions'], 'state_layout': config['model']['state_layout']}
    return config, checkpoint, groups, binding


def standard(core, graph, logical):
    return [core.direct([context_text(graph, roots)], torch.tensor([nodes], device=core.device))[0].cpu()
            for roots, nodes in logical]


def regrouped(core, graph, logical):
    widths, shapes = direct.layout(core.backbone.tokenizer, graph, logical)
    results = {}
    for (size, width), slots in shapes.items():
        columns = [sorted(items) for items in slots]
        for i in range(max(map(len, columns))):
            batch = [items[min(i, len(items)-1)] for items in columns]
            logits = direct.packed_logits(core, graph, batch, width).cpu()
            for position, items in enumerate(columns):
                if i < len(items):
                    results[size, width, position, items[i]] = logits[position].clone()
    outputs = []
    for roots, nodes in logical:
        width = max(widths(roots)[node] for node in nodes)
        outputs.append(torch.stack([results[len(nodes), width, i, (roots, node)] for i, node in enumerate(nodes)]))
    return outputs


def time_path(core, graph, logical, path):
    core.meter.counts.clear()
    sync(core.device)
    started = perf_counter()
    with torch.inference_mode():
        logits = path(core, graph, logical)
    sync(core.device)
    return logits, {'seconds': perf_counter()-started, 'meter': dict(core.meter.counts)}


def vector_evidence(batches, outputs, nodes):
    vectors, hashes = [], []
    current = {}
    for (_, indices), scores in zip(batches, outputs, strict=True):
        if scores.shape != (len(indices), 2) or not torch.isfinite(scores).all():
            raise ValueError('The direct comparator returned malformed or non-finite logits')
        if set(indices) & current.keys():
            raise ValueError('The original query schedule repeated a node within a frame')
        current.update(zip(indices, scores, strict=True))
        if len(current) == nodes:
            state = torch.stack([current[i] for i in range(nodes)]).contiguous()
            vectors.append(''.join(map(str, state.argmax(-1).tolist())))
            hashes.append(sha256(state.view(torch.uint8).numpy()).hexdigest())
            current.clear()
    if current:
        raise ValueError('A direct prediction frame did not cover all nodes')
    return vectors, hashes


def comparison(graph, trajectories, baseline, packed, relevant_meters):
    evidence, offset = {}, 0
    for schedule, case in trajectories.items():
        batches = case['batches']
        end = offset+len(batches)
        vectors, hashes = vector_evidence(batches, baseline[offset:end], graph.n)
        reassembled, packed_hashes = vector_evidence(batches, packed[offset:end], graph.n)
        evidence[schedule] = {'archive_sha256': case['archive_sha256'], 'archive_vectors': case['archive_vectors'],
            'standard_vectors': vectors, 'regrouped_vectors': reassembled,
            'standard_logit_sha256': hashes, 'regrouped_logit_sha256': packed_hashes}
        offset = end
    if offset != len(baseline) or offset != len(packed):
        raise ValueError('The comparison returned an unexpected set of query batches')
    expected_meter = sum((Counter(c['meter']) for c in trajectories.values()), Counter())
    same_workload = relevant_meters['standard']['meter'] == expected_meter
    passed = same_workload and all(r['standard_vectors'] == r['archive_vectors'] == r['regrouped_vectors']
                            and r['standard_logit_sha256'] == r['regrouped_logit_sha256'] for r in evidence.values())
    return {'standard_meter_matches_archive': same_workload, 'passed': passed, 'trajectories': evidence}


def run(config, checkpoint, groups, binding, output):
    gpu = direct.formal.GPU
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != gpu:
        raise ValueError(f'Expose one {gpu} to run the direct parity pilot')
    if output.exists():
        raise FileExistsError(output)
    core, _ = restore_encoder(config, SEED, torch.device('cuda'), checkpoint, False, binding['data_sha256'])
    core.freeze()
    paths = {'standard': standard, 'regrouped': regrouped}
    groups_report = {}
    for group, (entry, trajectories) in groups.items():
        graph = Program.from_dict(entry['program'])
        logical = [batch for case in trajectories.values() for batch in case['batches']]
        for path in paths.values():
            time_path(core, graph, logical[:1], path)
        rounds = []
        for order in (tuple(paths), tuple(reversed(paths))):
            logits, times = {}, {}
            for name in order:
                logits[name], times[name] = time_path(core, graph, logical, paths[name])
            report = comparison(graph, trajectories, logits['standard'], logits['regrouped'], times)
            rounds.append({'order': order, 'timing': times, **report})
        groups_report[group] = {'program_id': entry['id'], 'rounds': rounds}
    records = [r for g in groups_report.values() for r in g['rounds']]
    passed = all(r['passed'] for r in records)
    if sum(r['timing']['regrouped']['meter']['direct_read_calls'] for r in records) >= sum(
            r['timing']['standard']['meter']['direct_read_calls'] for r in records):
        raise ValueError('The pilot did not exercise fewer physical query batches')
    atomic_json(output, {'stage': 'archived_dag_direct_a100_regrouping', 'source': sha(__file__),
                'planner': sha(direct.__file__), 'device': gpu, 'versions': versions(),
                'cuda_version': torch.version.cuda, 'cpu_threads': torch.get_num_threads(),
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'archive': binding, 'passed': passed, 'groups': groups_report})
    if not passed:
        raise ValueError(f'A100 direct parity failed. Diagnostic retained at {output}')
    print(f'Verified direct parity for {len(groups_report)} groups and {len(records)} timed rounds', flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('check', 'run'))
    cli.add_argument('--archive', type=Path, required=True)
    cli.add_argument('--output', type=Path)
    args = cli.parse_args()
    if args.mode == 'run' and args.output is None:
        cli.error('--output is required in run mode')
    source = archive_inputs(args.archive)
    if args.mode == 'check':
        cases = sum(len(trajectories) for _, trajectories in source[2].values())
        print(f'Checked {cases} original direct trajectories and encoder provenance', flush=True)
    else:
        run(*source, args.output)
