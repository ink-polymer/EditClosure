"""Resume the two frozen whole-program StateBench controls at batch boundaries."""

from argparse import ArgumentParser
from inspect import getsourcefile, unwrap
from pathlib import Path

import torch

from experiments.data import digest
from experiments.io import atomic_json, read_frozen_run, seed_lock, sha, source_manifest, versions
from . import edit_closure_statebench_rescreen as rescreen


ARMS = (('qwen', 'qwen_full'), ('qwen_lora', 'qwen_lora'))
BASE_RECEIPT = Path(__file__).with_name('results')/'edit_closure_blind_intake_20261126/frozen-qwen-cpu/base-model.json'


def batches(rows, tokenizer):
    _, lengths = rescreen.packed_tokens(rows, tokenizer)
    size = 1 if max(lengths) > 8192 else 8
    return [rows[i:i+size] for i in range(0, len(rows), size)]


def validate_readout(_model, inputs, logits):
    """Reject invalid model output before it is decoded and checkpointed."""
    ids, _ = inputs
    if (not isinstance(logits, torch.Tensor) or logits.shape != (len(ids), rescreen.SLOTS, rescreen.VALUES+1)
            or not logits.is_floating_point()):
        raise ValueError('Whole-program StateBench Qwen3 returned malformed readout scores')
    if not bool(torch.isfinite(logits).all()):
        raise ValueError('Whole-program StateBench Qwen3 returned non-finite readout scores')


def publish(path, record):
    if path.is_file():
        if rescreen.read(path) != record:
            raise ValueError(f'The existing StateBench record differs from this run: {path}')
    else:
        atomic_json(path, record)


def resume_batches(directory, identity, groups, evaluate=None, *, allow_missing=False):
    if allow_missing and evaluate is not None:
        raise ValueError('Partial StateBench verification must be read-only')
    manifest = {'version': 1, **identity,
                'batches': {k: [digest(batch) for batch in slices] for k, slices in groups.items()}}
    manifest_file = directory/'manifest.json'
    if evaluate is None:
        if not manifest_file.is_file() or rescreen.read(manifest_file) != manifest:
            raise ValueError(f'Missing or mismatched StateBench batch manifest: {manifest_file}')
    else:
        publish(manifest_file, manifest)
    seal = digest(manifest)
    expected = {f'{i:02d}-{j:05d}.json'
                for i, slices in enumerate(groups.values()) for j in range(len(slices))}
    if {p.name for p in directory.glob('[0-9]*.json')} - expected:
        raise ValueError(f'Unexpected StateBench batch in {directory}')

    results = {}
    for i, (group, slices) in enumerate(groups.items()):
        vectors = results[group] = []
        reused = 0
        for j, (rows, input_digest) in enumerate(zip(slices, manifest['batches'][group], strict=True)):
            path = directory/f'{i:02d}-{j:05d}.json'
            present = path.is_file()
            if present:
                checkpoint = rescreen.read(path)
                states = checkpoint.get('states') if isinstance(checkpoint, dict) else None
                reused += 1
            elif allow_missing:
                vectors.extend([None]*len(rows))
                continue
            elif evaluate is None:
                raise ValueError(f'Missing StateBench batch receipt: {path}')
            else:
                states = evaluate(rows)
            if (not isinstance(states, list) or len(states) != len(rows)
                    or any(not isinstance(s, list) or len(s) != rescreen.SLOTS
                           or any(type(v) is not int or not 0 <= v <= rescreen.VALUES for v in s) for s in states)):
                raise ValueError(f'Invalid StateBench terminal vectors in {path}')
            row = {'group': group, 'input': input_digest, 'states': states}
            record = {**row, 'digest': digest({'manifest': seal, **row})}
            if present:
                if checkpoint != record:
                    raise ValueError(f'The StateBench batch input or digest changed: {path}')
            else:
                publish(path, record)
            vectors.extend(states)
            if evaluate is not None and ((j+1) % 16 == 0 or j+1 == len(slices)):
                print(identity['arm'], group, j+1, '/', len(slices), f'({reused} reused)', flush=True)
    return results


def checked_qwen_output(path, groups, schedules, expected, lock_models):
    """Reassemble the two frozen arms from their completed batch receipts."""
    packet = rescreen.read(path)
    parts = path.with_name(path.name+'.parts')
    assembled = {k: [{'id': row['id']} for row in rows] for k, rows in groups.items()}
    runtime = None
    manifests = {}
    for name, arm in ARMS:
        folder = parts/name
        file = folder/'manifest.json'
        if not file.is_file():
            raise ValueError(f'Missing completed StateBench batch manifest: {file}')
        manifest = rescreen.read(file)
        common = {k: manifest.get(k) for k in ('versions', 'cuda')}
        if (not isinstance(common['versions'], dict) or not isinstance(common['cuda'], str) or not common['cuda']
                or any(not common['versions'].get(k) for k in ('python', 'torch', 'numpy', 'transformers'))
                or (runtime is not None and common != runtime)):
            raise ValueError(f'Inconsistent StateBench runtime for {arm}')
        runtime = common
        identity = {**expected, **common, 'arm': arm, 'checkpoint': lock_models[f'{name}.pt']}
        for group, vectors in resume_batches(folder, identity, schedules).items():
            for row, state in zip(assembled[group], vectors, strict=True):
                row[arm] = state
        manifests[arm] = sha(file)
    rebuilt = {'stage': 'statebench_paired_qwen', **{k: expected[k] for k in ('lock', 'routes', 'device', 'gate')},
               'groups': assembled}
    if packet != rebuilt:
        raise ValueError('The final whole-program Qwen3 outputs differ from their verified batches')
    return {'packet': sha(path), 'manifests': manifests, 'batches_per_arm': sum(map(len, schedules.values()))}


def verify_completed(args):
    from transformers import AutoTokenizer

    lock, groups = rescreen.routed_packet(args)
    _, archived = rescreen.matched_catalog(args.original, lock['models'])
    manifest = rescreen.read(args.original/'refined'/'manifest.json')
    cfg = manifest['config']['model']
    base = rescreen.read(BASE_RECEIPT)
    if (cfg['hf_model'], cfg['hf_revision']) != (base['model'], base['revision']):
        raise ValueError('Qwen3 replay requires the original tokenizer revision')
    tokenizer = AutoTokenizer.from_pretrained(cfg['hf_model'], revision=cfg['hf_revision'], local_files_only=True,
                                              trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    schedules = {k: batches(rows, tokenizer) for k, rows in groups.items()}
    expected = {'lock': sha(args.lock), 'routes': sha(args.routes), 'device': manifest['hardware']['gpu_name'],
                'source': digest(manifest['source_sha256']), 'runner': sha(__file__),
                'predictor': sha(getsourcefile(unwrap(rescreen.qwen_predict))), 'dtype': cfg['hf_dtype'],
                'base': base['sha256'], 'gate': archived['projected']['gate']}
    return checked_qwen_output(args.output, groups, schedules, expected, lock['models'])


def predict(args):
    from huggingface_hub import hf_hub_download

    lock, groups = rescreen.routed_packet(args)
    weights, archived = rescreen.matched_catalog(args.original, lock['models'])
    manifest, *_ = read_frozen_run(args.original/'refined')
    if source_manifest() != manifest['source_sha256']:
        raise ValueError('Launch from the archived Qwen3 training source snapshot')
    device = torch.device('cuda:0')
    expected_device = rescreen.read(args.original/'benchmarks'/'matched-factorized'/'nfsm.json')['device']
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(device) != expected_device:
        raise ValueError(f'Whole-program StateBench controls require the original {expected_device}')
    model_config = manifest['config']['model']
    base = rescreen.read(BASE_RECEIPT)
    if (model_config['hf_model'], model_config['hf_revision']) != (base['model'], base['revision']):
        raise ValueError('The archived Qwen3 base revision changed')
    base_file = Path(hf_hub_download(base['model'], 'model.safetensors', revision=base['revision'], local_files_only=True))
    if base_file.stat().st_size != base['bytes'] or sha(base_file) != base['sha256']:
        raise ValueError('The cached Qwen3 base weights changed')
    core, gate = rescreen.foundation(args.original/'refined')
    if gate != archived['projected']['gate']:
        raise ValueError('The original passing Qwen3 checkpoint changed')
    core.backbone.base.set_attn_implementation('sdpa')
    core.backbone.max_length = core.backbone.base.config.max_position_embeddings
    tokenizer = core.backbone.tokenizer
    job = {k: batches(rows, tokenizer) for k, rows in groups.items()}
    results = {k: [{'id': row['id']} for row in rows] for k, rows in groups.items()}
    seal, routes = sha(args.lock), sha(args.routes)
    runtime = {'lock': seal, 'routes': routes, 'device': expected_device, 'source': digest(manifest['source_sha256']),
               'runner': sha(__file__), 'predictor': sha(getsourcefile(unwrap(rescreen.qwen_predict))),
               'versions': versions(), 'cuda': torch.version.cuda, 'dtype': model_config['hf_dtype'], 'base': base['sha256'],
               'gate': gate}
    parts = args.output.with_name(args.output.name+'.parts')
    with seed_lock(parts/'active.lock'):
        for name, key in ARMS:
            model = rescreen.qwen_model(core, weights/f'{name}.pt', archived[name])
            identity = {**runtime, 'arm': key, 'checkpoint': lock['models'][f'{name}.pt']}
            with model.register_forward_hook(validate_readout):
                predictions = resume_batches(parts/name, identity, job, lambda rows: rescreen.qwen_predict(
                    model, tokenizer, [r['text'] for r in rows], core.device))
            for group, vectors in predictions.items():
                for row, state in zip(results[group], vectors, strict=True):
                    row[key] = state
        publish(args.output, {'stage': 'statebench_paired_qwen', 'lock': seal, 'routes': routes, 'gate': gate,
                              'device': expected_device, 'groups': results})


def main():
    cli = ArgumentParser(description=__doc__)
    for field in ('lock', 'routes', 'original', 'output'):
        cli.add_argument('--'+field, type=Path, required=True)
    torch.set_num_threads(2)
    predict(cli.parse_args())


if __name__ == '__main__':
    main()
