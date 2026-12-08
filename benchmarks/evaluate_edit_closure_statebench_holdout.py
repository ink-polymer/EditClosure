"""Replay the original matched StateBench weights on the fixed screening roster."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from experiments.io import atomic_json, sha
from .cross_syntax_data import integer_edit, read_bundle
from .matched_statebench_data import state_vector
from .matched_torch import FullContext, eval_projected, foundation, init_projector, packed_tokens, program
from .raw_statebench_data import IGNORED, VALUES, load_raw_cases
from .run_raw_statebench import symbolic_replay


NATIVE = ('4k', '16k', '32k')
ARMS = ('projected', 'routed_nfsm', 'qwen_full', 'qwen_lora')


def matched_catalog(original, expected):
    previous = original/'benchmarks'/'matched-factorized'
    names = ('projected', 'routed', 'qwen', 'qwen_lora')
    records = {name: json.loads((previous/f'{name}.json').read_bytes()) for name in names}
    weights = ('projected', 'qwen', 'qwen_lora')
    for name in names:
        if sha(previous/f'{name}.json') != expected[f'{name}.json']:
            raise ValueError(f'Archived matched report changed: {name}')
    for name in weights:
        if sha(previous/f'{name}.pt') != expected[f'{name}.pt']:
            raise ValueError(f'Archived matched checkpoint changed: {name}')
    shared = ('data_sha256', 'tokens_sha256', 'training_examples', 'epochs', 'iterations', 'seed', 'slots', 'gate',
              'balanced_state_loss', 'factorized_state_loss')
    if any(r[k] != records['projected'][k] for r in records.values() for k in shared):
        raise ValueError('The original matched supervision or quality gate differs')
    routed = records['routed']['details']
    if not routed['same_public_routing_as_projector'] or routed['extracted_table_entries'] != VALUES**2:
        raise ValueError('Expected the archived certificate for the public modular transition table')
    if not records['qwen_lora']['details']['adapted_gate']['passed']:
        raise ValueError('The archived adapted Qwen failed its independent quality gate')
    for name in ('qwen', 'qwen_lora'):
        if records[name]['details']['task_weights_sha256'] != expected[f'{name}.pt']:
            raise ValueError(f'{name} report did not use the archived readout weights')
    return previous, records


def inputs_for(bucket, bundles, roster):
    path = bundles/('cross.jsonl' if bucket == 'cross' else f'{bucket}.jsonl')
    with path.open() as f:
        header = json.loads(next(f))
    if header['screening_manifest'] != sha(roster):
        raise ValueError(f'{bucket} is not bound to the locked holdout roster')
    if bucket == 'cross':
        _, specs, groups = read_bundle(path)
    else:
        cases, _ = load_raw_cases(path)
        groups, specs = {bucket: cases}, {}
    expected = {(cell['bucket'], s['example'], s['source'], cell['family'])
                for cell in json.loads(roster.read_bytes())['cells']
                if cell['bucket'] in groups for s in cell['samples']}
    actual = [(name, c.case_id, c.source_id, c.family) for name, cases in groups.items() for c in cases]
    if len(set(actual)) != len(actual) or set(actual) != expected:
        raise ValueError('The bundled holdout IDs differ from the predeclared groups')
    surfaces = {}
    for name, cases in groups.items():
        raw = [c.text+'\nFinal state:' for c in cases]
        surfaces[name, 'raw'] = cases, raw
        if name in specs:
            adapted = []
            for c in cases:
                edits = (specs[name].edit(frame) for frame in c.frames)
                adapted.append('Track the current value of each variable after executing the assignments.\n'
                               +'\n'.join(integer_edit(e) for e in edits if e[0] != IGNORED)+'\nFinal state:')
            surfaces[name, 'adapted'] = cases, adapted
    return surfaces


def qwen_model(core, checkpoint, model_report):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    details = model_report['details']
    expected = {n: p for n, p in core.backbone.base.named_parameters() if n in saved['qwen_lora']}
    if set(expected) != set(saved['qwen_lora']) or bool(expected) != bool(details['lora_tail_layers']):
        raise ValueError('The archived Qwen adapters do not match the admitted backbone')
    with torch.no_grad():
        for name, parameter in expected.items():
            parameter.copy_(saved['qwen_lora'][name])
    model = FullContext(core, details['attention_readout']).to(core.device).eval()
    model.read.load_state_dict(saved['readout'], strict=True)
    return model


@torch.no_grad()
def qwen_predict(model, tokenizer, text, device):
    ids, lengths = packed_tokens([{'text': s} for s in text], tokenizer)
    if max(lengths) > model.enc.base.config.max_position_embeddings:
        raise ValueError('Raw program exceeds the original Qwen3 position limit')
    values = []
    batch = 1 if max(lengths) > 8192 else 8
    for i in range(0, len(ids), batch):
        ln = torch.as_tensor(lengths[i:i+batch], device=device, dtype=torch.long)
        tokens = torch.as_tensor(ids[i:i+batch, :int(ln.max())], device=device, dtype=torch.long)
        logits = model(tokens, ln)
        guess = torch.where(logits[..., VALUES] >= 0, VALUES, logits[..., :VALUES].argmax(-1))
        values.extend(guess.cpu().tolist())
        if (i + batch) % 16 == 0:
            print('whole-program cases', min(i+batch, len(ids)), '/', len(ids), flush=True)
    return values


def run(args):
    torch.set_num_threads(1)
    lock = json.loads(args.freeze.read_bytes())
    if (lock['source'] != sha(__file__) or lock['roster'] != sha(args.roster)
            or lock['arms'] != list(ARMS)):
        raise ValueError('Evaluation source, roster, or primary comparisons were changed')
    payload = args.bundles/('cross.jsonl' if args.bucket == 'cross' else f'{args.bucket}.jsonl')
    if lock['bundles'][payload.name] != sha(payload):
        raise ValueError('Screening bundle changed after the freeze')
    weights, archived = matched_catalog(args.original, lock['matched_files'])
    core, gate = foundation(args.original/'refined')
    if gate != archived['projected']['gate']:
        raise ValueError('Expected the original passing Qwen3 and quality thresholds')
    core.backbone.base.set_attn_implementation('sdpa')
    core.backbone.max_length = core.backbone.base.config.max_position_embeddings
    surfaces = inputs_for(args.bucket, args.bundles, args.roster)
    projector, _ = init_projector()
    projector.load_state_dict(torch.load(weights/'projected.pt', map_location='cpu', weights_only=True), strict=True)
    projector.to(core.device).eval()
    data = {}
    for (name, view), (cases, texts) in surfaces.items():
        # The original matched router uses the native grammar in both arms.
        routes = [program(s) for s in texts]
        projected = eval_projected(projector, routes, core.device)
        # The original NFSM report certified the full exact modular table.
        nfsm = [state_vector(symbolic_replay(r)) for r in routes]
        if projected != nfsm:
            raise ValueError(f'Exact same-route implementations disagree: {name}/{view}')
        data[name, view] = {'projected': projected, 'routed_nfsm': nfsm}
        print(name, view, 'matched routes complete', flush=True)
    # Apply tail adapters last so the fixed readout sees the unmodified admitted encoder.
    for name, arm in (('qwen', 'qwen_full'), ('qwen_lora', 'qwen_lora')):
        model = qwen_model(core, weights/f'{name}.pt', archived[name])
        for (bucket, view), (_, texts) in surfaces.items():
            data[bucket, view][arm] = qwen_predict(model, core.backbone.tokenizer, texts, core.device)
            print(bucket, view, arm, 'complete', flush=True)
    records = []
    for (bucket, view), (cases, _) in surfaces.items():
        report = data[bucket, view]
        for i, case in enumerate(cases):
            reference = state_vector(case.expected)
            predictions = {name: report[name][i] for name in ARMS}
            records.append({'bucket': bucket, 'surface': view, 'key': case.case_id, 'source': case.source_id,
                            'family': case.family, 'labels': reference, 'predictions': predictions,
                            'exact': {name: x == reference for name, x in predictions.items()}})
    atomic_json(args.output, {'bucket': args.bucket, 'freeze': sha(args.freeze), 'encoder_gate': gate,
                'device': torch.cuda.get_device_name(core.device), 'records': records}, replace=False)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for flag in ('original', 'bundles', 'roster', 'freeze', 'output'):
        cli.add_argument('--'+flag, type=Path, required=True)
    cli.add_argument('--bucket', choices=(*NATIVE, 'cross'), required=True)
    run(cli.parse_args())
