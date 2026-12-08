"""Count repeated direct Qwen3 inputs and check a width-preserving replay."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

from transformers import AutoTokenizer

from experiments.data import Program, apply_edit, context_text, sample_case
from experiments.io import atomic_json, read_frozen_run, sha
from experiments.run import evaluation_case_seed, query_batches
from . import edit_closure_formal_dag as formal


def logical_batches(config, entry, schedules, steps):
    core = SimpleNamespace(cfg=config['model'])
    for schedule in schedules:
        rng = Random(evaluation_case_seed(config, entry, schedule))
        case = sample_case(entry, rng, max(config['evaluation']['horizons']), config['protocol'], schedule)
        roots = case['initial']
        for step in range(steps+1):
            if step:
                edit = case['edits'][step-1]
                roots = apply_edit(roots, edit['index'], edit['new'])
            for nodes in query_batches(core, case['program'].n, rng):
                yield tuple(roots), tuple(nodes)


def layout(tokenizer, graph, logical):
    suffix = [f'\nQUERY v{i}' for i in range(graph.n)]

    @lru_cache(maxsize=None)
    def widths(roots):
        context = context_text(graph, roots)
        return tuple(map(len, tokenizer([context+s for s in suffix], add_special_tokens=False)['input_ids']))

    shapes = {}
    for roots, nodes in logical:
        width = max(widths(roots)[i] for i in nodes)
        key = len(nodes), width
        if key not in shapes:
            shapes[key] = [set() for _ in nodes]
        for position, node in enumerate(nodes):
            shapes[key][position].add((roots, node))
    return widths, shapes


def full_counts(args):
    _, cfg, data, _ = read_frozen_run(args.prepared)
    contract = formal.contract()
    if sha(args.prepared/'config.json') != contract['config_sha256']:
        raise ValueError('Expected the original formal matrix with the direct comparator')
    model = cfg['model']
    tokenizer = AutoTokenizer.from_pretrained(model['hf_model'], revision=model['hf_revision'], local_files_only=True,
                                               trust_remote_code=False)
    seeds = len(contract['seeds'])
    meters = {}
    for group, count in contract['programs_per_group'].items():
        if len(data['splits'][group]) != count:
            raise ValueError('Wrong number of formal programs')
        totals = Counter()
        for entry in data['splits'][group]:
            graph = Program.from_dict(entry['program'])
            logical = list(logical_batches(cfg, entry, contract['schedules'], max(contract['horizons'])))
            _, shapes = layout(tokenizer, graph, logical)
            totals.update({'programs': 1, 'logical_batches_per_seed': len(logical),
                           'logical_rows_per_seed': sum(len(q) for _, q in logical),
                           'unique_ordered_batches_per_seed': len(set(logical)),
                           'unique_rows_preserving_width_and_position_per_seed': sum(len(row) for slots in shapes.values() for row in slots),
                           'packed_batches_per_seed': sum(max(map(len, slots)) for slots in shapes.values())})
        meters[group] = totals
    counts = sum(meters.values(), Counter())
    atomic_json(args.output, {'stage': 'formal_direct_input_reuse_opportunity', 'source': sha(__file__), 'matrix': contract,
                 'data_sha256': data['sha256'], 'tokenizer_revision': model['hf_revision'], 'groups': meters,
                 'totals_per_seed': counts, 'totals_all_seeds': {k.removesuffix('_per_seed'): n*seeds for k, n in counts.items()
                                                               if k.endswith('_per_seed')}})


def packed_logits(core, graph, rows, width):
    import torch
    from torch.nn.functional import pad

    text = [context_text(graph, roots)+f'\nQUERY v{node}' for roots, node in rows]
    ids, mask = core.tokenize(text)
    delta = width-ids.shape[1]
    if delta < 0:
        raise ValueError('Cannot preserve the original batch padding width')
    ids = pad(ids, (delta, 0), value=core.backbone.tokenizer.pad_token_id)
    mask = pad(mask, (delta, 0), value=False)
    with core.meter.scope('direct_read'):
        hidden, _ = core.backbone(core.backbone.embed(ids), mask)
    h = hidden[:, -1].reshape(1, len(rows), -1)
    if core.node_state:
        nodes = torch.tensor([[node for _, node in rows]], device=core.device)
        h = h+core.value_slots[nodes]
    return core.answer_head(h)[0]


def parity(args):
    import torch
    from experiments.run import restore_encoder

    torch.set_num_threads(args.threads)
    manifest, cfg, data, _ = read_frozen_run(args.archive)
    checkpoint = args.archive/'seed_17/encoder/best.pt'
    reference = args.archive/'seed_17/evaluation/fresh_direct.json'
    receipt = json.loads(reference.read_bytes())
    if manifest['hardware']['gpu_name'] != formal.GPU or sha(checkpoint) != receipt['encoder_sha256']:
        raise ValueError('Expected the verified archived A100 checkpoint')
    core, _ = restore_encoder(cfg, 17, torch.device(args.device), checkpoint, False, data['sha256'])
    core.freeze()
    controls = []
    for group in formal.GROUPS:
        entry = data['splits'][group][0]
        graph = Program.from_dict(entry['program'])
        logical = list(logical_batches(cfg, entry, ('no_op', 'random'), args.steps))
        widths, shapes = layout(core.backbone.tokenizer, graph, logical)
        archive = {r['schedule']: r for r in receipt['costs'] if r['cell'] == group and r['program_id'] == entry['id']}
        results = {}
        with torch.inference_mode():
            for (size, width), slots in shapes.items():
                columns = [sorted(items) for items in slots]
                for i in range(max(map(len, columns))):
                    packed = [items[min(i, len(items)-1)] for items in columns]
                    scores = packed_logits(core, graph, packed, width).cpu()
                    for position, rows in enumerate(columns):
                        if i < len(rows):
                            results[size, width, position, rows[i]] = scores[position].clone()
            count, same, agree, worst = 0, 0, 0, 0.
            for roots, nodes in logical:
                size, width = len(nodes), max(widths(roots)[i] for i in nodes)
                standard = core.direct([context_text(graph, roots)], torch.tensor([nodes], device=core.device))[0].cpu()
                replay = torch.stack([results[size, width, p, (roots, node)] for p, node in enumerate(nodes)])
                if not torch.isfinite(standard).all() or not torch.isfinite(replay).all():
                    raise ValueError('Parity test encountered a non-finite score')
                count += size
                same += int((standard == replay).all(dim=1).sum())
                agree += int((standard.argmax(dim=1) == replay.argmax(dim=1)).sum())
                worst = max(worst, float((standard-replay).abs().max()))
        controls.append({'group': group, 'program': entry['id'], 'rows': count, 'equal_logits': same, 'equal_answers': agree,
                         'max_abs_logit_difference': worst, 'original_batches': len(logical),
                         'packed_batches': sum(max(map(len, slots)) for slots in shapes.values()),
                         'archive_schedules': sorted(archive)})
        print(group, count, same, agree, worst, flush=True)
    atomic_json(args.output, {'stage': 'archive_direct_regrouping_parity', 'source': sha(__file__), 'device': args.device,
                 'threads': args.threads, 'torch': torch.__version__, 'archived_layout': cfg['model'].get('state_layout'),
                 'steps': args.steps, 'checkpoint': sha(checkpoint), 'archived_meter': sha(reference), 'cases': controls})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    counts = commands.add_parser('count')
    counts.add_argument('--prepared', type=Path, required=True)
    check = commands.add_parser('parity')
    check.add_argument('--archive', type=Path, required=True)
    check.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    check.add_argument('--threads', type=int, default=2)
    check.add_argument('--steps', type=int, choices=range(1, 17), default=2)
    for command in (counts, check):
        command.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    (full_counts if args.action == 'count' else parity)(args)
