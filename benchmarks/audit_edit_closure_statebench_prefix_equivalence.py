"""Check every prefix of the frozen independent StateBench programs on CPU."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import torch

from experiments.io import atomic_json, sha
from . import edit_closure_statebench_rescreen as rescreen
from .cross_syntax_data import read_bundle
from .matched_statebench_data import UNWRITTEN, state_vector
from .matched_torch import BITS, eval_projected, init_projector
from .projection_roundoff import gate_roundoff
from .raw_statebench_data import IGNORED, SLOTS, VALUES, load_raw_cases
from .updaters import ADD, COPY, SET, decode, encode, rational_gate_error


OPERATIONS = {SET: 'set', COPY: 'copy', ADD: 'add'}


def originals(bundles):
    _, _, groups = read_bundle(bundles/'cross.jsonl')
    for bucket in ('4k', '16k', '32k'):
        groups[bucket], _ = load_raw_cases(bundles/f'{bucket}.jsonl')
    return {(bucket, c.case_id): c for bucket, items in groups.items() for c in items}


def gate_certificate(model, templates):
    cube, writer, adder = templates
    gates = {}
    for key, target in (('writer', writer), ('adder', adder)):
        layer = getattr(model, key)
        weights = {name: weight.tolist() for name, weight in layer.state_dict().items()}
        worst = rational_gate_error(layer, cube, target)
        roundoff = gate_roundoff(weights)
        error = worst+roundoff
        gates[key] = {'vertices': len(cube), 'exact_max_error': str(worst), 'roundoff_bound': float(roundoff),
                      'combined_error_bound': float(error), 'sign_margin_lower_bound': float(1-error),
                      'inside_half_unit_neighborhood': 2*error < 1}
    return gates


def trace_group(model, programs):
    """Observe the original rollout while replaying the same edits independently."""
    current = [[0]*SLOTS for _ in programs]
    written = [[False]*SLOTS for _ in programs]
    state_hashes, reference_hashes = ([sha256() for _ in programs] for _ in range(2))
    counts = [Counter() for _ in programs]
    first_error = [None]*len(programs)
    step = 0

    def observe(_module, args, output):
        nonlocal step
        indices = [i for i, seq in enumerate(programs) if step < len(seq)]
        expected_edits = [programs[i][step] for i in indices]
        if args[1].tolist() != [list(e) for e in expected_edits]:
            raise ValueError('The live projector received a different edit stream')
        ref = []
        for i, (kind, target, operand) in zip(indices, expected_edits, strict=True):
            values, mask, stat = current[i], written[i], counts[i]
            stat[OPERATIONS[kind]] += 1
            if kind == SET:
                values[target] = operand
            elif kind == COPY:
                stat['self_copy'] += target == operand
                stat['copy_unwritten'] += not mask[operand]
                values[target] = values[operand]
            else:
                stat['add_unwritten'] += not mask[target]
                total = values[target]+operand
                stat['modular_wrap'] += total >= VALUES
                values[target] = total % VALUES
            mask[target] = True
            ref.append(values.copy())
        reference = torch.as_tensor(ref, dtype=torch.long)
        digits = decode(output)
        equal = (digits == reference).all(dim=-1) & (output == encode(reference, BITS)).flatten(1).all(dim=-1)
        for batch, i in enumerate(indices):
            mask = written[i]
            visible = [v if m else UNWRITTEN for v, m in zip(digits[batch].tolist(), mask, strict=True)]
            label = [v if m else UNWRITTEN for v, m in zip(ref[batch], mask, strict=True)]
            state_hashes[i].update(bytes(visible))
            reference_hashes[i].update(bytes(label))
            counts[i]['incorrect_prefixes'] += not bool(equal[batch])
            if not equal[batch] and first_error[i] is None:
                first_error[i] = {'edit_index': step, 'edit': expected_edits[batch], 'decoded': digits[batch].tolist(),
                                  'reference': ref[batch], 'signed_grid_equal': bool((output[batch] == encode(reference[batch], BITS)).all())}
        step += 1

    with model.register_forward_hook(observe):
        terminal = eval_projected(model, programs, 'cpu')
    if step != max(map(len, programs)):
        raise ValueError('The original rollout skipped part of the program')
    symbolic = [[v if m else UNWRITTEN for v, m in zip(s, w, strict=True)] for s, w in zip(current, written, strict=True)]
    return [{'prefixes': len(p), 'counts': dict(stat), 'first_error': first,
             'projected_trace': projected.hexdigest(), 'reference_trace': expected.hexdigest(),
             'projected_terminal': a, 'reference_terminal': b}
            for p, stat, first, projected, expected, a, b in zip(programs, counts, first_error, state_hashes, reference_hashes,
                                                               terminal, symbolic, strict=True)]


def run(args):
    lock, groups = rescreen.routed_packet(args)
    rescreen.verify_inputs(lock, args)
    if groups != rescreen.shared_routes(args.roster, args.bundles):
        raise ValueError('Shared inputs differ from the frozen original text')
    previous = rescreen.read(args.projected)
    if (previous['stage'] != 'statebench_paired_projection' or previous['lock'] != sha(args.lock)
            or previous['routes'] != sha(args.routes) or previous['groups'].keys() != groups.keys()):
        raise ValueError('Expected the existing independent terminal receipt')
    weight_dir, _ = rescreen.matched_catalog(args.original, lock['models'])
    checkpoint = weight_dir/'projected.pt'
    model, templates = init_projector()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    gold = originals(args.bundles)
    cells, records = defaultdict(Counter), []
    for bucket, rows in groups.items():
        programs = [tuple(map(tuple, r['route'])) for r in rows]
        traces = trace_group(model, programs)
        for row, route, audit, archived in zip(rows, programs, traces, previous['groups'][bucket], strict=True):
            reference = gold.pop((bucket, row['id']))
            if (reference.source_id, reference.family, archived['id']) != (row['source'], row['family'], row['id']):
                raise ValueError('Independent data and traced program disagree on source identity')
            raw_edits = tuple(e for e in reference.reference_edits if e[0] != IGNORED)
            equal_route = route == raw_edits
            terminal = state_vector(reference.expected)
            if (audit['projected_terminal'], audit['reference_terminal']) != (archived['projected'], archived['routed_nfsm']):
                raise ValueError('The independent terminal receipt did not reproduce')
            cell = cells[bucket, row['family']]
            cell.update(audit['counts'])
            cell['cases'] += 1
            cell['prefixes'] += audit['prefixes']
            cell['exact_raw_routes'] += equal_route
            cell['matching_terminals'] += audit['projected_terminal'] == audit['reference_terminal'] == terminal
            records.append({'bucket': bucket, 'family': row['family'], 'id': row['id'], 'source': row['source'],
                            'raw_edits': len(raw_edits), 'exact_raw_route': equal_route, **audit})
        print(bucket, len(rows), sum(r['prefixes'] for r in traces), flush=True)
    if gold or len(cells)*len(lock['family_controls']) != lock['family']:
        raise ValueError('The audit did not cover the original evaluation groups')
    total = Counter()
    for cell in cells.values():
        total.update(cell)
    atomic_json(args.output, {'stage': 'statebench_cpu_prefix_equivalence', 'source': sha(__file__),
                              'lock': sha(args.lock), 'routes': sha(args.routes), 'terminals': sha(args.projected),
                              'weights': sha(checkpoint), 'gates': gate_certificate(model, templates), 'totals': total,
                              'cells': [{'bucket': b, 'family': f, **count} for (b, f), count in sorted(cells.items())],
                              'records': records})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('lock', 'routes', 'roster', 'bundles', 'original', 'projected', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    torch.set_num_threads(2)
    run(cli.parse_args())
