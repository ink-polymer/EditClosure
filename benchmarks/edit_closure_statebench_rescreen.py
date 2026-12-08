"""Run the frozen shared reader and four matched controls on new StateBench sources."""

from argparse import ArgumentParser
from collections import defaultdict
from inspect import getsource
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from experiments.data import digest
from experiments.io import atomic_json, sha
from . import prepare_edit_closure_statebench_rescreen as intake
from .cross_syntax_data import FormatSpec, integer_edit
from .cross_syntax_roles import DEV, TRAIN, lexical
from .edit_closure_formal_preflight import HISTORY, HOLDOUT, NFSM, role_operations, verdict
from .evaluate_edit_closure_statebench_holdout import matched_catalog, qwen_model, qwen_predict
from .matched_statebench_data import state_vector
from .matched_torch import eval_projected, foundation, init_projector, packed_tokens, program
from .raw_statebench_data import IGNORED, SLOTS, VALUES
from .results.edit_closure_statebench_holdout_20261125 import verify as labels_reference
from .results.edit_closure_statebench_official_nfsm_20261125 import verify as official
from .run_raw_statebench import symbolic_replay


DECISIONS = HOLDOUT/'learned/output/cross.json'
ROLE_FREEZE = HOLDOUT/'learned-freeze.json'
BASE_FREEZE = HOLDOUT/'freeze.json'
NFSM_FREEZE = NFSM/'freeze.json'
read = intake.read
HEADER = 'Track the current value of each variable after executing the assignments.\n'


def read_public(roster_path, bundles):
    roster = read(roster_path)
    seal = sha(roster_path)
    expected = {(c['bucket'], r['example']): (r['source'], c['family']) for c in roster['cells'] for r in c['samples']}
    rows, formats = {}, {}
    for name in ('4k', '16k', '32k', 'cross'):
        with (bundles/f'{name}.jsonl').open() as source:
            header = json.loads(next(source))
            if header['revision'] != roster['release'] or header['screening_manifest'] != seal:
                raise ValueError('The loaded original programs use a different release')
            if name == 'cross':
                formats = {fmt: FormatSpec(spec) for fmt, spec in header['formats'].items()}
            for line in source:
                item = json.loads(line)
                key = item.get('formatter', name), item['example_id']
                if expected.pop(key, None) != (item['source_example_id'], item['complexity']):
                    raise ValueError(f'Unexpected or duplicate raw program {key}')
                rows[key] = {'bucket': key[0], 'id': key[1], 'source': item['source_example_id'],
                             'family': item['complexity'], 'prefix': item['prefix']}
    if expected or len(rows) != 500:
        raise ValueError('The original raw program coverage is incomplete')
    return rows, formats


def make_lock(args):
    roster = read(args.roster)
    excluded, sources = intake.old_sources()
    selected = {r['source'] for cell in roster['cells'] for r in cell['samples']}
    if (roster['source'] != sha(intake.__file__) or roster['stage'] != 'statebench_second_independent_roster'
            or roster['exclusions'] != sources or excluded & selected or len(selected) != roster['source_ids']):
        raise ValueError('The second independent manifest or its earlier-source exclusion changed')
    canonical = read(BASE_FREEZE)
    nfsm = read(NFSM_FREEZE)
    learned = read(ROLE_FREEZE)
    history = read(DECISIONS)
    if (history['freeze'] != sha(ROLE_FREEZE) or history['matched'] != sha(BASE_FREEZE)
            or history['role_training'] != learned['role_training'] or nfsm['holdout'] != sha(BASE_FREEZE)
            or not history['device'].startswith('NVIDIA A100')):
        raise ValueError('The preceding frozen role and baseline receipts differ')
    bundles = {f'{k}.jsonl': sha(args.bundles/f'{k}.jsonl') for k in ('4k', '16k', '32k', 'cross')}
    read_public(args.roster, args.bundles)
    if (len(roster['cells'])*len(nfsm['family_controls']) != nfsm['family']
            or any(len(c['samples']) != 20 or len({s['source'] for s in c['samples']}) != 20 for c in roster['cells'])):
        raise ValueError('The 25 original comparison cells changed')
    atomic_json(args.output, {'stage': 'statebench_rescreen_lock', 'source': sha(__file__), 'roster': sha(args.roster),
                              'bundles': bundles, 'decisions': sha(DECISIONS), 'reader': sha(ROLE_FREEZE),
                              'role_training': learned['role_training'], 'models': canonical['matched_files'],
                              'nfsm_freeze': sha(NFSM_FREEZE), 'family': nfsm['family'], 'family_controls': nfsm['family_controls'],
                              'bootstrap_draws': nfsm['bootstrap_draws'], 'bootstrap_seed': nfsm['bootstrap_seed'],
                              'view': 'raw_to_shared_frozen_role_input_for_all_arms', 'operators': helper_sources()})


def helper_sources():
    symbols = (lexical, role_operations, FormatSpec, integer_edit, program, eval_projected, verdict, official.paired)
    return {f'{f.__module__}.{f.__name__}': digest(getsource(f)) for f in symbols}


def checked_lock(path):
    lock = read(path)
    if (lock['source'] != sha(__file__) or lock['decisions'] != sha(DECISIONS) or lock['reader'] != sha(ROLE_FREEZE)
            or lock['nfsm_freeze'] != sha(NFSM_FREEZE) or lock['stage'] != 'statebench_rescreen_lock'
            or lock['operators'] != helper_sources()):
        raise ValueError('The shared input or scoring contract changed after locking')
    return lock


def verify_inputs(lock, args):
    if sha(args.roster) != lock['roster'] or any(sha(args.bundles/n) != h for n, h in lock['bundles'].items()):
        raise ValueError('Independent source text, roster or labels changed')


def shared_input(row, spec, decisions):
    if spec is None:
        text = row['prefix']+'\nFinal state:'
        return text, program(text), 0
    frames = [m.group().strip() for line in row['prefix'].splitlines()
              for m in re.finditer(r'[^.]+(?:\.+|$)|\.+', line) if m.group().strip()]
    route = []
    for frame in frames:
        shape, names, values = lexical(spec, frame)
        key = shape, len(names), len(values)
        if key[1:] in ((1, 1), (2, 0)) and key not in decisions:
            raise ValueError(f'Uncached frozen Qwen3 input shape in {row["bucket"]}: {shape}')
        e = role_operations(spec, frame, decisions)
        if e[0] != IGNORED:
            route.append(e)
    text = HEADER+'\n'.join(integer_edit(e) for e in route)+'\nFinal state:'
    if tuple(route) != program(text):
        raise ValueError('Shared role serialization changed the predicted route')
    return text, route, len(frames)


def shared_routes(roster, bundles):
    public, formats = read_public(roster, bundles)
    receipts = read(DECISIONS)['results']
    seen_in_training = {s for split in (TRAIN, DEV) for p in split.values() for s in p}
    decisions = {}
    for group, record in receipts.items():
        table = {(v['shape'], v['registers'], v['literals']): v['decision'] for v in record['reader']}
        if len(table) != len(record['reader']) or any(k[0] in seen_in_training for k in table):
            raise ValueError('A compiled role decision is repeated or overlaps role-head supervision')
        decisions[group] = table
    if decisions.keys() != formats.keys():
        raise ValueError('Missing frozen role decisions for a public format')
    out = defaultdict(list)
    for (group, identity), row in public.items():
        text, route, frames = shared_input(row, formats.get(group), decisions.get(group))
        out[group].append({'id': identity, 'source': row['source'], 'family': row['family'], 'raw_digest': digest(row['prefix']),
                           'text': text, 'route': [list(e) for e in route], 'role_frames': frames})
    return dict(out)


def make_routes(args):
    lock = checked_lock(args.lock)
    verify_inputs(lock, args)
    out = shared_routes(args.roster, args.bundles)
    atomic_json(args.output, {'stage': 'statebench_replayed_common_inputs', 'lock': sha(args.lock), 'groups': out})


def routed_packet(args):
    lock = checked_lock(args.lock)
    data = read(args.routes)
    if data['lock'] != sha(args.lock) or data['stage'] != 'statebench_replayed_common_inputs':
        raise ValueError('Expected the locked shared inputs')
    return lock, data['groups']


def project(args):
    lock, groups = routed_packet(args)
    weights, _ = matched_catalog(args.original, lock['models'])
    device = torch.device(args.device)
    model, _ = init_projector()
    model.load_state_dict(torch.load(weights/'projected.pt', map_location='cpu', weights_only=True))
    model.to(device).eval()
    result = {}
    for group, rows in groups.items():
        programs = [tuple(map(tuple, row['route'])) for row in rows]
        if any(program(row['text']) != ops for row, ops in zip(rows, programs, strict=True)):
            raise ValueError('Whole-program controls received a different read trace')
        with torch.no_grad():
            candidate = eval_projected(model, programs, device)
        routed = [state_vector(symbolic_replay(p)) for p in programs]
        result[group] = [{'id': row['id'], 'projected': a, 'routed_nfsm': b} for row, a, b in zip(rows, candidate, routed, strict=True)]
        print(group, len(rows), 'projected and routed terminal pairs', flush=True)
    atomic_json(args.output, {'stage': 'statebench_paired_projection', 'lock': sha(args.lock), 'routes': sha(args.routes),
                              'device': str(device), 'groups': result})


def whole_qwen(args):
    lock, groups = routed_packet(args)
    weights, archived = matched_catalog(args.original, lock['models'])
    core, gate = foundation(args.original/'refined')
    if gate != archived['projected']['gate']:
        raise ValueError('The original passing Qwen3 checkpoint changed')
    core.backbone.base.set_attn_implementation('sdpa')
    core.backbone.max_length = core.backbone.base.config.max_position_embeddings
    results = {k: [{'id': r['id']} for r in rows] for k, rows in groups.items()}
    for artifact, key in (('qwen', 'qwen_full'), ('qwen_lora', 'qwen_lora')):
        model = qwen_model(core, weights/f'{artifact}.pt', archived[artifact])
        for group, rows in groups.items():
            states = qwen_predict(model, core.backbone.tokenizer, [r['text'] for r in rows], core.device)
            for row, state in zip(results[group], states, strict=True):
                row[key] = state
    atomic_json(args.output, {'stage': 'statebench_paired_qwen', 'lock': sha(args.lock), 'routes': sha(args.routes),
                              'gate': gate, 'device': torch.cuda.get_device_name(core.device), 'groups': results})


def prepare_nfsm(args):
    from transformers import AutoTokenizer
    lock, groups = routed_packet(args)
    verify_inputs(lock, args)
    expected = labels_reference.truth(args.bundles, read(args.roster), lock)
    fixed = read(NFSM_FREEZE)
    original = HISTORY/'inputs'/'shared_extended.json'
    tokens = HISTORY/'gpu/benchmarks/tokens-extended.npz'
    if (sha(original), sha(tokens)) != (fixed['manifest'], fixed['tokens']):
        raise ValueError('The original matched manifest or tokens changed')
    data = read(original)
    with np.load(tokens, allow_pickle=False) as previous:
        arrays = {k: previous[k] for k in previous.files}
    config = read(HISTORY/'gpu/refined/config.json')['model']
    tokenizer = AutoTokenizer.from_pretrained(config['hf_model'], revision=config['hf_revision'], local_files_only=True,
                                               trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    extra = {}
    for group, rows in groups.items():
        key = 'rescreen_'+group
        subset = extra[key] = [{**{k: r[k] for k in ('id', 'text', 'family', 'source')}, 'labels': expected[group, r['id']][2]}
                               for r in rows]
        ids, length = packed_tokens(subset, tokenizer)
        arrays[key+'_ids'], arrays[key+'_length'] = ids, length
        arrays[key+'_labels'] = np.asarray([r['labels'] for r in subset], dtype=np.int32)
    args.output.mkdir()
    data['splits'].update(extra)
    data['holdout_freeze'] = sha(args.lock)
    manifest = args.output/'manifest.json'
    atomic_json(manifest, data)
    arrays['data_sha256'] = np.array(sha(manifest))
    with (args.output/'tokens.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    atomic_json(args.output/'preparation.json', {'freeze': sha(args.lock), 'routes': sha(args.routes), 'data': sha(manifest),
                                                'tokens': sha(args.output/'tokens.npz'),
                                                'new_splits': {k: len(v) for k, v in extra.items()}})


def checked_outputs(args):
    lock, groups = routed_packet(args)
    verify_inputs(lock, args)
    if groups != shared_routes(args.roster, args.bundles):
        raise ValueError('The executable input does not match the frozen raw-text reader')
    reference = labels_reference.truth(args.bundles, read(args.roster), lock)
    projected, qwen = read(args.projected), read(args.qwen)
    for file, stage in ((projected, 'statebench_paired_projection'), (qwen, 'statebench_paired_qwen')):
        if (file['stage'] != stage or file['lock'] != sha(args.lock) or file['routes'] != sha(args.routes)
                or file['groups'].keys() != groups.keys()):
            raise ValueError('A matched arm did not use the locked shared input')
    frozen = read(NFSM_FREEZE)
    if read(args.nfsm/'preparation.json')['routes'] != sha(args.routes):
        raise ValueError('The official NFSM used different shared prompts')
    other, earlier, manifest, _ = official.check_inputs(SimpleNamespace(results=args.nfsm, history=HISTORY, freeze=args.lock),
                                                        {**frozen, 'holdout': sha(args.lock)})
    for key, rows in earlier['results'].items():
        if other['results'][key] != rows:
            raise ValueError('Original NFSM prediction vectors did not reproduce')
    if qwen['gate'] != earlier['gate'] or not qwen['device'].startswith('NVIDIA A100'):
        raise ValueError('Whole-program Qwen3 did not use the original admitted A100 checkpoint')
    for group, rows in groups.items():
        key = 'rescreen_'+group
        for row, a, b, n, prompt in zip(rows, projected['groups'][group], qwen['groups'][group], other['results'][key],
                                         manifest['splits'][key], strict=True):
            source, family, label = reference.pop((group, row['id']))
            if ((row['source'], row['family']) != (source, family) or (n['source'], n['family']) != (source, family)
                    or row['text'] != prompt['text']
                    or label != prompt['labels'] or any(r['id'] != row['id'] for r in (a, b, n, prompt))):
                raise ValueError('Original program, source, shared prompt or label mismatch')
            yield group, family, row, label, {'projected': a['projected'], 'routed_nfsm': a['routed_nfsm'],
                                              'qwen_full': b['qwen_full'], 'qwen_lora': b['qwen_lora'], 'official_nfsm': n['prediction']}
    if reference:
        raise ValueError('The prediction records omitted frozen original programs')


def score(args):
    lock = checked_lock(args.lock)
    groups = defaultdict(list)
    records = []
    for bucket, family, row, label, states in checked_outputs(args):
        if any(len(x) != SLOTS or any(type(v) is not int or not 0 <= v <= VALUES for v in x) for x in states.values()):
            raise ValueError('Invalid matched terminal vector')
        exact = {m: v == label for m, v in states.items()}
        groups[bucket, family].append((row['source'], exact, states['projected'] == states['routed_nfsm']))
        records.append({'id': row['id'], 'source': row['source'], 'family': family, 'bucket': bucket,
                        'raw_digest': row['raw_digest'], 'shared_prompt': digest(row['text']), 'states': states, 'label': label})
    if len(groups)*len(lock['family_controls']) != lock['family']:
        raise ValueError('Original paired comparison family changed')
    cells = []
    for (bucket, family), rows in sorted(groups.items()):
        bands, _ = official.paired([(s, r) for s, r, _ in rows], lock['family_controls'], lock)
        counts = {m: sum(r[m] for _, r, _ in rows) for m in ('projected', *lock['family_controls'])}
        all_equal = all(equal for _, _, equal in rows)
        comparisons = {m: {**verdict(len(rows), counts[m], all_equal, band, same_route=m == 'routed_nfsm'), 'paired_pp': band}
                       for m, band in bands.items()}
        cells.append({'bucket': bucket, 'family': family, 'cases': len(rows), 'exact': counts, 'comparisons': comparisons})
    atomic_json(args.output, {'stage': 'independent_shared_statebench_rescreen', 'lock': sha(args.lock), 'routes': sha(args.routes),
                              'family': lock['family'], 'cells': cells, 'records': records,
                              'passed': all(c['passed'] for cell in cells for c in cell['comparisons'].values())})


def main():
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    actions = {'lock': make_lock, 'route': make_routes, 'project': project, 'qwen': whole_qwen,
               'prepare-nfsm': prepare_nfsm, 'score': score}
    for name in actions:
        p = commands.add_parser(name)
        p.add_argument('--output', type=Path, required=True)
        if name != 'lock':
            p.add_argument('--lock', type=Path, required=True)
        if name in ('lock', 'route', 'prepare-nfsm', 'score'):
            p.add_argument('--roster', type=Path, required=True)
            p.add_argument('--bundles', type=Path, required=True)
        if name in ('project', 'qwen', 'prepare-nfsm', 'score'):
            p.add_argument('--routes', type=Path, required=True)
    commands.choices['project'].add_argument('--original', type=Path, default=HISTORY/'gpu')
    commands.choices['project'].add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    commands.choices['qwen'].add_argument('--original', type=Path, required=True)
    for name in ('projected', 'qwen', 'nfsm'):
        commands.choices['score'].add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    actions[args.action](args)


if __name__ == '__main__':
    main()
