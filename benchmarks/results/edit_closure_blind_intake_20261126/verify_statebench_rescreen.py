"""Audit frozen input equality and source exclusion before scoring StateBench arms."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
from transformers import AutoTokenizer

from benchmarks import edit_closure_statebench_rescreen as run
from benchmarks import prepare_edit_closure_statebench_rescreen as intake
from benchmarks.matched_torch import packed_tokens
from benchmarks.raw_statebench_data import SLOTS, VALUES
from benchmarks.results.edit_closure_statebench_holdout_20261125.verify import truth
from experiments.io import atomic_json, sha


INPUT_VIEWS = ('shared_prompt', 'active_token', 'nfsm_input')


def input_keys(rows, tokens, split, vocab):
    for row, ids, length in zip(rows, tokens[split+'_ids'], tokens[split+'_length'], strict=True):
        active = np.asarray(ids[:length], dtype='<i4')
        # NFSM collapses all OOV IDs into one value and maps trained IDs injectively.
        mapped = np.where(np.isin(active, vocab), active, -1).astype('<i4', copy=False)
        yield row, (sha256(row['text'].encode()).digest(), sha256(active).digest(), sha256(mapped).digest())


def input_overlap(previous, previous_tokens, current, current_tokens):
    vocab = np.unique(previous_tokens['train_ids'])
    earlier = tuple(set() for _ in INPUT_VIEWS)
    for split, rows in previous.items():
        for _, keys in input_keys(rows, previous_tokens, split, vocab):
            for seen, key in zip(earlier, keys, strict=True):
                seen.add(key)
    result = {}
    for split, rows in current.items():
        counts = {view+'_matches': 0 for view in INPUT_VIEWS}
        for _, keys in input_keys(rows, current_tokens, split, vocab):
            for view, seen, key in zip(INPUT_VIEWS, earlier, keys, strict=True):
                counts[view+'_matches'] += key in seen
        result[split] = {'cases': len(rows), **counts}
    return result


def distinct_sources_audit(manifest, tokens):
    """Keep repeated views of the same source and reject model-input aliases across sources."""
    vocab = np.unique(tokens['train_ids'])
    indices = {view: {} for view in INPUT_VIEWS}
    repeated_keys = {view: set() for view in INPUT_VIEWS}
    for split, rows in manifest.items():
        for row, keys in input_keys(rows, tokens, split, vocab):
            for view, key in zip(INPUT_VIEWS, keys, strict=True):
                previous = indices[view].get(key)
                if previous is None:
                    indices[view][key] = (split, row['id'], row['source'])
                    continue
                other_split, other_id, source = previous
                if source != row['source']:
                    raise ValueError(f'Independent StateBench sources share a {view}: '
                                     f'{other_split}/{other_id} and {split}/{row["id"]}')
                repeated_keys[view].add(key)
    cases = sum(map(len, manifest.values()))
    return {view: {'distinct_inputs': len(seen), 'same_source_repeated_inputs': len(repeated_keys[view]),
                   'additional_same_source_rows': cases-len(seen)} for view, seen in indices.items()}


def previous_input_audit(next_manifest, next_tokens, selected):
    archive = run.NFSM/'remote/output'
    older = intake.read(archive/'preparation.json')
    prediction_file = archive/'nfsm.json'
    receipt = intake.read(run.NFSM/'verified-results.json')
    archive_files = {'data': archive/'manifest.json', 'tokens': archive/'tokens.npz'}
    prediction = intake.read(prediction_file)
    if (older['freeze'] != sha(run.NFSM_FREEZE) or receipt['freeze'] != older['freeze']
            or receipt['nfsm'] != sha(prediction_file)
            or any(older[k] != sha(path) or older[k] != prediction[k+'_sha256']
                   for k, path in archive_files.items())):
        raise ValueError('Earlier StateBench inputs differ from their archived matched run')
    previous = intake.read(archive_files['data'])['splits']
    with np.load(archive_files['tokens'], allow_pickle=False) as old:
        collisions = input_overlap(previous, old, {k: next_manifest[k] for k in selected}, next_tokens)
    for split, counts in collisions.items():
        duplicates = {name: n for name, n in counts.items() if name != 'cases' and n}
        if duplicates:
            raise ValueError(f'An independent program repeats an earlier StateBench model input in {split}: {duplicates}')
    return {'previous_manifest': older['data'], 'previous_tokens': older['tokens'],
            'previous_programs': sum(map(len, previous.values())), 'splits': collisions}


def verify(args):
    root = args.run
    roster, lock_file, routes_file = (root/name for name in ('roster.json', 'freeze.json', 'routes.json'))
    lock = run.checked_lock(lock_file)
    run.verify_inputs(lock, SimpleNamespace(roster=roster, bundles=root/'bundles'))
    design = intake.read(roster)
    excluded, previous = intake.old_sources()
    selected = {r['source'] for c in design['cells'] for r in c['samples']}
    if excluded & selected or len(excluded) != design['excluded_sources'] or previous != design['exclusions']:
        raise ValueError('Prior StateBench sources were not completely excluded')
    recorded = intake.read(routes_file)
    if recorded['lock'] != sha(lock_file) or recorded['groups'] != run.shared_routes(roster, root/'bundles'):
        raise ValueError('Shared prompts did not reproduce byte for byte')
    projections_file = root/'projected-cpu.json'
    projections = intake.read(projections_file)
    if (projections['lock'] != sha(lock_file) or projections['routes'] != sha(routes_file)
            or projections['stage'] != 'statebench_paired_projection' or projections['device'] != 'cpu'
            or projections['groups'].keys() != recorded['groups'].keys()):
        raise ValueError('Projected and routed outputs used different input')
    equivalent = {}
    for g, rows in recorded['groups'].items():
        items = projections['groups'][g]
        if [r['id'] for r in rows] != [r['id'] for r in items]:
            raise ValueError('Projection missed locked cases')
        for row in items:
            for key in ('projected', 'routed_nfsm'):
                y = row[key]
                if len(y) != SLOTS or any(type(v) is not int or not 0 <= v <= VALUES for v in y):
                    raise ValueError('Invalid terminal vector')
        equivalent[g] = {'cases': len(items), 'equal_terminals': sum(r['projected'] == r['routed_nfsm'] for r in items),
                         'role_frames': sum(r['role_frames'] for r in rows)}

    nfsm = root/'nfsm-inputs'
    prepared = intake.read(nfsm/'preparation.json')
    expected_splits = {'rescreen_'+g: len(rows) for g, rows in recorded['groups'].items()}
    if (prepared['data'] != sha(nfsm/'manifest.json') or prepared['tokens'] != sha(nfsm/'tokens.npz')
            or prepared['routes'] != sha(routes_file) or prepared['freeze'] != sha(lock_file)
            or prepared['new_splits'] != expected_splits):
        raise ValueError('NFSM inputs differ from the frozen preparation receipt')
    cfg = intake.read(run.HISTORY/'gpu/refined/config.json')['model']
    tokenizer = AutoTokenizer.from_pretrained(cfg['hf_model'], revision=cfg['hf_revision'], local_files_only=True,
                                               trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    old_path = run.HISTORY/'inputs/shared_extended.json'
    old_tokens = run.HISTORY/'gpu/benchmarks/tokens-extended.npz'
    frozen = intake.read(run.NFSM_FREEZE)
    if (sha(old_path), sha(old_tokens)) != (frozen['manifest'], frozen['tokens']):
        raise ValueError('The original NFSM training manifest or token archive changed')
    old_data = intake.read(old_path)
    new_data = intake.read(nfsm/'manifest.json')
    trained = old_data['splits']['train']
    if (new_data['holdout_freeze'] != sha(lock_file)
            or new_data['splits'].keys() != old_data['splits'].keys() | expected_splits.keys()
            or any(new_data['splits'][k] != rows for k, rows in old_data['splits'].items())):
        raise ValueError('Original frozen NFSM records changed')
    gold = truth(root/'bundles', design, lock)
    train_ids, train_lengths = packed_tokens(trained, tokenizer)
    with np.load(old_tokens, allow_pickle=False) as old, np.load(nfsm/'tokens.npz', allow_pickle=False) as new:
        appended = {f'{name}_{field}' for name in expected_splits for field in ('ids', 'length', 'labels')}
        if set(new.files) != set(old.files) | appended or str(new['data_sha256']) != prepared['data']:
            raise ValueError('NFSM token archive is not bound to the locked manifest and splits')
        for k in old.files:
            if k != 'data_sha256':
                np.testing.assert_array_equal(new[k], old[k], err_msg=k)
        np.testing.assert_array_equal(train_ids, old['train_ids'])
        np.testing.assert_array_equal(train_lengths, old['train_length'])
        for group, rows in recorded['groups'].items():
            k = 'rescreen_'+group
            inputs = new_data['splits'][k]
            expected = [{**{field: r[field] for field in ('id', 'source', 'family', 'text')},
                         'labels': gold[group, r['id']][2]} for r in rows]
            if inputs != expected:
                raise ValueError(f'NFSM split differs from the exact common input or labels: {group}')
            ids, lengths = packed_tokens(rows, tokenizer)
            np.testing.assert_array_equal(ids, new[k+'_ids'], strict=True, err_msg=k+'_ids')
            np.testing.assert_array_equal(lengths, new[k+'_length'], strict=True, err_msg=k+'_length')
            np.testing.assert_array_equal(np.asarray([r['labels'] for r in expected], dtype=np.int32),
                                          new[k+'_labels'], strict=True, err_msg=k+'_labels')
        overlap = previous_input_audit(new_data['splits'], new, expected_splits)
        independent_overlap = distinct_sources_audit({k: new_data['splits'][k] for k in expected_splits}, new)

    if args.replay_projection:
        with TemporaryDirectory(prefix='editclosure-independent-projection-') as temp:
            path = Path(temp)/'projected.json'
            run.project(SimpleNamespace(lock=lock_file, routes=routes_file, original=args.original,
                                        device='cpu', output=path))
            if intake.read(path) != projections:
                raise ValueError('Projected or symbolic terminal vector differs from the frozen replay')
    report = {'stage': 'statebench_shared_input_audit_unscored', 'source': sha(__file__),
              'lock': sha(lock_file), 'routes': sha(routes_file), 'projection': sha(projections_file),
              'independent_sources': len(selected), 'excluded_sources': len(excluded),
              'cells': len(design['cells']), 'expected_cases_per_cell': design['rows_per_cell'],
              'verification': equivalent, 'training_inputs_retokenized': len(trained),
              'independent_inputs_retokenized': sum(expected_splits.values()),
              'independent_projection_cases_replayed': sum(expected_splits.values()) if args.replay_projection else 0,
              'nfsm': prepared, 'earlier_model_inputs': overlap, 'independent_model_inputs': independent_overlap,
              'pending_arms': ['qwen_full', 'qwen_lora', 'official_nfsm']}
    if args.score_routed:
        totals = {key: Counter() for key in ((c['bucket'], c['family']) for c in design['cells'])}
        for group, rows in projections['groups'].items():
            for r in rows:
                _, family, label = gold.pop((group, r['id']))
                counts = totals[group, family]
                counts['cases'] += 1
                counts['projected_exact'] += int(r['projected'] == label)
                counts['routed_exact'] += int(r['routed_nfsm'] == label)
                counts['identical_vectors'] += int(r['projected'] == r['routed_nfsm'])
        if gold:
            raise ValueError('A frozen raw-program case was omitted')
        cells = [{'bucket': k[0], 'family': k[1], **v,
                  'passed': v['cases'] == v['routed_exact'] == v['identical_vectors'] and v['cases'] > 0}
                 for k, v in sorted(totals.items())]
        report.update(stage='statebench_partial_same_route_only', same_route_cells=cells,
                      passed_same_route_cells=sum(r['passed'] for r in cells))
    print(len(selected), 'fresh sources', len(trained), 'original training examples retokenized exactly', equivalent)
    return report


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    for flag in ('run', 'output'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--score-routed', action='store_true')
    p.add_argument('--replay-projection', action='store_true')
    p.add_argument('--original', type=Path, default=run.HISTORY/'gpu')
    args = p.parse_args()
    atomic_json(args.output, verify(args))
