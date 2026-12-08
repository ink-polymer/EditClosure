"""Audit public Frames, DSTC10 Track 2, and TicToc files against dialogue intake."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

from benchmarks import edit_closure_holdout_intake as intake
from benchmarks.results.edit_closure_paper_matrix_20261125.audit_public_alternatives import (
    CALL_FIELDS, COPY_FIELDS, fingerprint, keyset, overlap,
)
from experiments.io import atomic_json, sha
from .audit_abcd_kvret import STATES, TAXI
from .audit_travel_dialogue_releases import Release


FRAMES_SHA = '23b9bcc614a61744de41789b133ef789fcff46978ac363627102bf1194a1f069'
DSTC10 = '4882acc6226d8d0826508a240a4a6bd66e651c12'
TICTOC = 'db6352b548c505c322fe8c1b7d7b2a37fca43bd9'
TAXI_METHODS = {'hail_taxi', 'request_ride', 'search_taxis'}


def frames(path, prior):
    if sha(path) != FRAMES_SHA:
        raise ValueError('The Microsoft Frames release changed')
    with ZipFile(path) as archive:
        raw = archive.read('Frames-dataset/frames.json')
    rows = json.loads(raw)
    ids = {r['id'] for r in rows}
    if len(ids) != len(rows):
        raise ValueError('Frames original dialogue IDs must be unique')
    roles, counts, slots, search_args = Counter(), Counter(), Counter(), Counter()
    for row in rows:
        known = set()
        counts['dialogues_with_taxi_words'] += any(TAXI.search(t['text']) for t in row['turns'])
        for t in row['turns']:
            roles[t['author']] += 1
            labeled = t['labels']
            snapshots = labeled.get('frames', [])
            if t['author'] == 'user':
                counts['user_turns_with_frame_snapshots'] += bool(snapshots)
                counts['user_turns_with_active_frame'] += labeled.get('active_frame') is not None
            for s in snapshots:
                slots.update(s['info'].keys())
            for action in labeled.get('acts', []):
                for arg in action.get('args', []):
                    if arg['key'] == 'ref':
                        for link in arg['val']:
                            counts['labeled_frame_references'] += 'frame' in link
                            counts['references_to_a_frame_in_an_earlier_turn'] += link.get('frame') in known
            known.update(s['frame_id'] for s in snapshots)
            keys = set(keyset(t))
            counts['turns_with_endpoint_copy_source_field'] += bool(keys & COPY_FIELDS)
            counts['turns_with_native_service_call_field'] += bool(keys & CALL_FIELDS)
            db = t.get('db') or {}
            search = db.get('search', [])
            counts['nonempty_search_turns'] += bool(search)
            counts['search_requests'] += len(search)
            for args in search:
                search_args.update(args.keys())
                counts['search_requests_with_timestamp_and_parameters'] += 'timestamp' in args and len(args) > 1
    text = [(r['id'], fingerprint(t['text'] for t in r['turns'])) for r in rows]
    return {'archive_sha256': FRAMES_SHA, 'json_sha256': sha256(raw).hexdigest(), 'original_dialogues': len(rows),
            'turn_roles': dict(roles), 'counts': dict(counts), 'frame_slot_keys': sorted(slots),
            'search_argument_keys': sorted(search_args), 'overlap': overlap(text, prior)}


def dstc10(root, prior):
    source = Release(root, DSTC10)
    panels, indexes = {}, {}
    for split in ('val', 'test'):
        raw = f'task1/data/{split}'
        logs, labels = source.json(f'{raw}/logs.json'), source.json(f'{raw}/labels.json')
        keys, domains, counts = Counter(), Counter(), Counter()
        prefixes = set()
        for prefix, state in zip(logs, labels, strict=True):
            if not prefix or prefix[-1]['speaker'] != 'U':
                raise ValueError('The DSTC10 label must refer to a user prefix')
            domains.update(state.keys())
            keys.update(key for t in prefix for key in t)
            counts['reference_prefixes_with_taxi_words'] += any(TAXI.search(t['text']) for t in prefix)
            counts['reference_prefixes_with_taxi_state'] += 'taxi' in state
            counts['reference_prefixes_with_endpoint_copy_field'] += bool(set(keyset(state)) & COPY_FIELDS)
            counts['prefixes_with_structured_calls'] += any(set(t) & CALL_FIELDS for t in prefix)
            prefixes.add(tuple((t['speaker'], intake.normalized_turn(t['text'])) for t in prefix))
        nested = {p[:i] for p in prefixes for i in range(1, len(p)) if p[:i] in prefixes}
        maximal = sorted(prefixes-nested)
        rows = [(i, fingerprint(text for _, text in p)) for i, p in enumerate(maximal)]
        indexes[split] = {f for _, f in rows}
        panels[split] = {'labeled_prefixes': len(labels), 'distinct_normalized_prefixes': len(prefixes),
                         'maximal_observed_prefixes': len(maximal), 'label_domains': dict(domains),
                         'message_fields': sorted(keys), 'counts': dict(counts),
                         'maximal_prefix_text_matches': {name: sum(h in info[2] for _, h in rows) for name, info in prior.items()}}
    schema = source.json('task1/data/output_schema.json')
    return {**source.receipt(), 'splits': panels, 'maximal_texts_shared_by_splits': len(indexes['val'] & indexes['test']),
            'published_output_schema_has_taxi_key': 'taxi' in set(keyset(schema))}


def tictoc(root, prior, original_sgd):
    source = Release(root, TICTOC)
    common = 'merged_fully_labeled_data'
    full = source.json(common+'.json')
    ids = {r['id']: r for r in full}
    if len(ids) != len(full):
        raise ValueError('TicToc released IDs must be unique')
    panels, versions, metadata = {}, {}, {}
    for split in ('train', 'test'):
        panel = source.json(f'{common}_{split}.json')
        cases = {r['id'] for r in panel}
        if len(cases) != len(panel) or not cases <= ids.keys():
            raise ValueError('The released TicToc split disagrees with the original item')
        differences = Counter()
        for r in panel:
            merged = ids[r['id']]
            differences.update(k for k in r.keys() | merged.keys() if r.get(k) != merged.get(k))
        if differences.keys() - {'__file__', 'num_turn'}:
            raise ValueError('The released TicToc split changed a labeled item or its visible history')
        metadata[split] = dict(sorted(differences.items()))
        panels[split] = cases
        versions[split] = {re.sub(r'_tv\d+$', '', k) for k in cases}
    if panels['train'] & panels['test'] or panels['train'] | panels['test'] != ids.keys():
        raise ValueError('TicToc split IDs do not partition its labeled release')
    roles, calls, counts, taxi_calls = Counter(), Counter(), Counter(), Counter()
    taxi_histories, named_endpoints = set(), set()
    text = []
    for r in full:
        history = r['history']
        utterances = [t['content'] for t in history if t['role'] in ('assistant', 'user') and isinstance(t['content'], str)]
        text.append((r['id'], fingerprint(utterances)))
        counts['histories_with_taxi_words'] += any(TAXI.search(t) for t in utterances)
        earlier_calls = set()
        methods = set()
        for t in history:
            roles[t['role']] += 1
            counts['user_turns_with_reference_state_field'] += t['role'] == 'user' and bool(set(t) & STATES)
            counts['history_messages_with_copy_source_field'] += bool(set(t) & COPY_FIELDS)
            for call in t.get('tool_calls', []):
                fn = call['function']
                args = fn.get('arguments')
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        counts['unparseable_history_call_arguments'] += 1
                        args = None
                counts['observed_history_calls_with_arguments'] += isinstance(args, dict) and bool(args)
                earlier_calls.add(call['id'])
                name = fn['name']
                calls[name] += 1
                methods.add(name)
                if name in TAXI_METHODS:
                    taxi_calls[name] += 1
                    if isinstance(args, dict) and args.get('pickup_location') and args.get('dropoff_location'):
                        named_endpoints.add(text[-1][1])
            if t['role'] == 'tool':
                counts['history_tool_results_with_a_prior_call_id'] += t['tool_call_id'] in earlier_calls
        counts['published_call_alternatives'] += len(r['call_tool_output'].get('tool_calls', []))
        if methods & TAXI_METHODS:
            taxi_histories.add(text[-1][1])
            counts['taxi_items_with_non_taxi_history_calls'] += bool(methods-TAXI_METHODS)
    intents = {x['name'] for s in original_sgd.values() for x in s['intents']}
    split_text = {split: {h for source_id, h in text if source_id in id_set} for split, id_set in panels.items()}
    return {**source.receipt(), 'items': len(full), 'published_label_counts': {s: len(x) for s, x in panels.items()},
            'split_metadata_differences': metadata,
            'time_variant_family_keys': len(versions['train'] | versions['test']),
            'variant_families_shared_by_splits': len(versions['train'] & versions['test']),
            'normalized_visible_histories_shared_by_splits': len(split_text['train'] & split_text['test']),
            'distinct_normalized_visible_histories': len({h for _, h in text}), 'message_roles': dict(roles),
            'taxi_history_calls_by_method': dict(sorted(taxi_calls.items())),
            'distinct_histories_with_taxi_calls': len(taxi_histories),
            'distinct_histories_with_pickup_and_dropoff_in_taxi_call': len(named_endpoints),
            'original_sgd_call_names': sorted(calls.keys() & (intents | original_sgd.keys())),
            'observed_tool_methods': sorted(calls), 'counts': dict(counts), 'overlap': overlap(text, prior)}


def run(args):
    prior = intake.prior_index(args)
    verified = intake.verify_prior_index(prior)
    reviewed = intake.public_lineage.read_reviewed_bitod()
    prior['bitod'] = (len(reviewed), set(reviewed), {p[0] for p in reviewed.values()})
    original_sgd = intake.original_sgd_services(args.sgd)
    result = {'stage': 'public_source_field_audit', 'source': sha(__file__), 'prior_index_digests': verified,
              'reviewed_bitod_index_sha256': intake.public_lineage.BITOD_INDEX_SHA,
              'frames': frames(args.frames, prior), 'dstc10': dstc10(args.dstc10, prior),
              'tictoc': tictoc(args.tictoc, prior, original_sgd), 'additional_eligible_formal_cohorts': 0}
    atomic_json(args.output, result)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('frames', 'dstc10', 'tictoc', 'crosswoz', 'multiwoz', 'multiwoz21', 'sgd',
                 'spoken-train-dev', 'spoken-test', 'output'):
        cli.add_argument(f'--{name}', type=Path, required=True)
    run(cli.parse_args())
