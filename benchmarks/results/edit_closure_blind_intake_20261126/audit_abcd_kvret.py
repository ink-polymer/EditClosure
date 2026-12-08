"""Compare ABCD and KVRET/CQR releases against the original dialogue intake criteria."""

from argparse import ArgumentParser
from collections import Counter
import gzip
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
from tarfile import open as open_tar
from zipfile import ZipFile

from benchmarks.results.edit_closure_paper_matrix_20261125.audit_public_alternatives import (
    ARCHIVES, ARCHIVE_SHA, CALL_FIELDS, COPY_FIELDS, fingerprint, keyset,
)
from benchmarks.edit_closure_holdout_intake import PRIOR_DIGESTS
from experiments.io import atomic_json, sha


SPLITS = ('train', 'dev', 'test')
REVISIONS = {'abcd': '6b8700ce67c6b37b062dd7a60abc76d7ef832a97',
             'cqr': '824b77aa499e0898ce60849f4c739a7265302358'}
KVRET_ARCHIVE = 'e3281aaf09f9bc27147d6851eb15d823f5d891dc6244b4ede59b0d423f222bd6'
STATES = {'state', 'belief_state', 'dialogue_state', 'user_state', 'slot_values', 'state_update'}
TAXI = re.compile(r'\b(?:taxi|cab|rideshare|ride[- ]share)\b', re.I)


def read(path):
    return json.loads(path.read_bytes())


def git_release(root, repo):
    source = read(root/f'{repo}-commit.json')
    tree = read(root/f'{repo}-tree.json')
    if source['sha'] != REVISIONS[repo] or tree['sha'] != REVISIONS[repo] or tree['truncated']:
        raise ValueError(f'The {repo} release or file list changed')
    return source['sha'], {r['path']: r for r in tree['tree'] if r['type'] == 'blob'}


def checked_blob(path, record):
    payload = path.read_bytes()
    actual = sha1(f'blob {len(payload)}\0'.encode()+payload).hexdigest()
    if actual != record['sha'] or len(payload) != record['size']:
        raise ValueError(f'{path.name} does not match the published Git object')
    return payload, {'sha256': sha256(payload).hexdigest(), 'blob_sha1': actual, 'bytes': len(payload)}


def old_transcripts(args):
    result, source = {}, {}
    source['multiwoz20'] = sha(args.multiwoz20)
    if source['multiwoz20'] != '6b7c01952f8d0dfa4ac7109c1370e9c6e013ab704bc2f1d63c60bdab070c8506':
        raise ValueError('The original MultiWOZ 2.0 archive changed')
    with ZipFile(args.multiwoz20) as archive:
        rows = json.loads(archive.read('MULTIWOZ2 2/data.json'))
    result['multiwoz20'] = {fingerprint(t['text'] for t in row['log']) for row in rows.values()}
    result['crosswoz_en'] = set()
    result['dstc9_en'] = set()
    for part, expected in (*ARCHIVES.items(), ('dstc9-250', ARCHIVE_SHA)):
        path = args.dstc9 if part == 'dstc9-250' else args.crosswoz/f'{part}.json.zip'
        source[part] = sha(path)
        if source[part] != expected:
            raise ValueError(f'The original {part} text archive changed')
        with ZipFile(path) as archive:
            rows = json.loads(archive.read(f'{part}.json'))
        result['dstc9_en' if part == 'dstc9-250' else 'crosswoz_en'].update(
            fingerprint(turn['content'] for turn in row['messages']) for row in rows.values())
    sgd, ids = [], set()
    for path in sorted(args.sgd.glob('*/dialogues_*.json')):
        for row in read(path):
            ids.add(row['dialogue_id'].casefold().removesuffix('.json'))
            sgd.append(fingerprint(t['utterance'] for t in row['turns']))
    result['sgd'] = set(sgd)
    sgd_reference = json.dumps([len(sgd), sorted(ids), sorted(result['sgd'])], separators=(',', ':'))
    source['sgd_dialogue_index'] = sha256(sgd_reference.encode()).hexdigest()
    if len(sgd) != 22825 or source['sgd_dialogue_index'] != PRIOR_DIGESTS['sgd']:
        raise ValueError('The source comparison requires all three original SGD partitions')
    return result, source


def overlap(fingerprints, old):
    return {k: sum(x in previous for x in fingerprints) for k, previous in old.items()}


def abcd(root, old, sgd_names):
    revision, files = git_release(root, 'abcd')
    payload, archive = checked_blob(root/'abcd.json.gz', files['data/abcd_v1.1.json.gz'])
    rows = json.loads(gzip.decompress(payload))
    panels, previous_ids = {}, set()
    for split in SPLITS:
        panel = rows[split]
        ids = {r['convo_id'] for r in panel}
        if len(ids) != len(panel) or ids & previous_ids:
            raise ValueError('ABCD source IDs are not unique across original partitions')
        previous_ids.update(ids)
        original, labeled, actions, counts, flows, intents = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
        transcripts = []
        for row in panel:
            flows[row['scenario']['flow']] += 1
            intents[row['scenario']['subflow']] += 1
            visible = [text for speaker, text in row['original'] if speaker != 'action']
            transcripts.append(fingerprint(visible))
            counts['dialogues_with_taxi_term'] += any(TAXI.search(t) for t in visible)
            original.update(role for role, _ in row['original'])
            for event in row['delexed']:
                role = event['speaker']
                labeled[role] += 1
                _, next_step, action, operands, _ = event['targets']
                if role == 'action':
                    counts['action_events_with_value_labels'] += bool(operands)
                if action:
                    actions[action] += 1
                counts['labeled_take_action_steps'] += next_step == 'take_action'
                keys = set(keyset(event))
                counts['user_events_with_reference_state'] += role == 'customer' and bool(keys & STATES)
                counts['events_with_protocol_api_field'] += bool(keys & CALL_FIELDS)
                counts['events_with_copy_source_field'] += bool(keys & COPY_FIELDS)
        panels[split] = {'dialogues': len(panel), 'original_events': dict(original), 'annotated_events': dict(labeled),
                         'flows': dict(flows), 'scenario_subflow_strings': len(intents), 'actions': dict(actions), **counts,
                         'declared_sgd_names': sorted((flows.keys() | intents.keys() | actions.keys()) & sgd_names),
                         'normalized_text_matches': overlap(transcripts, old)}
    return {'revision': revision, 'archive': archive, 'splits': panels}


def kvret_and_cqr(root, old):
    revision, files = git_release(root, 'cqr')
    path = root/'kvret-public.tar.gz'
    if sha(path) != KVRET_ARCHIVE:
        raise ValueError('The KVRET mirror archive changed')
    kvret, cqr, seen = {}, {}, set()
    with open_tar(path, 'r:gz') as archive:
        for split in SPLITS:
            name = f'kvret_{split}_public.json'
            with archive.extractfile(name) as raw:
                content = raw.read()
            rows = json.loads(content)
            native = {r['scenario']['uuid']: r for r in rows}
            if len(native) != len(rows) or native.keys() & seen:
                raise ValueError('KVRET source IDs are not unique across original partitions')
            seen.update(native)
            intents, roles, counts, slots = Counter(), Counter(), Counter(), {}
            transcripts = []
            for row in rows:
                intent = row['scenario']['task']['intent']
                intents[intent] += 1
                counts['dialogues_with_kb'] += bool(row['scenario']['kb']['items'])
                words = [event['data']['utterance'] for event in row['dialogue']]
                transcripts.append(fingerprint(words))
                counts['dialogues_with_taxi_term'] += any(TAXI.search(t) for t in words)
                for event in row['dialogue']:
                    role, data = event['turn'], event['data']
                    roles[role] += 1
                    fields = set(keyset(event))
                    counts['driver_events_with_reference_state'] += role == 'driver' and bool(fields & STATES)
                    counts['events_with_protocol_api_field'] += bool(fields & CALL_FIELDS)
                    counts['events_with_copy_source_field'] += bool(fields & COPY_FIELDS)
                    slots.setdefault(intent, set()).update(data.get('slots', ()))
            kvret[split] = {'sha256': sha256(content).hexdigest(), 'dialogues': len(rows), 'intents': dict(intents),
                            'events': dict(roles), 'native_slots_by_intent': {k: sorted(v) for k, v in slots.items()},
                            **counts, 'normalized_text_matches': overlap(transcripts, old)}
            payload, evidence = checked_blob(root/f'cqr-{split}.json', files[f'cqr_{name}'])
            rewrites = json.loads(payload)
            ids = {r['scenario']['uuid'] for r in rewrites}
            if len(ids) != len(rewrites) or ids-native.keys():
                raise ValueError(f'CQR uses missing or repeated native IDs in {split}')
            matches, scenarios, reforms, rewrites_with_slots = 0, 0, 0, 0
            for row in rewrites:
                source = native[row['scenario']['uuid']]
                matches += fingerprint(t['data']['utterance'] for t in source['dialogue']) == fingerprint(
                    t['data']['utterance'] for t in row['dialogue'])
                scenarios += row['scenario'] == source['scenario']
                reformulations = [t['reformulation'] for t in row['dialogue'] if 'reformulation' in t]
                reforms += len(reformulations)
                rewrites_with_slots += sum(bool(r.get('gold_slots')) for r in reformulations)
            cqr[split] = {**evidence, 'dialogues': len(ids), 'native_ids': len(ids),
                          'same_native_scenario': scenarios, 'same_normalized_text_at_native_id': matches,
                          'reformulation_entries': reforms, 'reformulation_entries_with_slots': rewrites_with_slots}
    return {'archive_sha256': KVRET_ARCHIVE, 'splits': kvret}, {'revision': revision, 'splits': cqr}


def run(args):
    old, archives = old_transcripts(args)
    sgd_names = {s['service_name'] for split in SPLITS for s in read(args.sgd/split/'schema.json')}
    report = abcd(args.raw, old, sgd_names)
    kvret, cqr = kvret_and_cqr(args.raw, old)
    atomic_json(args.output, {'stage': 'abcd_kvret_cqr_admission_audit', 'source': sha(__file__),
                             'old_reference_archives': archives, 'old_reference_texts': {k: len(v) for k, v in old.items()},
                             'abcd': report, 'kvret': kvret, 'cqr': cqr, 'new_formal_rosters': 0,
                             'scope': 'Raw release and field coverage. Exact text checks cover the named reference sets only.'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for flag in ('raw', 'multiwoz20', 'crosswoz', 'dstc9', 'sgd', 'output'):
        parser.add_argument('--'+flag, required=True, type=Path)
    run(parser.parse_args())
