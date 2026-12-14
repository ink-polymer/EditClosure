"""Check published source links and genuinely new raw dialogues without model scoring."""

from argparse import ArgumentParser
from collections import Counter, deque
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks.edit_closure_entities import HISTORY, TAXI, VENUES, canonical, log_fields
from benchmarks.edit_closure_multiwoz_reader import raw_split
from benchmarks.replays.edit_closure_paper_matrix_20261125.audit_public_alternatives import (
    fingerprint, keyset, overlap, read, references,
)
from benchmarks.replays import artifact_path
from experiments.io import atomic_json, sha


RELEASES = {
    'multiwoz23.zip': ('https://raw.githubusercontent.com/lexmen318/MultiWOZ-coref/3f53c94c4a81e428b4c1c32e735f36b60d6aed48/MultiWOZ2_3.zip',
                      '367d4e8c58c7489d8019481a4474bd31fe9807ec71c6bc8ac45c22dfa9c4131b'),
    'frames.zip': ('https://download.microsoft.com/download/4/b/f/4bf15895-4152-4008-8e68-605912cf7a65/Frames-dataset.zip',
                   '23b9bcc614a61744de41789b133ef789fcff46978ac363627102bf1194a1f069'),
    'abcd.json.gz': ('https://raw.githubusercontent.com/asappresearch/abcd/6b8700ce67c6b37b062dd7a60abc76d7ef832a97/data/abcd_v1.1.json.gz',
                     '2bdf53ac359543dcdc38d55bc6513e78df120363f8f44870716e909f4606de15'),
    'tooltalk.zip': ('https://codeload.github.com/microsoft/ToolTalk/zip/e05f4ce6132c80ed33392b81535b077d56ab28fd',
                     '287fc2347c8d0f9ef00ce82ccb65dc1470f65ae1ca2eaab96426c0d5ebbfa6bc'),
}
ENDPOINTS = {'depart': 'departure', 'dest': 'destination', 'departure': 'departure', 'destination': 'destination'}
STATE_FIELDS = {'state', 'belief_state', 'dialogue_state', 'slot_values', 'active_intent', 'gold_belief_state'}
PACKAGE_FIELDS = {'ORIGIN_CITY': 'or_city', 'DESTINATION_CITY': 'dst_city', 'NUM_ADULTS': 'n_adults',
                  'NUM_CHILDREN': 'n_children', 'ARE_DATES_FLEXIBLE': 'flex'}
RESERVE_LEDGER = artifact_path(__file__).parents[1]/'edit_closure_multiwoz_20261124/gated-test.json.gz'


def identity(value):
    return str(value).casefold().removesuffix('.json')


def zip_json(path, member):
    with ZipFile(path) as bundle:
        return json.loads(bundle.read(member))


def spoken_pool(paths):
    rows = {}
    for release in (paths.spoken_train_dev, paths.spoken_test):
        for key, dialogue in read(release).items():
            assert key not in rows
            rows[key] = fingerprint(t['text'] for t in dialogue['log'])
    return len(rows), {identity(k) for k in rows}, set(rows.values())


def source_menu(dialogue, acts):
    """Recreate the public rolling menu, before processing the current user turn."""
    queue = [deque(maxlen=HISTORY) for _ in VENUES]
    menus = {}
    seen_taxi = False
    for t in dialogue['turns']:
        stamp = int(t['turn_id'])
        if t['speaker'] == 'USER':
            seen_taxi |= bool(TAXI.search(t['utterance']))
            addresses = {(i, at): name for i, log in enumerate(queue) for at, name in log}
            menus[stamp] = (seen_taxi and len(addresses) >= 2, addresses)
        for slot, value in log_fields(t, acts[t['turn_id']]):
            queue[slot].append((stamp, value))
    return menus


def multiwoz(paths, pools):
    data = zip_json(paths.download_dir/'multiwoz23.zip', 'MultiWOZ2_3/data.json')
    indexed = {identity(k): r for k,r in data.items()}
    assert len(indexed) == len(data)
    ancestors = zip_json(paths.multiwoz21, 'MultiWOZ_2.1/data.json')
    original = {identity(k): fingerprint(t['text'] for t in d['log']) for k, d in ancestors.items()}
    assert len(original) == len(ancestors)
    del ancestors
    references22 = {identity(d['dialogue_id']): d for path in sorted(paths.multiwoz.glob('*/dialogues_*.json'))
                    for d in read(path)}
    assert len(references22) == pools['multiwoz22'][0]
    train, _ = raw_split(paths.multiwoz, 'train')
    trained = {identity(d['dialogue_id']) for d in train}
    dev, _ = raw_split(paths.multiwoz, 'dev')
    tuning = {identity(d['dialogue_id']) for d in dev}
    with gzip.open(RESERVE_LEDGER, 'rt') as older:
        reserve = {(identity(r['dialogue']), int(r['turn']))
                   for r in json.load(older)['partitions']['reserve']['records']['0.25']}
    ledger = read(paths.multiwoz/'entity-confirmation.json')['results']
    scored = {(identity(r['dialogue']), int(r['turn'])) for split in ('test', 'fresh')
              for r in ledger[split]['records']['0.25']}
    del ledger
    exposed = {key for key, _ in scored}
    acts = {identity(k): obj for k, obj in read(paths.multiwoz/'dialog_acts.json').items()}
    counts = Counter()
    rows = []
    origins = [(k, fingerprint(t['text'] for t in d['log'])) for k, d in indexed.items()]
    dialog_scores = set()
    for key, data23 in indexed.items():
        sequence = data23['log']
        source22 = references22.get(key)
        old_turns = {} if source22 is None else {int(t['turn_id']): t for t in source22['turns']}
        menu22 = {} if source22 is None else source_menu(source22, acts[key])
        counts['turns'] += len(sequence)
        counts['turns_with_coreference'] += sum(bool(t.get('coreference')) for t in sequence)
        for position, turn in enumerate(sequence):
            stamp = turn['turn_id']
            assert stamp == position
            eligible, addresses = menu22.get(stamp, (False, {}))
            for record in turn.get('coreference', {}).get('Taxi-Inform', ()):
                slot, _, entity, earlier, _ = record
                if slot.casefold() not in ENDPOINTS:
                    continue
                counts['all_taxi_endpoint_links'] += 1
                if position % 2 != 0:
                    continue
                counts['user_taxi_endpoint_links'] += 1
                earlier_valid = type(earlier) is int and 0 <= earlier < stamp
                counts['user_links_to_a_strictly_earlier_turn'] += earlier_valid
                query_unchanged = stamp in old_turns and fingerprint((old_turns[stamp]['utterance'],)) == fingerprint((turn['text'],))
                source_unchanged = earlier_valid and earlier in old_turns and (
                    fingerprint((old_turns[earlier]['utterance'],)) == fingerprint((sequence[earlier]['text'],)))
                matching = sorted(i for (i,t), name in addresses.items() if t == earlier and name == canonical(entity))
                legal = bool(query_unchanged and source_unchanged and eligible and len(matching) == 1)
                counts['user_links_with_common_old_indexed_turns'] += bool(query_unchanged and source_unchanged)
                counts['user_links_with_unique_earlier_eligible_address'] += legal
                counts['eligible_links_in_prior_fit_dialogues'] += legal and key in trained
                counts['eligible_links_in_prior_entity_scored_dialogues'] += legal and key in exposed
                counts['eligible_links_in_prior_entity_scored_frames'] += legal and (key,stamp) in scored
                counts['eligible_links_in_prior_tuning_dialogues'] += legal and key in tuning
                counts['eligible_links_in_prior_reserve_scored_frames'] += legal and (key,stamp) in reserve
                known = key in trained or key in tuning or (key,stamp) in scored or (key,stamp) in reserve
                counts['eligible_links_with_verified_prior_exposure'] += legal and known
                counts['eligible_links_without_verified_prior_exposure'] += legal and not known
                if legal:
                    dialog_scores.add(key)
                rows.append({'dialogue': key, 'turn': stamp, 'endpoint': ENDPOINTS[slot.casefold()],
                             'previous_turn': earlier, 'same_utterances_as_22': bool(query_unchanged and source_unchanged),
                             'unique_eligible_address': [VENUES[matching[0]], earlier] if legal else None,
                             'prior_fit_dialogue': key in trained, 'prior_entity_scored_dialogue': key in exposed,
                             'prior_entity_scored_frame': (key,stamp) in scored, 'prior_tuning_dialogue': key in tuning,
                             'prior_reserve_scored_frame': (key,stamp) in reserve})
    same21 = sum(key in original for key, _ in origins)
    same21_text = sum(original.get(key) == digest for key, digest in origins)
    return {'dialogues': len(origins), 'source_id_matches_to_original_21': same21,
            'source_id_and_transcript_matches_to_21': same21_text,
            'dialogues_with_at_least_one_exact_old_eligible_address': len(dialog_scores),
            'counts': dict(counts), 'overlap': overlap(origins, pools),
            'prior_fit_dialogues': len(trained), 'prior_entity_scored_frames': len(scored),
            'prior_entity_scored_dialogues': len(exposed), 'records': rows,
            'original_21_sha256': sha(paths.multiwoz21),
            'entity_ledger_sha256': sha(paths.multiwoz/'entity-confirmation.json'),
            'reserve_ledger_sha256': sha(RESERVE_LEDGER)}


def frames(path, pools):
    data = zip_json(path, 'Frames-dataset/frames.json')
    origins, counts = [], Counter()
    for dialogue in data:
        sequence = dialogue['turns']
        origins.append((dialogue['id'], fingerprint(t['text'] for t in sequence)))
        historical_keys = set()
        previous_searches = 0
        for turn in sequence:
            author, labels = turn['author'], turn['labels']
            active = [record for record in labels['frames'] if record['frame_id'] == labels['active_frame']]
            counts['turns'] += 1
            counts['active_frame_defined_turns'] += len(active) == 1
            queries = [q for q in turn.get('db', {}).get('search', ()) if q]
            assert not queries or author == 'wizard'
            assert all(isinstance(q, dict) for q in queries)
            if author == 'user':
                counts['user_turns'] += 1
                counts['user_turns_after_native_search'] += previous_searches > 0
                counts['user_turns_with_at_least_two_preceding_searches'] += previous_searches >= 2
                if len(active) == 1:
                    # Field-name overlap is structural only. It does not declare a schema or equality of values.
                    shared = {PACKAGE_FIELDS[k] for k in historical_keys if k in PACKAGE_FIELDS} & active[0]['info'].keys()
                    counts['user_states_with_two_prior_query_key_matches'] += len(shared) >= 2
            counts['nonempty_search_requests'] += len(queries)
            previous_searches += len(queries)
            historical_keys.update(k for q in queries for k in q if q[k] is not None)
    return {'dialogues': len(origins), **counts, 'overlap': overlap(origins, pools),
            'native_search_schema': 'one vacation-package search interface'}


def abcd(path, pools):
    with gzip.open(path, 'rt') as release:
        data = json.load(release)
    result, origins = {}, []
    for split, dialogues in data.items():
        counts, flows = Counter(), Counter()
        for dialogue in dialogues:
            flows[dialogue['scenario']['flow']] += 1
            original, rows = dialogue['original'], dialogue['delexed']
            assert len(original) == len(rows) and all(a[0] == r['speaker'] for a, r in zip(original,rows,strict=True))
            origins.append((dialogue['convo_id'], fingerprint(row[1] for row in original if row[0] != 'action')))
            previous = 0
            for row in rows:
                counts['turns'] += 1
                counts['turns_with_explicit_slot_value_state_key'] += bool(STATE_FIELDS.intersection(keyset(row)))
                if row['speaker'] == 'customer':
                    counts['customer_turns_after_two_actions'] += previous >= 2
                if row['speaker'] == 'action':
                    targets = row['targets']
                    assert isinstance(targets, list) and len(targets) >= 4 and isinstance(targets[3], list)
                    counts['action_turns'] += 1
                    counts['actions_with_value_arguments'] += bool(targets[3])
                    previous += 1
        result[split] = {'dialogues': len(dialogues), 'flows': len(flows), **counts}
    assert len({i for i, _ in origins}) == len(origins)
    return {'dialogues': len(origins), 'splits': result, 'overlap': overlap(origins, pools)}


def tooltalk(path, pools):
    result, origins = {}, []
    with ZipFile(path) as bundle:
        for part in ('easy','tooltalk'):
            source = [n for n in bundle.namelist() if f'/data/{part}/' in n and n.endswith('.json')]
            counts, api_names = Counter(), set()
            for file in source:
                d = json.loads(bundle.read(file))
                origins.append((d['conversation_id'], fingerprint(t['text'] for t in d['conversation'])))
                previous = 0
                for row in d['conversation']:
                    counts['turns'] += 1
                    counts['turns_with_explicit_slot_value_state_key'] += bool(STATE_FIELDS.intersection(keyset(row)))
                    if row['role'] == 'user':
                        counts['user_turns_after_two_native_requests'] += previous >= 2
                    for call in row.get('apis', ()):
                        request = call['request']
                        assert isinstance(request['parameters'], dict)
                        api_names.add(request['api_name'])
                        counts['native_requests'] += 1
                        counts['native_requests_with_arguments'] += bool(request['parameters'])
                        previous += 1
            result[part] = {'dialogues': len(source), 'unique_api_names': len(api_names), **counts}
    assert len({i for i, _ in origins}) == len(origins)
    return {'dialogues': len(origins), 'partitions': result, 'overlap': overlap(origins, pools)}


def run(paths):
    for file, (_, expected) in RELEASES.items():
        assert sha(paths.download_dir/file) == expected, file
    old = references(paths.crosswoz, paths.multiwoz, paths.sgd)
    old['spokenwoz_raw'] = spoken_pool(paths)
    results = {'multiwoz23': multiwoz(paths, old)}
    for key, file, fn in (('frames','frames.zip',frames), ('abcd','abcd.json.gz',abcd), ('tooltalk','tooltalk.zip',tooltalk)):
        results[key] = fn(paths.download_dir/file, old)
    for key, r in results.items():
        print(key, {k: v for k,v in r.items() if k not in ('records','overlap')}, flush=True)
    atomic_json(paths.output, {'source': sha(__file__), 'releases': RELEASES, 'checks': results,
                               'raw_reference_sources': {k:v[0] for k,v in old.items()},
                               'spokenwoz_inputs': {'train_dev_sha256': sha(paths.spoken_train_dev),
                                                   'test_sha256': sha(paths.spoken_test)},
                               'new_original_protocol_roster_locked': False,
                               'scope': 'annotation_and_ancestry_audit_no_model_scoring'}, replace=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for option in ('crosswoz','multiwoz','multiwoz21','sgd','spoken-train-dev','spoken-test','download-dir','output'):
        parser.add_argument('--'+option, required=True, type=Path)
    run(parser.parse_args())
