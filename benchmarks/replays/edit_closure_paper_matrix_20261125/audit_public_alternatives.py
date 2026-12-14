"""Check downloaded dialogue candidates for source overlap and required annotation fields."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from unicodedata import normalize
from zipfile import ZipFile

from benchmarks.edit_closure_copy_challenge import ARCHIVE_SHA
from benchmarks.edit_closure_crosswoz import ARCHIVES, public_frames
from benchmarks.edit_closure_multiwoz_reader import raw_split
from experiments.io import atomic_json, sha


WORDS = re.compile(r'\w+', re.UNICODE)
COPY_FIELDS = frozenset({'copy_from', 'copy_source', 'source_slot', 'source_slot_id', 'source_entity_id'})
CALL_FIELDS = frozenset({'service_call', 'api_call', 'api_calls', 'tool_call', 'tool_calls', 'function_call'})
ENDS = ('departure', 'destination')
VENUES = {'hotel', 'restaurant', 'attraction'}
ROLE = re.compile(r'^(?:(?:my|the|a|that|this) )?(?:hotel|restaurant|attraction)$')


def read(path):
    return json.loads(path.read_bytes())


def keyset(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k.casefold().replace('-', '_')
            yield from keyset(v)
    elif isinstance(value, list):
        for v in value:
            yield from keyset(v)


def fingerprint(utterances):
    turns = [' '.join(WORDS.findall(normalize('NFKC', utterance).casefold())) for utterance in utterances]
    return sha256('\0'.join(turn for turn in turns if turn).encode()).hexdigest()


def references(crosswoz, multiwoz, sgd):
    result = {'crosswoz_en': [], 'dstc9_en': [], 'multiwoz22': [], 'sgd': []}
    for part, member, expected in [*((x, 'crosswoz_en', stamp) for x, stamp in ARCHIVES.items()),
                                  ('dstc9-250', 'dstc9_en', ARCHIVE_SHA)]:
        path = crosswoz/f'{part}.json.zip'
        if sha(path) != expected:
            raise ValueError(f'Unexpected revision for {part}')
        with ZipFile(path) as bundle:
            src = json.loads(bundle.read(f'{part}.json'))
        result[member].extend((k, fingerprint(t['content'] for t in r['messages'])) for k, r in src.items())
    result['multiwoz22'] = [(r['dialogue_id'], fingerprint(t['utterance'] for t in r['turns']))
                            for p in sorted(multiwoz.glob('*/dialogues_*.json')) for r in read(p)]
    result['sgd'] = [(r['dialogue_id'], fingerprint(t['utterance'] for t in r['turns']))
                     for p in sorted(sgd.glob('*/dialogues_*.json')) for r in read(p)]
    if any(not rows for rows in result.values()):
        raise ValueError('A previous raw corpus is missing')
    return {k: (len(v), {str(i).casefold().removesuffix('.json') for i, _ in v}, {t for _, t in v}) for k, v in result.items()}


def overlap(rows, prior):
    ids = [str(key).casefold().removesuffix('.json') for key, _ in rows]
    texts = [digest for _, digest in rows]
    return {k: {'reference_dialogues': n, 'cross_corpus_id_string_matches': sum(key in keys for key in ids),
                'normalized_transcript_matches': sum(digest in fingerprints for digest in texts)}
            for k, (n, keys, fingerprints) in prior.items()}


def spoken(path, old):
    data = read(path)
    origins, counts = [], Counter()
    for identity, dialog in data.items():
        raw, acts = [], {}
        for i, step in enumerate(dialog['log']):
            timestamp = str(i)
            speaker = step['tag'].upper()
            if speaker != ('USER', 'SYSTEM')[i % 2]:
                raise ValueError('Unexpected SpokenWOZ speaker/timestamp format')
            raw.append({'turn_id': timestamp, 'speaker': speaker, 'utterance': step['text']})
            acts[timestamp] = {'dialog_act': step['dialog_act']}
            taxi = step['metadata'].get('taxi', {}).get('semi', {})
            counts['taxi_endpoint_state_values'] += sum(bool(taxi.get(k)) for k in ENDS)
            counts['native_copy_marker_turns'] += bool(COPY_FIELDS.intersection(keyset(step)))
            for action, pairs in step['dialog_act'].items():
                if action.casefold().startswith('taxi-'):
                    counts['taxi_endpoint_acts'] += sum(slot.casefold() in ENDS for slot, _ in pairs)
                    counts['explicit_venue_role_endpoint_acts'] += sum(slot.casefold() in ENDS and bool(ROLE.fullmatch(v.strip().casefold()))
                                                                       for slot, v in pairs if isinstance(v, str))
        route_goal = dialog['goal'].get('taxi', {}).get('info', {})
        counts['explicit_venue_role_endpoint_goals'] += sum(isinstance(route_goal.get(f), str) and bool(ROLE.fullmatch(route_goal[f].strip().casefold()))
                                                          for f in ENDS)
        eligible = list(public_frames({'turns': raw}, acts))
        counts['legally_readable_frames'] += len(eligible)
        counts['legally_readable_dialogues'] += bool(eligible)
        if identity.casefold().removesuffix('.json') not in old['multiwoz22'][1]:
            counts['readable_frames_with_distinct_multiwoz_ids'] += len(eligible)
            counts['readable_dialogues_with_distinct_multiwoz_ids'] += bool(eligible)
        origins.append((identity, fingerprint(t['utterance'] for t in raw)))
    return {'dialogues': len(origins), **counts, 'overlap': overlap(origins, old),
            'admission': 'missing_reference_copy_source_for_taxi_endpoints'}


def star(path, old):
    counts, origins = Counter(), []
    with ZipFile(path) as z:
        for name in z.namelist():
            if '/dialogues/' not in name or not name.endswith('.json'):
                continue
            dialog = json.loads(z.read(name))
            events = dialog['Events']
            turns = [t for t in events if t['Action'] == 'utter']
            queries = [t for t in events if t['Action'] == 'query']
            counts['dialogues_with_two_apis'] += len({t['APIName'] for t in queries}) >= 2
            counts['query_events'] += len(queries)
            counts['queries_with_two_constraints'] += sum(len(t['Constraints']) >= 2 for t in queries)
            counts['predicted_state_utterances'] += sum('PredictedBeliefState' in t for t in turns)
            counts['nonpredicted_state_utterances'] += sum(bool({'dialogue_state', 'belief_state', 'state', 'gold_belief_state'}.intersection(keyset(t)))
                                                         for t in turns)
            origins.append((dialog['DialogueID'], fingerprint(t['Text'] for t in turns)))
    return {'dialogues': len(origins), **counts, 'overlap': overlap(origins, old),
            'admission': 'published_belief_states_are_predictions'}


def risawoz(path, old):
    data = read(path)
    origins, counts = [], Counter()
    for d in data:
        counts['taxi_dialogues'] += 'taxi' in {x.casefold() for x in d['domains']}
        counts['multidomain_dialogues'] += len(d['domains']) > 1
        utterances = []
        for t in d['dialogue']:
            # Released utterances are [transcript, entity-alignment map] pairs.
            utterances.extend((t['user_utterance'][0], t['system_utterance'][0]))
            counts['turns_with_database_results'] += bool(t['db_results'])
            counts['turns_with_native_call_fields'] += bool(CALL_FIELDS.intersection(keyset(t)))
            counts['turns_with_belief_state'] += bool(t['belief_state'])
        origins.append((d['dialogue_id'], fingerprint(utterances)))
    return {'dialogues': len(origins), **counts, 'overlap': overlap(origins, old),
            'admission': 'no_taxi_and_no_original_request_log_in_published_file'}


def atod(path, old):
    data = read(path)
    origins, counts = [], Counter()
    for dialog in data:
        turns = dialog['turns']
        counts['turns'] += len(turns)
        counts['turns_with_native_call_fields'] += sum(bool(CALL_FIELDS.intersection(keyset(t))) for t in turns)
        counts['turns_with_goal_labels'] += sum(bool(t['all_goals']) for t in turns)
        origins.append((dialog['dialogue_id'], fingerprint(t['utterance'] for t in turns)))
    return {'dialogues': len(origins), **counts, 'overlap': overlap(origins, old),
            'admission': 'goal_lifecycle_labels_without_original_request_log'}


def old_multiwoz_candidates(root, history):
    data = read(history)['results']
    acts = read(root/'dialog_acts.json')
    result = {}
    for split in ('test', 'fresh'):
        raw, _ = raw_split(root, split)
        eligible = {(r['dialogue_id'], i) for r in raw for i in public_frames(r, acts[r['dialogue_id']])}
        checked = {(r['dialogue'], r['turn']) for r in data[split]['records']['0.25']}
        result[split] = {'eligible_dialogues': len({k for k, _ in eligible}), 'eligible_frames': len(eligible),
                         'previously_scored_frames': len(eligible & checked), 'unscored_frames': len(eligible-checked)}
    return result


def spoken_old_goal_matches(spoken_path, old_path):
    def constraints(goal):
        return tuple(sorted((domain, field, k.casefold(), str(v).strip().casefold())
            for domain in sorted(VENUES | {'taxi', 'train', 'hospital', 'police'})
            for field in ('info', 'book') for k, v in goal.get(domain, {}).get(field, {}).items()
            if k.casefold() != 'invalid' and v not in ('', None)))

    with ZipFile(old_path) as bundle:
        previous = json.loads(bundle.read('MultiWOZ_2.1/data.json'))
    previous = {k.casefold().removesuffix('.json'): constraints(d['goal']) for k, d in previous.items()}
    paired = [(constraints(d['goal']), previous[k.casefold().removesuffix('.json')])
              for k, d in read(spoken_path).items() if k.casefold().removesuffix('.json') in previous]
    return {'archive_sha256': sha(old_path), 'same_id_pairs': len(paired),
            'same_nonempty_goal_constraints': sum(bool(l) and l == r for l, r in paired)}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for option in ('crosswoz', 'multiwoz', 'sgd', 'download-dir', 'output'):
        cli.add_argument('--'+option, type=Path, required=True)
    args = cli.parse_args()
    old = references(args.crosswoz, args.multiwoz, args.sgd)
    releases = {'spokenwoz-test.json': spoken, 'starv2.zip': star, 'x-risawoz-en-test.json': risawoz,
                'atod-medium.json': atod, 'atod-complex.json': atod}
    audits = {name: {'sha256': sha(args.download_dir/name), **inspect(args.download_dir/name, old)}
              for name, inspect in releases.items()}
    prior_result = args.multiwoz/'entity-confirmation.json'
    multiwoz = old_multiwoz_candidates(args.multiwoz, prior_result)
    goal_ancestry = spoken_old_goal_matches(args.download_dir/'spokenwoz-test.json', args.download_dir/'multiwoz21-goals.zip')
    atomic_json(args.output, {'source': sha(__file__), 'status': 'candidate_audit', 'new_holdout_locked': False,
                'checked_public_files': audits, 'multiwoz_history': sha(prior_result), 'earlier_multiwoz': multiwoz,
                'spokenwoz_id_and_goal_check': goal_ancestry}, replace=False)
    for name, audit in audits.items():
        print(name, {k:v for k,v in audit.items() if k != 'overlap'}, flush=True)
    print('MultiWOZ previously evaluated strata', multiwoz, flush=True)
    print('SpokenWOZ ID and goal check', goal_ancestry, flush=True)
