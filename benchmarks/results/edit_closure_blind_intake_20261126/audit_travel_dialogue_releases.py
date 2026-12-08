"""Check three pinned public dialogue and travel releases for eligible holdouts."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from subprocess import check_output

from benchmarks import edit_closure_holdout_intake as intake
from benchmarks.results.edit_closure_paper_matrix_20261125.audit_public_alternatives import (
    CALL_FIELDS, COPY_FIELDS, fingerprint, keyset, overlap,
)
from experiments.io import atomic_json, sha
from .audit_abcd_kvret import STATES, TAXI, checked_blob


GROUP_TRAVEL = '892da89688e1a97de9ee8f994893aca44b3bfd7a'
COMPASS = '8f4b4dec8dd05f5524415a3616e1982de2652466'
CLEM_TODD = '35b64c2338fd46bf9d779e41a8cfb0a60092b296'
HAN = re.compile(r'[\u3400-\u9fff]')
CONVERSATION = {'conversation', 'messages', 'dialogue', 'turns', 'history'}
ROLE_TEXT = re.compile(r'(?m)^(?:User|System|Assistant):[ \t]*([^\n]*)$')
TOOL_CALL = re.compile(r'(?m)^\[TOOL CALL #\d+\] ([\w.]+)\s+- Args:')


class Release:
    def __init__(self, root, revision):
        self.root, self.revision = root, revision
        if check_output(['git', '-C', str(root), 'rev-parse', 'HEAD']).decode().strip() != revision:
            raise ValueError(f'Unexpected release revision at {root}')
        tree = check_output(['git', '-C', str(root), 'ls-tree', '-rz', revision])
        self.files, self.verified = {}, {}
        for entry in tree.decode().split('\0')[:-1]:
            properties, key = entry.split('\t', 1)
            _, kind, digest = properties.split()
            if kind == 'blob':
                self.files[key] = digest

    def bytes(self, path):
        local = self.root/path
        payload, record = checked_blob(local, {'sha': self.files[path], 'size': local.stat().st_size})
        self.verified[path] = record
        return payload

    def json(self, path):
        return json.loads(self.bytes(path))

    def jsonl(self, path):
        return [json.loads(row) for row in self.bytes(path).splitlines()]

    def receipt(self):
        fingerprint = sha256(json.dumps(self.verified, sort_keys=True).encode()).hexdigest()
        return {'commit': self.revision, 'verified_git_blobs': len(self.verified), 'file_receipt_digest': fingerprint}


def group_travel(root, prior):
    release = Release(root, GROUP_TRAVEL)
    rows = release.jsonl('datas/test.jsonl')
    identifiers, openings, fields = set(), [], Counter()
    for row in rows:
        if row['task_id'] in identifiers:
            raise ValueError('Repeated GroupTravelBench task ID')
        identifiers.add(row['task_id'])
        turns = row['initial_messages']
        speakers = {m['role'] for m in turns}
        if not turns or not speakers <= row['user_preferences'].keys():
            raise ValueError('Invalid GroupTravelBench opening speaker')
        fields['chinese_queries'] += bool(HAN.search(row['query']))
        fields['opening_messages'] += len(turns)
        fields['chinese_openings'] += sum(bool(HAN.search(r['content'])) for r in turns)
        fields['tasks_with_assistant_utterances'] += any(r['role'].casefold() in ('assistant', 'system') for r in turns)
        fields['openings_with_reference_state'] += sum(bool(STATES.intersection(keyset(r))) for r in turns)
        fields['openings_with_copy_source'] += sum(bool(COPY_FIELDS.intersection(keyset(r))) for r in turns)
        fields['openings_with_call_fields'] += sum(bool(CALL_FIELDS.intersection(keyset(r))) for r in turns)
        openings.append((row['task_id'], fingerprint([row['query'], *(r['content'] for r in turns)])))
    return {**release.receipt(), 'tasks': len(rows), 'difficulty': dict(Counter(r['difficulty_type'] for r in rows)),
            'opening_fields': sorted({k for r in rows for m in r['initial_messages'] for k in m}),
            'counts': dict(fields), 'query_and_opening_overlap': overlap(openings, prior)}


def compass(root, prior):
    release = Release(root, COMPASS)
    known, tasks, counts = set(), [], Counter()
    for path in ('tasks/sampled_tasks.jsonl', 'tasks/complex_sampled_tasks.jsonl'):
        rows = release.jsonl(path)
        for row in rows:
            if row['task_id'] in known:
                raise ValueError('Repeated COMPASS task ID')
            known.add(row['task_id'])
            counts['task_level_ground_truth'] += bool(row['ground_truth'])
            counts['tasks_with_dialogue_lists'] += any(isinstance(row.get(key), list) for key in CONVERSATION)
            counts['tasks_with_taxi_in_query'] += bool(TAXI.search(row['user_query']))
            tasks.append((row['task_id'], fingerprint([row['user_query']])))
        counts[path] = len(rows)
    examples = {}
    for path in sorted(p for p in release.files if p.startswith('analysis/') and p.endswith('.md')):
        text = release.bytes(path).decode()
        calls = Counter(TOOL_CALL.findall(text))
        visible = ROLE_TEXT.findall(text)
        examples[path] = {'role_turn_markers': len(visible), 'tool_call_markers': calls.total(), 'methods': dict(calls),
                          'reference_state_markers': sum(bool(re.search(r'(?im)^\s*'+key+r'\s*[:=]', text)) for key in STATES),
                          'copy_source_markers': sum(bool(re.search(r'(?im)^\s*'+key+r'\s*[:=]', text)) for key in COPY_FIELDS)}
    result_files = [p for p in release.files if p.startswith('analysis/extracted_results/') and p.endswith('.json')]
    performance_keys = {key for path in sorted(result_files) for key in release.json(path)}
    return {**release.receipt(), 'counts': dict(counts), 'task_query_overlap': overlap(tasks, prior),
            'log_examples': examples, 'result_json_files': len(result_files), 'result_record_fields': sorted(performance_keys)}


def clem_todd(root, prior):
    release = Release(root, CLEM_TODD)
    paths = sorted(p for p in release.files if p.startswith('results/') and p.endswith('/instance.json'))
    totals, domains, tasks, source_ids, generated, original = Counter(), Counter(), Counter(), Counter(), [], []
    action_types = Counter()
    for path in paths:
        episode = Path(path).parent.as_posix()
        instance = release.json(path)['data']
        src = instance['filename']
        source_ids[intake.identity(src)] += 1
        domains.update(instance['domains'].keys())
        tasks[instance['data_split']] += 1
        turns = release.json(episode+'/dialogue.json')
        interactions = release.json(episode+'/interactions.json')
        target = interactions['Evaluation']
        if target['filename'] != src or target['dialogue_type'] != instance['dialogue_type']:
            raise ValueError('The published interaction does not match its parent instance')
        totals['single_service_episodes'] += len(instance['domains']) == 1
        totals['episodes_with_taxi_service'] += 'taxi' in instance['domains']
        totals['episodes_with_task_level_ground_truth_slots'] += isinstance(target['slots_gt'], dict)
        totals['published_dialogue_records'] += len(turns)
        totals['user_utterances'] += sum(isinstance(m.get('user'), str) for m in turns)
        totals['system_utterances'] += sum(isinstance(m.get('system'), str) for m in turns)
        totals['records_with_reference_state'] += sum(bool(STATES.intersection(keyset(m))) for m in turns)
        totals['records_with_copy_source'] += sum(bool(COPY_FIELDS.intersection(keyset(m))) for m in turns)
        totals['records_with_structured_call_fields'] += sum(bool(CALL_FIELDS.intersection(keyset(m))) for m in turns)
        action_types.update(event['action']['type'] for step in interactions['turns'] for event in step)
        generated.append((src, fingerprint(value for m in turns for k, value in m.items() if k in ('user', 'system'))))
        for stem in ('gt_corpus_dialogue.txt', 'corpus_dialogue.txt'):
            gold_path = episode+'/'+stem
            if gold_path in release.files:
                lines = re.split(r'(?m)^(?:User|System):\s*', release.bytes(gold_path).decode())[1:]
                original.append((src, fingerprint(lines)))
    expected_parents = prior['multiwoz22'][1]
    return {**release.receipt(), 'episodes': len(paths), 'unique_origin_dialogues': len(source_ids),
            'origin_file_multiplicity': dict(Counter(source_ids.values())), 'source_splits': dict(tasks),
            'origin_ids_in_multiwoz': sum(key in expected_parents for key in source_ids),
            'domains': dict(domains), 'counts': dict(totals), 'interaction_action_types': dict(action_types),
            'generated_overlap': overlap(generated, prior), 'publisher_reference_transcripts': len(original),
            'publisher_reference_overlap': overlap(original, prior)}


def run(args):
    references = intake.prior_index(args)
    manifest = intake.verify_prior_index(references)
    atomic_json(args.output, {'stage': 'travel_release_holdout_intake_audit', 'source': sha(__file__),
                              'reference_manifests': manifest, 'group_travelbench': group_travel(args.group_travel, references),
                              'compass': compass(args.compass, references), 'clem_todd': clem_todd(args.clem_todd, references),
                              'new_locked_groups': 0})


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('group-travel', 'compass', 'clem-todd', 'crosswoz', 'multiwoz', 'multiwoz21', 'sgd',
                 'spoken-train-dev', 'spoken-test', 'output'):
        cli.add_argument('--'+name, type=Path, required=True)
    run(cli.parse_args())
