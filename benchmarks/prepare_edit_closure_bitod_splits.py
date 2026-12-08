"""Prepare BiToD's official English splits for a paired one-read evaluation."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from experiments.io import atomic_json, sha
from . import edit_closure_holdout_intake as intake
from . import prepare_edit_closure_bitod as bitod


RELEASE = bitod.audit_bitod.RELEASE+'data/'
FILES = {'train': 'en_train.json', 'valid': 'en_valid.json', 'test': 'en_test.json'}
SPLIT_DIGESTS = {
    'train': '3a29e4cf91248c7f047f6b7c9f880dce7332802c76e240a74024a26640bcd082',
    'valid': '7445c76f4f280bb39d36f65ae3b35ff7aeddcd9ecddaf0783c0e56c3a6f32d30',
    'test': bitod.audit_bitod.TEST_SHA,
}


def eligible_roster(data, schema):
    """Reconstruct the original multi-domain, categorical-equality window for each public split."""
    roster = []
    for dialogue, raw in sorted(data.items()):
        if raw['Dialogue_id'] != dialogue:
            raise ValueError(f'BiToD dialogue ID differs from the published key: {dialogue}')
        events = raw['Events']
        services = {e['active_intent'] for e in events if e['Agent'] == 'User'}-{'chat'}
        if len({api.removesuffix('_search').removesuffix('_booking') for api in services}) < 2:
            continue
        latest, seen = defaultdict(dict), set()
        for index, event in enumerate(events):
            if event['Agent'] == 'Wizard' and 'API' in event:
                api = event['API']
                if event['Actions'] != 'query' or api not in seen:
                    raise ValueError(f'BiToD request has no earlier user state: {dialogue}/{index}')
                latest[api].update({slot: (index, value)
                                    for slot, value in bitod.categorical_call(event, schema[api]).items()})
                continue
            if event['Agent'] != 'User' or (api := event['active_intent']) == 'chat':
                continue
            seen.add(api)
            targets = event['state'][api]
            if len(latest[api]) < 2 or any(v is None for _, v in latest[api].values()):
                continue
            if any(p['relation'] != 'equal_to' or len(p['value']) != 1
                   or str(p['value'][0]).casefold() not in schema[api][name]
                   for name, p in targets.items() if name in schema[api]):
                continue
            roster.append({'dialogue': dialogue, 'event': index, 'api': api,
                           'addresses': [[s, at] for s, (at, _) in sorted(latest[api].items())]})
    return roster


def transcript_indexes(data, roster):
    scoring = defaultdict(set)
    for r in roster:
        scoring[r['dialogue']].add(r['event'])
    full, prefixes, relevant, task_texts = set(), set(), set(), set()
    for dialogue, raw in data.items():
        text = [(i, e['Text']) for i, e in enumerate(raw['Events']) if e['Agent'] in ('User', 'Wizard') and e.get('Text')]
        if not text:
            raise ValueError(f'Published record {dialogue} has no public utterances')
        digests = tuple(intake.prefix_fingerprints(t for _, t in text))
        prefixes.update(digests)
        full.add(digests[-1])
        relevant.update(h for (i, _), h in zip(text, digests, strict=True) if i in scoring[dialogue])
        task = intake.normalized_turn(raw['Scenario']['UserTask'])
        if task:
            task_texts.add(task)
    return {'ids': set(data), 'transcripts': full, 'prefixes': prefixes, 'score_prefixes': relevant, 'task_texts': task_texts}


def cross_split_overlap(indexes):
    return {f'{a}/{b}': {
        'dialogue_ids': len(left['ids'] & right['ids']),
        'full_transcripts': len(left['transcripts'] & right['transcripts']),
        'scored_prefixes': len((left['score_prefixes'] & right['prefixes']) | (right['score_prefixes'] & left['prefixes'])),
        'user_task_texts': len(left['task_texts'] & right['task_texts']),
    } for (a, left), (b, right) in combinations(indexes.items(), 2)}


def run(data_dir, apis, output):
    archive = bitod.audit_bitod.read(bitod.AUDIT)
    paths = {split: data_dir/name for split, name in FILES.items()}
    if any(sha(path) != SPLIT_DIGESTS[split] for split, path in paths.items()):
        raise ValueError('An official BiToD English split differs from the pinned public release')
    test, schema = bitod.verified_inputs(paths['test'], apis, archive)
    splits = {split: bitod.audit_bitod.read(path) if split != 'test' else test for split, path in paths.items()}
    rosters = {split: eligible_roster(data, schema) for split, data in splits.items()}
    expected = sorted(archive['equality_subset'], key=lambda r: (r['dialogue'], r['event']))
    if rosters['test'] != expected:
        raise ValueError('The published test roster disagrees with the independently audited test windows')
    overlap = cross_split_overlap({split: transcript_indexes(data, rosters[split]) for split, data in splits.items()})
    output.mkdir(parents=True)
    source_files = {s: {'source': RELEASE+FILES[s], 'sha256': sha(paths[s]), 'original_dialogues': len(splits[s])} for s in paths}
    if any(any(row[k] for k in ('dialogue_ids', 'full_transcripts', 'scored_prefixes')) for row in overlap.values()):
        atomic_json(output/'overlap-review.json', {'source_files': source_files, 'cross_split_overlap': overlap})
        raise ValueError('Exact split overlap needs review before setting aside a blind test set')

    evidence = {}
    for split, data in splits.items():
        frames, labels, reads, _ = bitod.materialize(data, schema, rosters[split])
        folder = output/split
        folder.mkdir()
        public, reference = folder/'public-inputs.json', folder/'reference.json'
        atomic_json(public, {'source': 'BiToD-English-'+split, 'read_budget': 1, 'categorical_schema': schema, 'frames': frames})
        atomic_json(reference, {'public_input_sha256': sha(public), 'frames': labels})
        evidence[split] = {'eligible_dialogues': len({r['dialogue'] for r in frames}), 'eligible_frames': len(frames),
                           'legal_addresses': sum(reads.values()), 'by_api': dict(Counter(x['api'] for x in frames)),
                           'public_input_sha256': sha(public), 'reference_sha256': sha(reference)}
    atomic_json(output/'receipt.json', {'stage': 'bitod_english_dataset_ready', 'source': sha(__file__),
        'materializer_sha256': sha(bitod.__file__), 'old_source_audit_sha256': sha(bitod.AUDIT),
        'original_protocol_sha256': sha(bitod.PROTOCOL), 'source_files': source_files, 'cross_split_overlap': overlap,
        'prior_overlap_audit': archive['prior_overlap'], 'splits': evidence, 'read_budget': 1,
        'iid_replacement_rate': 0.25, 'comparison_unit': 'original_dialogue', 'confidence_level': 0.95,
        'required_lower_bound': 'strictly_positive_after_multiple_comparison_correction', 'model_scored': False})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data-dir', 'apis', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    run(args.data_dir, args.apis, args.output)
