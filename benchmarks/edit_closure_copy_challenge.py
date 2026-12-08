"""Confirm learned COPY ranking on the independently collected DSTC9 release."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from scipy import sparse

from experiments.io import atomic_json, sha
from .benchmark_edit_closure_copy_rank import RATE, other_queries, pick_query, replay_query, views
from .benchmark_edit_closure_replan import evaluation, source_signature, summarize
from .edit_closure_copy_rank import query_features
from .edit_closure_crosswoz import public_frames, read_split, to_dialogue
from .edit_closure_entities import build_dialogues, public_features
from .edit_closure_entity_belief import valid
from .edit_closure_multiwoz_reader import MODEL_REVISION, text_bundle, text_matrix, transcript_hash
from .edit_closure_noisy_dialogue import SEEDS


ARCHIVE_SHA = '5284e3d40230b3e75778656f52a052191a0c63db4f3dc8568526ad3734e6a6f6'


def release(data, old):
    file = data/'dstc9-250.json.zip'
    if sha(file) != ARCHIVE_SHA:
        raise ValueError('Unexpected DSTC9 dialogue release')
    older = [dialogue for split in ('train', 'val', 'test') for dialogue in read_split(data, split)[2]]
    old_ids = {d['dialogue_id'].split(':', 1)[-1] for d in older}
    known = {transcript_hash(d) for d in older}
    multiwoz = {transcript_hash(d) for path in old.glob('*/dialogues_*.json') for d in json.loads(path.read_bytes())}
    if not multiwoz:
        raise ValueError('Provide the previously used MultiWOZ files for transcript exclusion')
    known.update(multiwoz)
    with ZipFile(file) as archive:
        collection = json.loads(archive.read('dstc9-250.json'))
    raw, acts, collisions = [], {}, []
    excluded = 0
    for identity, value in sorted(collection.items()):
        dialogue, actions = to_dialogue(identity, value)
        digest = transcript_hash(dialogue)
        if digest in known:
            excluded += 1
            continue
        known.add(digest)
        key = f'dstc9-crosswoz-en:{identity}'
        dialogue['dialogue_id'] = key
        if any(public_frames(dialogue, actions)):
            raw.append(dialogue)
            acts[key] = actions
            if identity in old_ids:
                collisions.append(key)
    trace = {'released_dialogues': len(collection), 'exact_transcript_excluded': excluded,
             'raw_numeric_id_matches': len(collection.keys() & old_ids), 'ids_with_numeric_matches': collisions,
             'prior_multiwoz_transcripts': len(multiwoz), 'archive_sha': ARCHIVE_SHA}
    return raw, acts, trace


def encode(raw, weights, cache, expected_sha):
    import torch
    from transformers import AutoModel, AutoTokenizer

    texts, digest = text_bundle(raw)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/'dstc9-250.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as storage:
            if str(storage['text_sha']) != digest or str(storage['weight_sha']) != expected_sha:
                raise ValueError('Stale independent MPNet cache')
            return storage['features'], texts, digest
    if weights.name != MODEL_REVISION or sha(weights/'model.safetensors') != expected_sha:
        raise ValueError('Use exactly the original MPNet checkpoint')
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    reader = AutoModel.from_pretrained(weights, local_files_only=True).eval()
    order = sorted(range(len(texts)), key=lambda i: sum(map(len, texts[i])))
    features = np.empty((len(texts), reader.config.hidden_size), dtype=np.float32)
    print('held-out text encoding', len(raw), 'dialogues and', len(texts), 'prefixes', flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), 32):
            rows = order[start:start+32]
            inputs = tokenizer([texts[i][0] for i in rows], [texts[i][1] for i in rows], padding=True,
                               max_length=96, truncation=True, return_tensors='pt')
            output = reader(**inputs).last_hidden_state
            mask = inputs.attention_mask[..., None]
            vectors = (output*mask).sum(dim=1)/mask.sum(dim=1)
            features[rows] = torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()
    path_tmp = path.with_suffix('.tmp.npz')
    np.savez(path_tmp, features=features, text_sha=digest, weight_sha=expected_sha)
    path_tmp.replace(path)
    return features, texts, digest


def record(frame, original, model):
    case = frame.case
    controls = other_queries(frame)
    fields = case.fields
    params = (model['ranker'], model['blend'], original['trust']) if model['forecast'] else ()
    features = [query_features(frame, q, *params) for q in fields]
    chosen = fields[pick_query(features, model['utility'], fields.index(controls['ec2']), model['margin'])]
    local = fields[pick_query(features, model['local'], fields.index(controls['local_analytic']), model['local_margin'])]
    selected = {'replan': chosen, 'independent': local, 'ec2': controls['ec2'], 'mi': controls['mi'], 'same_read_fixed': chosen}
    baseline = case.worlds[frame.start]
    sources = source_signature(baseline)
    no_read = int(valid(baseline.answer, case.reference))
    present = sum(s >= 0 for s in case.sources)
    capture = sum(s >= 0 and s == guess for s, guess in zip(case.sources, sources, strict=True))
    outcome = {'dialogue': case.dialogue, 'turn': case.turn, 'fields': fields, 'selected': selected,
               'source_labels': present, 'wrong_sources_before': present-capture,
               'support': any(valid(w.answer, case.reference) for w in case.worlds),
               'expected': {'no_read': no_read}, 'source': {'no_read': capture}, 'repaired_source': {'no_read': 0.},
               'source_and_state': {'no_read': 0.}, 'changed': {'no_read': 0.}, 'sampled': {'no_read': [no_read]*len(SEEDS)},
               'clean': {}, 'start': {'plan': baseline.plan, 'answer': baseline.answer, 'sources': sources},
               'reference': [sorted(values) for values in case.reference], 'reference_sources': case.sources}
    memo = {}
    for method, q in selected.items():
        local_only, fixed = method == 'independent', method == 'same_read_fixed'
        key = (q, local_only, fixed)
        if key not in memo:
            memo[key] = replay_query(frame, q, original['trust'], model['ranker'], model['blend'], local_only, fixed)
        score = memo[key]
        if not local_only and fixed and score.clean['plan'] != baseline.plan:
            raise ValueError('The same-read control changed its plan')
        if local_only and sum(a != b for a, b in zip(baseline.answer, score.clean['answer'], strict=True)) > 1:
            raise ValueError('The independent decoder changed two or more slots')
        for name, value in zip(('expected', 'source', 'repaired_source', 'source_and_state', 'changed', 'sampled', 'clean'),
                               (score.exact, score.sources, score.source_repairs, score.joint_repairs,
                                score.changed, score.sampled, score.clean), strict=True):
            outcome[name][method] = value
    previous = evaluation(case, original['prior'], RATE, original['trust'], open_mode=True, guard=original['guard'])
    outcome['legacy'] = {'ec2': previous['expected']['ec2'], 'analytic': previous['expected']['replan'],
                         'repaired_source': previous['repaired_source']['replan']}
    return outcome


def comparison(rows):
    main = summarize(rows)
    legacy = Counter()
    for row in rows:
        legacy.update(row['legacy'])
    main['legacy'] = {k: total/len(rows) if k != 'repaired_source' else total for k, total in legacy.items()}
    return main


def run(data, old, cache, weights, reader, frozen, bundle, output):
    original, learned = joblib.load(frozen), joblib.load(bundle)
    if learned['initializer_sha'] != sha(frozen) or learned['reader_sha'] != sha(reader):
        raise ValueError('Confirmation must preserve the frozen reader and plan proposals')
    for name, digest in learned['inputs'].items():
        if sha(Path(__file__).with_name(name)) != digest:
            raise ValueError('Algorithm changed since the held-out policy was frozen')
    raw, acts, trace = release(data, old)
    features, strings, text_sha = encode(raw, weights, cache, original['weight_sha'])
    route = original['routes']
    d = build_dialogues(raw, acts, route['vocab'], route['places'])
    base, _ = text_matrix(strings, features, joblib.load(reader)['vectorizer'])
    matrix = sparse.hstack((base, public_features(d)), format='csr')
    rows = [record(frame, original, learned) for frame in views(d, matrix, original)]
    primary = comparison(rows)
    conservative = comparison([r for r in rows if r['dialogue'] not in set(trace['ids_with_numeric_matches'])])
    result = {'trace': trace, 'rate': RATE, 'bundle_sha': sha(bundle), 'weight_sha': original['weight_sha'],
              'text_sha': text_sha, 'full': primary, 'disjoint_numeric_ids': conservative, 'rows': rows}
    atomic_json(output, result)
    print('full held-out', primary['frames'], primary['accuracy'], primary['contrasts'], flush=True)
    print('disjoint raw numeric IDs', conservative['frames'], conservative['accuracy'], conservative['contrasts'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    flags = ('data', 'old', 'cache', 'weights', 'reader', 'frozen', 'bundle', 'output')
    for flag in flags:
        cli.add_argument('--'+flag, required=True, type=Path)
    args = cli.parse_args()
    run(*(getattr(args, flag) for flag in flags))
