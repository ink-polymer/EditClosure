"""CrossWOZ-EN five-slot projection with delayed access to published name acts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse

from experiments.io import sha
from .edit_closure_entities import (
    HISTORY, NULLS, SLOTS, TAXI, VENUES, build_dialogues, canonical, log_fields, public_features,
)
from .edit_closure_multiwoz_reader import MODEL_REVISION, text_bundle, text_matrix


REVISION = 'b014b81fcb1ff74f54681917eee39c14c87af3e5'
ARCHIVES = {
    'train': 'eaa429068175649416a741bd8ba70cf96e73b57e0462d47561c0d4cf557686c9',
    'val': 'ce6cd7b25af9d40d48f68d3201857a9da477a0809972ec74fff0ab3bcb54e78b',
    'test': '660dd35fe2a2be149efda9b622bb3d4ddf6cbdae9ddaf00723b007c9736911fe',
}
ROLES = {'from': SLOTS[3], 'to': SLOTS[4]}


def active_values(message, goal_origins):
    """Project the published current user state and goal-linked source annotations."""
    values = defaultdict(set)
    named = defaultdict(set)
    active_route = []
    for identity, label, slot, raw, realized in message['user_state']:
        if not realized or not isinstance(raw, str):
            continue
        value = canonical(raw)
        if value in NULLS:
            continue
        domain = label.casefold()
        if domain in VENUES and slot.casefold() == 'name':
            field = f'{domain}-name'
            values[field].add(value)
            named[identity].add(value)
        if domain == 'taxi' and slot in ROLES and not raw.startswith('id='):
            field = ROLES[slot]
            values[field].add(value)
            active_route.append((identity, slot, field, value))
    origins = defaultdict(set)
    for identity, slot, field, value in active_route:
        if (origin := goal_origins.get((identity, slot))) is not None and value in named[origin[0]]:
            origins[field].add(origin[1])
    copies = [{'slot': k, 'copy_from': next(iter(v))} for k, v in sorted(origins.items()) if len(v) == 1]
    return {'state': {'slot_values': {k: sorted(v) for k, v in values.items()}}, 'slots': copies}


def to_dialogue(key, source):
    goal = {identity: domain.casefold() for identity, domain, *_ in source['goal']}
    origins = {}
    for identity, label, slot, value, _ in source['goal']:
        if label.casefold() == 'taxi' and slot in ROLES and isinstance(value, str) and value.startswith('id='):
            target = value.removeprefix('id=')
            if target.isdecimal() and goal.get(int(target)) in VENUES:
                origins[identity, slot] = int(target), f'{goal[int(target)]}-name'
    acts = {}
    turns = []
    for when, message in enumerate(source['messages']):
        role = {'usr': 'USER', 'sys': 'SYSTEM'}[message['role']]
        frames = [active_values(message, origins)] if role == 'USER' else []
        turn = {'turn_id': str(when), 'speaker': role, 'utterance': message['content'], 'frames': frames}
        turns.append(turn)
        annotations = defaultdict(list)
        for operation, service, slot, value in message['dialog_act']:
            if slot.casefold() == 'name' and isinstance(value, str):
                annotations[f'{service}-{operation}'].append([slot, value])
        acts[turn['turn_id']] = {'dialog_act': dict(annotations)}
    return {'dialogue_id': 'crosswoz-en:'+key, 'turns': turns}, acts


def public_frames(dialogue, acts):
    counts = [0]*len(VENUES)
    seen_taxi = False
    for turn in dialogue['turns']:
        if turn['speaker'] == 'USER':
            seen_taxi |= bool(TAXI.search(turn['utterance']))
            if seen_taxi and sum(counts) >= 2:
                yield int(turn['turn_id'])
        for i, _ in log_fields(turn, acts[turn['turn_id']]):
            counts[i] = min(HISTORY, counts[i]+1)


def read_split(root, split):
    path = root/f'{split}.json.zip'
    supplied = sha(path)
    if supplied != ARCHIVES[split]:
        raise ValueError(f'CrossWOZ-EN {split} does not match the pinned release')
    with ZipFile(path) as shared:
        data = json.loads(shared.read(f'{split}.json'))
    raw, acts = [], {}
    all_text = []
    for key, source in sorted(data.items()):
        d, a = to_dialogue(key, source)
        all_text.append(d)
        if any(public_frames(d, a)):
            raw.append(d)
            acts[d['dialogue_id']] = a
    return raw, acts, all_text


def embed(root, weights, folder, split, batch_size):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if weights.name != MODEL_REVISION:
        raise ValueError('The original pinned MPNet checkpoint is required')
    original_sha = sha(weights/'model.safetensors')
    raw, _, _ = read_split(root, split)
    texts, text_sha = text_bundle(raw)
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder/f'{split}.npz'
    if destination.exists():
        cached(folder, split, texts, text_sha, original_sha)
        return
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    encoder = AutoModel.from_pretrained(weights, local_files_only=True).eval()
    order = sorted(range(len(texts)), key=lambda i: sum(map(len, texts[i])))
    features = np.empty((len(texts), encoder.config.hidden_size), dtype=np.float32)
    print(split, len(raw), 'dialogues with the public cohort,', len(texts), 'prefix embeddings', flush=True)
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_idx = order[start:start+batch_size]
            batch = tokenizer([texts[i][0] for i in batch_idx], [texts[i][1] for i in batch_idx], padding=True,
                              max_length=96, truncation=True, return_tensors='pt')
            states = encoder(**batch).last_hidden_state
            mask = batch.attention_mask[..., None]
            pooled = (states*mask).sum(dim=1)/mask.sum(dim=1)
            features[batch_idx] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
            if start % (25*batch_size) == 0:
                print(split, start+len(batch_idx), '/', len(texts), flush=True)
    temporary = destination.with_suffix('.tmp.npz')
    np.savez(temporary, features=features, text_sha=text_sha, weight_sha=original_sha)
    temporary.replace(destination)


def cached(folder, split, texts, digest, weight_sha):
    path = folder/f'{split}.npz'
    with np.load(path, allow_pickle=False) as archive:
        features = archive['features']
        if len(features) != len(texts) or str(archive['text_sha']) != digest or str(archive['weight_sha']) != weight_sha:
            raise ValueError(f'Frozen text inputs disagree with {path}')
    return features, {'text_sha': digest, 'weight_sha': weight_sha, 'cache_sha': sha(path), 'release_sha': ARCHIVES[split]}


def load(root, cache, split, vectorizer, weight_sha, vocabularies, places, released=None):
    raw, acts, corpus = read_split(root, split) if released is None else released
    texts, digest = text_bundle(raw)
    features, manifest = cached(cache, split, texts, digest, weight_sha)
    d = build_dialogues(raw, acts, vocabularies, places)
    matrix, vectorizer = text_matrix(texts, features, vectorizer)
    return d, sparse.hstack((matrix, public_features(d)), format='csr'), manifest, corpus, vectorizer


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'weights', 'cache'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--split', required=True, choices=tuple(ARCHIVES))
    parser.add_argument('--batch-size', default=32, type=int)
    args = parser.parse_args()
    embed(args.data, args.weights, args.cache, args.split, args.batch_size)
