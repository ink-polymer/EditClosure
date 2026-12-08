"""Frozen MPNet text features and train-only edit heads for MultiWOZ 2.2."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from experiments.io import sha


GROUPS = (('hotel-bookday', 'restaurant-bookday', 'train-day'),
          ('hotel-bookpeople', 'restaurant-bookpeople', 'train-bookpeople'),
          ('hotel-area', 'restaurant-area', 'attraction-area'),
          ('hotel-pricerange', 'restaurant-pricerange'))
UNSET, ANY, OUTSIDE = '', 'dontcare', '<outside-schema>'
NORMAL = 3
TRAIN_LIMIT = 4096
RESERVE_LIMIT = 1000
DATA_REVISION = 'fe0c8e65cfcd8462bd33c86e35f21addc84ca82b'
MODEL_REVISION = 'e8c3b32edf5434bc2275fc9bab85f82640a19130'
NUMBER_WORDS = dict(zip(('zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine',
                         'ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen'), map(str, range(16))))
ALIASES = {'center': 'centre', 'city center': 'centre', 'city centre': 'centre', 'center of town': 'centre',
           'downtown': 'centre', 'moderately': 'moderate', 'moderately priced': 'moderate',
           'inexpensive': 'cheap', 'any': ANY, "don't care": ANY, 'do not care': ANY, 'not mentioned': UNSET}
FORM = re.compile(r"[a-z0-9]+")
COPY_CUE = re.compile(r'\b(?:same|also|as well|both|as (?:the|my|our))\b', re.IGNORECASE)


@dataclass(frozen=True)
class Turn:
    number: int
    user: str
    system: str
    reference: tuple
    log: tuple
    explicit_copies: tuple


@dataclass(frozen=True)
class Dialogue:
    key: str
    turns: tuple


def normalize(text):
    clean = ' '.join(text.lower().split())
    return ALIASES.get(clean, NUMBER_WORDS.get(clean, clean))


def tokenize(text):
    return [normalize(word) for word in FORM.findall(text.lower())]


def read_schema(root):
    schema = {s['name']: {normalize(v) for v in s['possible_values']}
              for service in json.loads((root/'schema.json').read_bytes()) for s in service['slots']
              if s['is_categorical']}
    return tuple((UNSET, ANY, OUTSIDE, *sorted(set.union(*(schema[s] for s in group)))) for group in GROUPS)


def transcript_hash(dialogue):
    text = '\n'.join(turn['utterance'] for turn in dialogue['turns']).casefold()
    return sha256(text.encode()).digest()


def raw_split(root, split):
    partition = 'train' if split in ('reserve', 'fresh') else split
    count = 17 if partition == 'train' else 2
    files = sorted((root/partition).glob('dialogues_*.json'))
    if len(files) != count:
        raise ValueError(f'Expected {count} MultiWOZ shards for {split}, received {len(files)}')
    raw = [d for path in files for d in json.loads(path.read_bytes())]
    if len({d['dialogue_id'] for d in raw}) != len(raw):
        raise ValueError('Repeated MultiWOZ dialogue ID')
    if partition == 'train':
        raw = sorted(raw, key=lambda d: sha256(f"editclosure-mpnet-1:{d['dialogue_id']}".encode()).digest())
        if split == 'train':
            raw = raw[:TRAIN_LIMIT]
        else:
            unused = sorted(raw[TRAIN_LIMIT:], key=lambda d: sha256(f"editclosure-audit-1:{d['dialogue_id']}".encode()).digest())
            if split == 'reserve':
                raw = unused[:RESERVE_LIMIT]
            else:
                dev, _ = raw_split(root, 'dev')
                test, _ = raw_split(root, 'test')
                seen = {transcript_hash(d) for d in [*raw[:TRAIN_LIMIT], *unused[:RESERVE_LIMIT], *dev, *test]}
                raw = []
                for dialogue in unused[RESERVE_LIMIT:]:
                    digest = transcript_hash(dialogue)
                    if digest not in seen:
                        raw.append(dialogue)
                        seen.add(digest)
    return raw, files


def raw_text(raw):
    for d in raw:
        system = ''
        for t in d['turns']:
            if t['speaker'] == 'SYSTEM':
                system = t['utterance']
            else:
                yield d['dialogue_id'], int(t['turn_id']), t['utterance'], system


def annotations(raw, acts, vocabularies):
    pairs = [(i, j, slot) for i, group in enumerate(GROUPS) for j, slot in enumerate(group)]
    examples = []
    for d in raw:
        dialogue = d['dialogue_id']
        previous_system = ''
        turns = []
        for t in d['turns']:
            if t['speaker'] == 'SYSTEM':
                previous_system = t['utterance']
                continue
            ref = {slot: values for f in t['frames'] for slot, values in f['state']['slot_values'].items()}
            copies = {slot['slot']: slot['copy_from'] for f in t['frames'] for slot in f['slots'] if 'copy_from' in slot}
            targets, sources = [], []
            for group in GROUPS:
                sources.append(tuple(group.index(copies[s]) if copies.get(s) in group else -1 for s in group))
            user_actions = acts.get(dialogue, {}).get(t['turn_id'], {}).get('dialog_act', {})
            log_values = defaultdict(set)
            for name, entries in user_actions.items():
                service, _, kind = name.lower().partition('-')
                if kind == 'inform':
                    for field, value in entries:
                        log_values[service, field.lower()].add(normalize(value))
            fields = []
            for i, j, slot in pairs:
                vocabulary = vocabularies[i]
                values = {normalize(v) for v in ref.get(slot, [UNSET])}
                targets.append(tuple(sorted(vocabulary.index(v) if v in vocabulary else 2 for v in values)) or (0,))
                service, name = slot.split('-', 1)
                values = log_values[service, name.removeprefix('book')] | log_values[service, name]
                if len(values) == 1 and (value := next(iter(values))) in vocabulary[NORMAL:]:
                    fields.append((i, j, vocabulary.index(value)))
            turn = Turn(int(t['turn_id']), t['utterance'], previous_system, tuple(targets), tuple(fields), tuple(sources))
            turns.append(turn)
        if turns:
            examples.append(Dialogue(dialogue, tuple(turns)))
    return examples


def text_bundle(raw):
    texts, digest = [], sha256()
    for dialogue, turn, user, system in raw_text(raw):
        digest.update(json.dumps([dialogue, turn, user, system], ensure_ascii=False).encode())
        texts.append((user, system))
    return texts, digest.hexdigest()


def encode(root, model, cache, batch_size, splits):
    import torch
    from transformers import AutoModel, AutoTokenizer

    cache.mkdir(parents=True, exist_ok=True)
    if model.name != MODEL_REVISION:
        raise ValueError('Use the pinned all-mpnet-base-v2 snapshot')
    revision = sha(model/'model.safetensors')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    encoder = AutoModel.from_pretrained(model, local_files_only=True).eval()
    for split in splits:
        raw, _ = raw_split(root, split)
        texts, digest = text_bundle(raw)
        path = cache/f'{split}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as file:
                if str(file['text_sha']) != digest or str(file['weight_sha']) != revision or len(file['features']) != len(texts):
                    raise ValueError(f'Stale MPNet cache at {path}')
            continue
        order = sorted(range(len(texts)), key=lambda i: len(texts[i][0])+len(texts[i][1]))
        features = np.empty((len(texts), int(encoder.config.hidden_size)), dtype=np.float32)
        print(split, len(texts), 'causal user/system pairs', flush=True)
        with torch.inference_mode():
            for start in range(0, len(order), batch_size):
                ids = order[start:start+batch_size]
                batch = tokenizer([texts[i][0] for i in ids], [texts[i][1] for i in ids], padding=True,
                                  max_length=96, truncation=True, return_tensors='pt')
                states = encoder(**batch).last_hidden_state
                mask = batch.attention_mask[..., None]
                pooled = (states*mask).sum(dim=1)/mask.sum(dim=1)
                features[ids] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
                if start % (50*batch_size) == 0:
                    print(split, start+len(ids), '/', len(texts), flush=True)
        temporary = path.with_suffix('.tmp.npz')
        np.savez(temporary, features=features, text_sha=digest, weight_sha=revision)
        temporary.replace(path)


def text_matrix(texts, emb, vectorizer=None):
    documents = [' '.join([*(f'u_{w}' for w in tokenize(user)), *(f's_{w}' for w in tokenize(system))])
                 for user, system in texts]
    if vectorizer is None:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=40000, dtype=np.float32)
        lexical = vectorizer.fit_transform(documents)
    else:
        lexical = vectorizer.transform(documents)
    matrix = lexical if emb is None else sparse.hstack((lexical, sparse.csr_matrix(2.*emb)), format='csr')
    return matrix, vectorizer


def literal(user, value):
    if value == 'centre' and re.search(r'\b(?:center|centre|downtown)\b', user.lower()):
        return True
    return value in tokenize(user)


def action_labels(dialogues, vocabularies):
    labels = []
    for dialogue in dialogues:
        before = [(0,)*len(group) for group in GROUPS]
        for turn in dialogue.turns:
            row, offset = [], 0
            for i, group in enumerate(GROUPS):
                after = tuple(values[0] for values in turn.reference[offset:offset+len(group)])
                domain = vocabularies[i]
                for j in range(len(group)):
                    value = after[j]
                    if value == before[i][j]:
                        row.append(0)
                        continue
                    scope = (*after[:j], *before[i][j:])
                    named = turn.explicit_copies[i][j]
                    matches = [k for k, state in enumerate(scope) if k != j and state == value]
                    if value >= NORMAL and named in matches:
                        row.append(1+len(domain)+named)
                    elif value >= NORMAL and len(matches) == 1 and not literal(turn.user, domain[value]):
                        row.append(1+len(domain)+matches[0])
                    else:
                        row.append(1+value)
                before[i] = after
                offset += len(group)
            labels.append(row)
    return np.asarray(labels, dtype=np.int16)


def train_heads(matrix, targets):
    return [SGDClassifier(loss='log_loss', alpha=0.000035, max_iter=20, tol=None, average=True,
                          random_state=43).fit(matrix, y) for y in targets.T]


def predict_heads(heads, matrix, vocabularies, temperature=1.):
    from scipy.special import softmax

    out = []
    for (n, domain) in zip(map(len, GROUPS), vocabularies, strict=True):
        block, heads = heads[:n], heads[n:]
        values = []
        for head in block:
            prob = head.predict_proba(matrix)
            if temperature != 1.:
                prob = softmax(np.log(np.maximum(prob, 1e-15))/temperature, axis=1)
            dense = np.zeros((matrix.shape[0], 1+len(domain)+n), dtype=np.float64)
            dense[:, head.classes_] = prob
            values.append(dense)
        out.append(np.stack(values, axis=1))
    return out


def labels_report(targets, vocabularies):
    report, off = {}, 0
    for i, group in enumerate(GROUPS):
        for slot in group:
            stats = Counter(targets[:, off])
            report[slot] = {'keep': stats[0], 'copy': sum(v for k, v in stats.items() if k > len(vocabularies[i])),
                            'write': sum(v for k, v in stats.items() if 0 < k <= len(vocabularies[i]))}
            off += 1
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--split', nargs='+', choices=('train', 'dev', 'test', 'reserve', 'fresh'),
                        default=('train', 'dev', 'test'))
    args = parser.parse_args()
    encode(args.data, args.model, args.cache, args.batch_size, args.split)
