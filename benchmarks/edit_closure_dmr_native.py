"""Causal data adapter and frozen text features for native DMR COPY links."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from experiments.io import sha
from . import edit_closure_mpnet_snapshot as snapshot
from .audit_dmr_fastfood_copy_sources import ADDRESS, NODE, parts


TOKEN = re.compile(r'[a-z0-9]+')


def words(text):
    return ' '.join(TOKEN.findall(text.casefold()))


def contains(text, value):
    return bool(value and f' {value} ' in f' {text} ')


@dataclass(frozen=True)
class Field:
    turn: int
    node: str
    kind: str
    role: str
    speaker: str

    @property
    def description(self):
        return f'{self.kind} {self.role}'


@dataclass(frozen=True)
class Query:
    turn: int
    group: int
    role: str
    index: int
    size: int


@dataclass(frozen=True)
class Case:
    dialogue: str
    turn: int
    text: str
    fields: tuple
    queries: tuple


def graph_fields(graph, role='root'):
    if isinstance(graph, dict):
        for key, value in graph.items():
            if key.startswith(':'):
                if key != ':refer':
                    yield from graph_fields(value, key)
            else:
                yield from graph_fields(key, role)
                yield from graph_fields(value, role)
        return
    if isinstance(graph, str) and (m := NODE.fullmatch(graph)) and ' || ' in m[2]:
        lexical, kind = m[2].rsplit(' || ', 1)
        if clean := words(lexical):
            yield m[1], kind.casefold(), role, clean


def reference_groups(graph, role='root'):
    if not isinstance(graph, dict):
        return
    for key, value in graph.items():
        if key.startswith(':'):
            if key != ':refer':
                yield from reference_groups(value, key)
        elif isinstance(value, dict):
            if key.endswith(' / reference') and ':refer' in value:
                yield role, tuple((int(m[1]), m[2]) for token in parts(value[':refer'])
                                  if (m := ADDRESS.fullmatch(token)))
            yield from reference_groups(value, role)


def examples(dialogues):
    for dialogue in dialogues:
        fields, values, index = [], [], {}
        for row in dialogue['turns']:
            turn = int(row['turnNumber'])
            graph = row.get('annotation')
            groups = tuple(reference_groups(graph))
            if groups and len(fields) >= 2 and all(fields[i].turn < turn for i in range(len(fields))):
                linked = [(group, role, i, len(addresses), a) for group, (role, addresses) in enumerate(groups)
                          for i, a in enumerate(addresses)]
                if linked and all(a in index for *_, a in linked):
                    case = Case(dialogue['conversationId'], turn, row['content'], tuple(fields),
                                tuple(Query(turn, g, role, i, n) for g, role, i, n, _ in linked))
                    yield case, tuple(values), tuple(index[a] for *_, a in linked)
            for node, kind, role, lexical in graph_fields(graph):
                address = turn, node
                if address in index:
                    continue
                index[address] = len(fields)
                fields.append(Field(turn, node, kind, role, row['authorRole']))
                values.append(lexical)


def load(path):
    data = json.loads(path.read_bytes())
    if len({d['conversationId'] for d in data}) != len(data):
        raise ValueError(f'Repeated DMR dialogue ID in {path.name}')
    return data


def transcript(dialogue):
    return sha256('\n'.join(words(row['content']) for row in dialogue['turns']).encode()).hexdigest()


def public_texts(dialogues):
    texts = set()
    for dialogue in dialogues:
        for turn in dialogue['turns']:
            graph = turn.get('annotation')
            if any(reference_groups(graph)):
                texts.add((turn['content'], ''))
            texts.update((Field(0, '', kind, role, '').description, '')
                         for _, kind, role, _ in graph_fields(graph))
    return texts


def features(cache, training, holdout, weights, batch_size=80):
    import torch
    from transformers import AutoModel, AutoTokenizer

    texts = sorted(public_texts(training) | public_texts(holdout), key=lambda t: (len(t[0]), t))
    digest = sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
    with snapshot.verified_snapshot(weights) as model:
        if cache.exists():
            with np.load(cache, allow_pickle=False) as file:
                if file['text_digest'].item() != digest or file['mpnet'].item() != sha(model/'model.safetensors'):
                    raise ValueError('The frozen MPNet feature cache describes different data')
                return dict(zip(texts, file['embeddings'], strict=True))
        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
        encoder = AutoModel.from_pretrained(model, local_files_only=True).eval()
        torch.set_num_threads(min(6, torch.get_num_threads()))
        matrix = np.empty((len(texts), encoder.config.hidden_size), dtype=np.float32)
        print(f'Encoding {len(texts)} public utterances and field descriptions', flush=True)
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                rows = texts[start:start+batch_size]
                batch = tokenizer([x[0] for x in rows], [x[1] for x in rows], padding=True,
                                  max_length=96, truncation=True, return_tensors='pt')
                states = encoder(**batch).last_hidden_state
                mask = batch.attention_mask[..., None]
                pooled = (states*mask).sum(dim=1)/mask.sum(dim=1)
                matrix[start:start+len(rows)] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
                if start % (10*batch_size) == 0:
                    print(f'Encoded {start+len(rows)}/{len(texts)}', flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix('.tmp.npz')
        np.savez(temporary, embeddings=matrix, text_digest=digest, mpnet=sha(model/'model.safetensors'))
        temporary.replace(cache)
    return dict(zip(texts, matrix, strict=True))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    for name in ('train', 'dev', 'weights', 'cache'):
        cli.add_argument('--'+name, type=Path, required=True)
    args = cli.parse_args()
    features(args.cache, load(args.train), load(args.dev), args.weights)
