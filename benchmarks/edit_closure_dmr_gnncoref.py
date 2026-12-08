"""GNNCoref on the public, value-masked DMR candidate graph."""

from dataclasses import dataclass
from math import log1p

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HIDDEN = 100
LAYERS = 3
DROPOUT = .2
MAX_LAG = 32
RELATIONS = 2+2*MAX_LAG


def vocabulary(cases):
    cases = tuple(cases)
    kinds = sorted({field.kind for case in cases for field in case.fields})
    roles = sorted({x.role for case in cases for x in (*case.fields, *case.queries)})
    speakers = sorted({field.speaker for case in cases for field in case.fields})
    return {name: {value: i for i, value in enumerate(items, start=3)}
            for name, items in zip(('kind', 'role', 'speaker'), (kinds, roles, speakers), strict=True)}


@dataclass
class Graph:
    text: np.ndarray
    tags: list
    position: list
    edges: list
    candidates: int
    queries: int


def graph(case, embeddings, vocab):
    """Use only the fields/queries supplied to the original source head."""
    # The input graph shares literal addresses and reference placeholders, with
    # turn hubs derived from public turn IDs. No lexical history or gold edges.
    fields, queries = len(case.fields), len(case.queries)
    turns = sorted({case.turn, *(f.turn for f in case.fields)})
    hubs = {t: fields+queries+i for i, t in enumerate(turns)}
    latest = max(f.turn for f in case.fields)
    texts = [embeddings[f.description, ''] for f in case.fields]
    texts += [embeddings[case.text, '']]*queries
    texts += [np.zeros_like(texts[0])]*len(turns)
    tags, positions, edges = [], [], []
    for i, field in enumerate(case.fields):
        age = case.turn-field.turn
        if age <= 0:
            raise ValueError('GNN candidates must be earlier public fields')
        tags.append((vocab['kind'].get(field.kind, 0), vocab['role'].get(field.role, 0),
                     vocab['speaker'].get(field.speaker, 0)))
        positions.append((log1p(age), 1/age, float(field.turn == latest), 0., 0.))
        edges.extend(((i, hubs[field.turn], 0), (hubs[field.turn], i, 1)))
    for i, q in enumerate(case.queries, start=fields):
        tags.append((1, vocab['role'].get(q.role, 0), 1))
        positions.append((0., 0., 0., float(q.index), float(q.size)))
        edges.extend(((i, hubs[case.turn], 0), (hubs[case.turn], i, 1)))
    for i, turn in enumerate(turns):
        tags.append((2, 2, 2))
        positions.append((log1p(case.turn-turn), 0., 0., 0., 0.))
        for previous in turns[:i]:
            lag = min(MAX_LAG, turn-previous)-1
            edges.extend(((hubs[turn], hubs[previous], 2+lag),
                          (hubs[previous], hubs[turn], 2+MAX_LAG+lag)))
    return Graph(np.asarray(texts, dtype=np.float32), tags, positions, edges, fields, queries)


def batch(graphs):
    tags, positions, src, dst, rel, query, field = [], [], [], [], [], [], []
    offset = 0
    for g in graphs:
        for a, b, edge in g.edges:
            src.append(a+offset)
            dst.append(b+offset)
            rel.append(edge)
        for r in range(g.queries):
            query.extend([offset+g.candidates+r]*g.candidates)
            field.extend(range(offset, offset+g.candidates))
        tags.extend(g.tags)
        positions.extend(g.position)
        offset += len(g.tags)
    return (torch.from_numpy(np.concatenate([g.text for g in graphs])), torch.tensor(tags),
            torch.tensor(positions, dtype=torch.float32), torch.tensor(src), torch.tensor(dst),
            torch.tensor(rel), torch.tensor(query), torch.tensor(field))


class RelationalLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(RELATIONS, HIDDEN, HIDDEN))
        nn.init.uniform_(self.weight, -.05, .05)
        self.bias = nn.Parameter(torch.zeros(HIDDEN))

    def forward(self, nodes, src, dst, rel):
        messages = torch.bmm(nodes[src].unsqueeze(1), self.weight[rel]).squeeze(1)
        aggregate = torch.zeros_like(nodes).index_add_(0, dst, messages)
        return F.dropout(F.leaky_relu(aggregate+self.bias), p=DROPOUT, training=self.training)


class GNNCoref(nn.Module):
    """Three relational convolutions and the released pair classifier form."""

    def __init__(self, vocab, width):
        super().__init__()
        self.text = nn.Linear(width, HIDDEN, bias=False)
        self.tags = nn.ModuleList(nn.Embedding(len(vocab[k])+3, HIDDEN) for k in ('kind', 'role', 'speaker'))
        self.position = nn.Linear(5, HIDDEN, bias=False)
        self.layers = nn.ModuleList(RelationalLayer() for _ in range(LAYERS))
        self.pair_classifier = nn.Linear(2*HIDDEN, 1)

    def forward(self, data):
        texts, tags, position, src, dst, rel, query, field = data
        nodes = self.text(texts)+self.position(position)
        nodes = nodes+sum(emb(tags[:, i]) for i, emb in enumerate(self.tags))
        for layer in self.layers:
            nodes = layer(nodes, src, dst, rel)
        return self.pair_classifier(torch.cat((nodes[query], nodes[field]), dim=-1))[:, 0]
