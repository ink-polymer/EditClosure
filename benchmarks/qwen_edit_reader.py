"""Learn characteristically formatted edit instructions from frozen Qwen3 features."""

from hashlib import sha256
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .raw_statebench_data import IGNORED, NAMES, NO_EDIT, SLOTS, VALUES
from .updaters import ADD, COPY, SET


ANCHORS = 12


def synthetic_examples():
    """Train on generated one-edit examples, with a disjoint edit-string dev set."""
    train = []
    dev = []
    for target, name in enumerate(NAMES):
        for kind in (SET, COPY, ADD):
            for arg in range(SLOTS if kind == COPY else VALUES):
                if kind == SET:
                    instruction = f'{name} <- {arg};'
                elif kind == COPY:
                    instruction = f'{name} <- {NAMES[arg]};'
                else:
                    instruction = f'{name} <- ({name} + {arg}) mod 100;'
                destination = dev if sha256(instruction.encode()).digest()[0] % 8 == 0 else train
                destination.append((instruction, (kind, target, arg)))
    for index in range(2400):
        destination = dev if index % 8 == 0 else train
        destination.append((f'// unrelated note {index}', NO_EDIT))
        if index < 400:
            name = NAMES[index % SLOTS]
            destination.append((f'// do not apply {name} <- {index % VALUES};', NO_EDIT))
    train.extend((sentence, NO_EDIT) for sentence in (
        'Track the current value of each variable after executing the assignments.',
        'Please report the final values of every variable.',
        'A comment does not change any variable.',
    ))
    dev.append(('Keep track of each register and return its value at the end.', NO_EDIT))
    if {text for text, _ in train} & {text for text, _ in dev}:
        raise RuntimeError('Synthetic reader train/dev overlap')
    return train, dev


class EditHeads(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(hidden_size * 2, 64), nn.GELU())
        self.hidden = nn.Sequential(nn.Linear(64 * (ANCHORS + 2), 256), nn.GELU(), nn.LayerNorm(256))
        self.outputs = nn.Linear(256, 4 + 2 * SLOTS + 20)

    def forward(self, features):
        features = self.project(features.float()).flatten(start_dim=1)
        return self.outputs(self.hidden(features)).split((4, SLOTS, SLOTS, 10, 10), dim=1)


@torch.no_grad()
def extract_features(core, frames):
    ids, mask = core.tokenize(frames)
    base = core.backbone
    emb = base.embed(ids)
    hidden, _ = base(emb, mask)
    width = hidden.shape[1]
    lengths = mask.sum(1)
    offset = width - lengths
    indices = offset[:, None] + torch.arange(ANCHORS, device=ids.device)
    valid = indices < width
    indices = indices.clamp_max(width - 1)
    batch = torch.arange(len(ids), device=ids.device)[:, None]
    combined = torch.cat((hidden, emb.float()), dim=-1)
    first = combined[batch, indices] * valid[:, :, None]
    last = combined[:, -1:]
    average = (combined * mask[:, :, None]).sum(1, keepdim=True) / lengths[:, None, None]
    return torch.cat((first, last, average), dim=1).half(), int(lengths.sum())


def pack_frames(core, frames, batch_size):
    blocks = []
    tokens = 0
    for start in range(0, len(frames), batch_size):
        features, count = extract_features(core, frames[start:start + batch_size])
        blocks.append(features)
        tokens += count
    return torch.cat(blocks), tokens


def decode_heads(logits):
    kind, target, source, tens, ones = (head.argmax(1) for head in logits)
    value = 10 * tens + ones
    target = torch.where(kind == IGNORED, 0, target)
    arg = torch.where(kind == COPY, source, torch.where(kind == IGNORED, 0, value))
    return torch.stack((kind, target, arg), dim=-1)


def read_loss(logits, target):
    kind, address, argument = target.T
    edits = kind != IGNORED
    copies = kind == COPY
    numeric = (kind == SET) | (kind == ADD)
    targets = (kind, address, argument.clamp_max(SLOTS - 1), argument // 10, argument % 10)
    masks = (torch.ones_like(edits), edits, copies, numeric, numeric)
    losses = [F.cross_entropy(head[mask], truth[mask]) for head, truth, mask in zip(logits, targets, masks)
              if bool(mask.any())]
    return torch.stack(losses).sum()


def fit_reader(core, seed=17, epochs=120, batch_size=192):
    torch.manual_seed(seed)
    train, dev = synthetic_examples()
    started = perf_counter()
    train_features, train_tokens = pack_frames(core, [x[0] for x in train], batch_size)
    dev_features, dev_tokens = pack_frames(core, [x[0] for x in dev], batch_size)
    torch.cuda.synchronize(core.device)
    feature_seconds = perf_counter() - started
    train_labels = torch.tensor([x[1] for x in train], device=core.device)
    dev_labels = torch.tensor([x[1] for x in dev], device=core.device)
    head = EditHeads(core.backbone.dim).to(core.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=2e-3)
    best = None
    history = []
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(train), device=core.device)
        for indices in order.split(batch_size):
            optimizer.zero_grad()
            loss = read_loss(head(train_features[indices]), train_labels[indices])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            good = sum(int((decode_heads(head(dev_features[i])) == dev_labels[i]).all(1).sum())
                       for i in torch.arange(len(dev), device=core.device).split(batch_size))
        if best is None or good > best[0]:
            best = good, epoch, {k: v.detach().clone() for k, v in head.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or good == len(dev):
            row = {'epoch': epoch, 'synthetic_dev_correct': good, 'synthetic_dev_total': len(dev)}
            history.append(row)
            print(row, flush=True)
        if good == len(dev):
            break
    head.load_state_dict(best[2])
    if best[0] / len(dev) < 0.99:
        print('Reader diagnostics: synthetic held-out edit accuracy below 99%', flush=True)
    torch.cuda.synchronize(core.device)
    return head.eval(), {'seed': seed, 'epochs': epoch, 'chosen_epoch': best[1],
                         'train_frames': len(train), 'synthetic_dev_frames': len(dev),
                         'synthetic_dev_correct': best[0], 'train_tokens': train_tokens,
                         'synthetic_dev_tokens': dev_tokens, 'feature_seconds': feature_seconds,
                         'head_train_seconds': perf_counter() - started, 'history': history}
