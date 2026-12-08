"""Reuse frozen encodings for identical full contexts in the fresh-reencode control."""

from collections import OrderedDict

import torch

from experiments.data import context_text


MAX_CONTEXTS = 1024


class ExactEncodingReuse:
    """An evaluation-only adapter for the original read-only node-state replay."""

    def __init__(self, core):
        if core.training or not core.node_state:
            raise ValueError('Encoding reuse requires a frozen node-state encoder')
        self.core = core
        self.contexts = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.peak_contexts = 0

    def __getattr__(self, name):
        return getattr(self.core, name)

    def encode(self, programs, inputs):
        if torch.is_grad_enabled() or self.core.training or len(programs) != 1 or len(inputs) != 1:
            raise ValueError('Encoding reuse requires one program in frozen inference mode')
        key = context_text(programs[0], inputs[0])
        if key in self.contexts:
            self.hits += 1
            self.contexts.move_to_end(key)
            return self.contexts[key]
        state = self.core.encode(programs, inputs)
        self.misses += 1
        self.contexts[key] = state
        if len(self.contexts) > MAX_CONTEXTS:
            self.contexts.popitem(last=False)
        self.peak_contexts = max(self.peak_contexts, len(self.contexts))
        return state
