"""One-edit learners on a common, fixed-size table of signed binary codes."""

from fractions import Fraction
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F


SET, COPY, ADD = range(3)


def encode(values, bits):
    shifts = torch.arange(bits, device=values.device)
    return ((values.unsqueeze(-1) >> shifts) & 1).float().mul(2).sub(1)


def decode(state):
    weights = 1 << torch.arange(state.shape[-1], device=state.device)
    return ((state >= 0) * weights).sum(-1)


def sign_code(state):
    return torch.where(state >= 0, 1., -1.)


def fit_finite_gate(inputs, targets, seed):
    """Fit a small MLP and check every configuration of its finite input domain."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(inputs.shape[1], 32), nn.ReLU(), nn.Linear(32, targets.shape[1]))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    for step in range(1, 801):
        optimizer.zero_grad()
        F.mse_loss(model(inputs), targets).backward()
        optimizer.step()
        if step % 20 == 0:
            with torch.no_grad():
                error = float((model(inputs) - targets).abs().max())
            if error < 0.05:
                exact = rational_gate_error(model, inputs, targets)
                if exact < Fraction(1, 20):
                    return model.eval(), {'steps': step, 'examples': len(inputs), 'float32_max_error': error,
                                          'max_error_exact': str(exact), 'max_error': float(exact),
                                          'weights': {name: value.tolist() for name, value in model.state_dict().items()},
                                          'parameters': sum(p.numel() for p in model.parameters())}
    raise RuntimeError(f'Finite gate did not meet its error target (maximum error {error})')


def rational_gate_error(model, inputs, targets):
    first, _, last = model
    w1 = [[Fraction(w) for w in row] for row in first.weight.tolist()]
    b1 = list(map(Fraction, first.bias.tolist()))
    w2 = [[Fraction(w) for w in row] for row in last.weight.tolist()]
    b2 = list(map(Fraction, last.bias.tolist()))
    worst = Fraction(0)
    for sample, expected in zip(inputs.tolist(), targets.tolist()):
        x = list(map(Fraction, sample))
        hidden = [max(Fraction(0), bias + sum(a * b for a, b in zip(row, x))) for row, bias in zip(w1, b1)]
        for weights, bias, label in zip(w2, b2, expected):
            actual = bias + sum(a * b for a, b in zip(weights, hidden))
            worst = max(worst, abs(actual - Fraction(label)))
    return worst


def cube(width):
    return torch.tensor(list(product((-1., 1.), repeat=width)))


def select_operands(state, edits):
    kind, target, arg = edits.T
    batch = torch.arange(len(state), device=state.device)
    old = state[batch, target]
    source = state[batch, torch.where(kind == COPY, arg, 0)]
    operand = torch.where((kind == COPY)[:, None], source, encode(arg, state.shape[-1]))
    return kind, target, old, operand


class LocalWriter(nn.Module):
    """Local ReLU writes with prescribed addressing and optional state projection."""

    def __init__(self, writer, adder, modulus, project):
        super().__init__()
        self.writer = writer
        self.adder = adder
        self.modulus = modulus
        self.project = project

    def add_bits(self, left, right):
        carry = -torch.ones_like(left[:, 0])
        sums = []
        for a, b in zip(left.unbind(-1), right.unbind(-1)):
            scores = self.adder(torch.stack((a, b, carry), dim=-1))
            digit, carry = sign_code(scores).unbind(-1)
            sums.append(digit)
        return torch.stack(sums, dim=-1), carry

    def add_modulo(self, old, operand):
        width = old.shape[-1]
        leading_zero = -torch.ones_like(old[:, :1])
        digits, _ = self.add_bits(torch.cat((old, leading_zero), -1), torch.cat((operand, leading_zero), -1))
        complement = (1 << (width + 1)) - self.modulus
        minus_modulus = encode(torch.full((len(old),), complement, device=old.device), width + 1)
        reduced, carry = self.add_bits(digits, minus_modulus)
        return torch.where((carry > 0)[:, None], reduced[:, :width], digits[:, :width])

    def forward(self, state, edits):
        kind, target, old, operand = select_operands(state, edits)
        copy_tag = (kind[:, None] == COPY).expand_as(old).float().mul(2).sub(1)
        values = self.writer(torch.stack((old, operand, copy_tag), -1)).squeeze(-1)
        arithmetic = kind == ADD
        if arithmetic.any():
            values[arithmetic] = self.add_modulo(old[arithmetic], operand[arithmetic])
        result = state.clone()
        result[torch.arange(len(state), device=state.device), target] = sign_code(values) if self.project else values
        return result


def fit_local_writers(seed, modulus):
    domain = cube(3)
    writer, writer_metrics = fit_finite_gate(domain, domain[:, 1:2], seed)
    count = (domain > 0).sum(-1)
    outputs = torch.stack((count % 2, count // 2), -1).float().mul(2).sub(1)
    adder, adder_metrics = fit_finite_gate(domain, outputs, seed + 1)
    return (LocalWriter(writer, adder, modulus, False).eval(), LocalWriter(writer, adder, modulus, True).eval(),
            {'writer': writer_metrics, 'full_adder': adder_metrics})


class GatedDeltaRule(nn.Module):
    """A single matrix-state gated delta recurrence (Yang et al., Eq. 10)."""

    def __init__(self, slots, bits, routed):
        super().__init__()
        self.slots = slots
        self.bits = bits
        self.routed = routed
        feature_count = 3 + 2 * slots + bits + (2 * bits if routed else 0)
        self.features = nn.Sequential(nn.Linear(feature_count, 64), nn.SiLU())
        self.key = nn.Linear(64, slots)
        self.value = nn.Linear(64, bits)
        self.gates = nn.Linear(64, 2)
        for layer in (self.key, self.value, self.gates):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        with torch.no_grad():
            self.gates.bias.copy_(torch.tensor([5., 4.]))

    def forward(self, state, edits):
        kind, target, old, operand = select_operands(state, edits)
        _, _, argument = edits.T
        address = F.one_hot(target, self.slots).float()
        source_index = F.one_hot(torch.where(kind == COPY, argument, 0), self.slots)
        source_index = source_index * (kind == COPY)[:, None]
        explicit_value = encode(argument, self.bits) * (kind != COPY)[:, None]
        features = [F.one_hot(kind, 3), address, source_index, explicit_value]
        if self.routed:
            features.extend((old, operand))
        h = self.features(torch.cat(features, dim=-1))
        key = F.normalize(address + self.key(h), dim=-1)
        value = self.value(h)
        existing_value = operand if self.routed else explicit_value
        value = value + existing_value * (kind != ADD)[:, None]
        decay, rate = self.gates(h).sigmoid().unbind(-1)
        decayed = state * decay[:, None, None]
        recalled = torch.einsum('bs,bsw->bw', key, decayed)
        return decayed + rate[:, None, None] * key[:, :, None] * (value - recalled)[:, None, :]


def sample_transitions(rng, batch, slots, modulus, bits):
    values = torch.randint(modulus, (batch, slots), generator=rng)
    kind = torch.randint(3, (batch,), generator=rng)
    target = torch.randint(slots, (batch,), generator=rng)
    arg = torch.randint(modulus, (batch,), generator=rng)
    arg = torch.where(kind == COPY, torch.randint(slots, (batch,), generator=rng), arg)
    row = torch.arange(batch)
    oracle = values.clone()
    after = torch.where(kind == COPY, values[row, arg.clamp(max=slots-1)], arg)
    oracle[row, target] = torch.where(kind == ADD, (values[row, target] + arg) % modulus, after)
    return encode(values, bits), torch.stack((kind, target, arg), -1), encode(oracle, bits)


def fit_gated_delta(seed, slots, modulus, bits, routed, steps):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    model = GatedDeltaRule(slots, bits, routed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for _ in range(steps):
        before, edit, after = sample_transitions(rng, 128, slots, modulus, bits)
        optimizer.zero_grad()
        F.mse_loss(model(before, edit), after).backward()
        optimizer.step()
    validation = torch.Generator().manual_seed(112358)
    before, edit, after = sample_transitions(validation, 2048, slots, modulus, bits)
    with torch.no_grad():
        predicted = model(before, edit)
        exact = (decode(predicted) == decode(after)).all(-1)
    return model.eval(), {'steps': steps, 'examples': steps * 128,
                          'params': sum(p.numel() for p in model.parameters()),
                          'independent_one_step_exact': {name: float(exact[edit[:, 0] == tag].float().mean())
                                                         for name, tag in (('set', SET), ('copy', COPY), ('add', ADD))}}
