"""Recombine witnessed slot bindings without changing the purchased field."""

from collections import defaultdict
from dataclasses import dataclass
from math import log

import numpy as np
from scipy.special import softmax

from .benchmark_edit_closure_replan import source_signature
from .edit_closure_copy_rank import witness_text
from .edit_closure_entity_belief import World
from .edit_closure_lineage import materialized_lineage
from .edit_closure_open_replan import materialize
from .edit_closure_source_verifier import score_candidates
from .edit_closure_state_correction import preserves_sources


@dataclass(frozen=True)
class Proposal:
    score: float
    plan: tuple
    answer: tuple
    assignments: tuple

    def append(self, atom, value, weight):
        assignments = dict(self.assignments)
        if isinstance(atom, tuple):
            if assignments.setdefault(atom, value) != value:
                return None
        elif (atom or '') != value:
            raise ValueError('Literal plan and materialized value disagree')
        return Proposal(self.score+weight, (*self.plan, atom), (*self.answer, value), tuple(sorted(assignments.items())))


EMPTY = Proposal(0., (), (), ())


def slot_donors(decision, response):
    frame, read = decision.frame, decision.read
    scores, _, allowed = score_candidates(frame, read, response, decision.old)
    usable = np.flatnonzero(allowed)
    probabilities = softmax(scores[usable])
    donors = [defaultdict(float) for _ in range(5)]
    answers = set()
    for index, probability in zip(usable, probabilities, strict=True):
        world = frame.case.worlds[index]
        answer = materialize(world, read.key, response)
        answers.add(answer)
        for opts, atom, value in zip(donors, world.plan, answer, strict=True):
            opts[atom, value] += float(probability)
    return donors, answers


def can_assemble(donors, labels):
    """Check gold reachability for diagnostics only, with shared-field consistency."""
    choices = [tuple((atom, value) for atom, value in opts if value in label)
               for opts, label in zip(donors, labels, strict=True)]
    if not all(choices):
        return False, False
    choices.sort(key=len)

    def extend(i, plan):
        if i == len(choices):
            return True
        for atom, value in choices[i]:
            candidate = plan.append(atom, value, 0.)
            if candidate is not None and extend(i+1, candidate):
                return True
        return False

    return True, extend(0, EMPTY)


def propose(donors, anchor, beam_size=48, per_slot=8, change_cost=.3):
    """Find public candidates by bounded search over observable slot marginals."""
    beam = [EMPTY]
    old_score = 0.
    for opts, before, old_value in zip(donors, anchor.plan, anchor.answer, strict=True):
        values = defaultdict(float)
        for (_, value), p in opts.items():
            values[value] += p
        options = sorted(opts.items(), key=lambda item: -item[1])[:per_slot]
        original = (before, old_value)
        if not any(binding == original for binding, _ in options):
            options.append((original, opts.get(original, 1e-12)))
        old_score += log(max(values[old_value], 1e-12))
        extended = []
        for prefix in beam:
            for (atom, value), _ in options:
                weight = log(max(values[value], 1e-12))-change_cost*int(value != old_value)
                candidate = prefix.append(atom, value, weight)
                if candidate is not None:
                    extended.append(candidate)
        beam = sorted(extended, key=lambda p: -p.score)[:beam_size]
    return beam, old_score


def anchored(decision, value, fitted):
    options = decision.options(value)
    scores = fitted['learner'].predict(options.matrix) if options.alternatives else ()
    index = options.choose(scores, fitted['selection']['margin'])
    world = decision.lineage(index, value)
    answer = materialize(world, decision.read.key, value)
    assignments = {atom: name for atom, name in zip(world.plan, answer, strict=True) if isinstance(atom, tuple)}
    return World(answer, tuple(sorted(assignments.items())), world.plan, world.proposal_mass)


def safe_proposals(decision, value, anchor, donors, beam_size=48):
    beam, baseline = propose(donors, anchor, beam_size)
    existing = source_signature(anchor)
    unique = set()
    for p in beam:
        if p.answer == anchor.answer or p.answer in unique:
            continue
        world = World(p.answer, p.assignments, p.plan, 1.)
        world = materialized_lineage(world, decision.frame.case, decision.read.key, value, decision.support)
        if not preserves_sources(existing, source_signature(world)):
            continue
        if materialize(world) != p.answer:
            raise ValueError('Recombination must yield one closed, consistent state')
        unique.add(p.answer)
        yield p.score-baseline, world


def paid_proposal(decision, value, anchor):
    """Consider directly grounding a venue and its existing COPY consumers."""
    if not value:
        return None
    key = decision.read.key
    domain = key[0]
    previous_field = anchor.plan[domain]
    proposal = EMPTY
    for slot, (atom, old_value) in enumerate(zip(anchor.plan, anchor.answer, strict=True)):
        shares_venue = isinstance(previous_field, tuple) and atom == previous_field
        if slot == domain or atom == key or shares_venue:
            atom, old_value = key, value
        proposal = proposal.append(atom, old_value, 0.)
    if proposal.answer == anchor.answer:
        return None
    world = World(proposal.answer, proposal.assignments, proposal.plan, 1.)
    world = materialized_lineage(world, decision.frame.case, key, value, decision.support)
    return world if preserves_sources(source_signature(anchor), source_signature(world)) else None


def paid_gates(decision, value, anchor):
    field = decision.read.key
    latest = decision.frame.rank.turn.log_keys[field[0]][0] == field
    _, user, system, _ = decision.frame.history[-1]
    mentioned, shown, _, _ = witness_text(user, system, value)
    observed = mentioned or shown
    active = bool(anchor.answer[field[0]])
    repeated = sum(any(witness_text(u, s, value)[:2]) for _, u, s, _ in decision.frame.history) >= 2
    return latest and observed and active, latest and observed, latest and observed and repeated
