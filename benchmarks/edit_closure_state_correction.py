"""Score whole resolved states after one read, with a monotone COPY-source guard."""

from dataclasses import dataclass
from functools import cached_property
from math import log1p

import numpy as np
from scipy.special import softmax

from .benchmark_edit_closure_copy_rank import RATE, QueryReplay
from .benchmark_edit_closure_replan import source_signature
from .benchmark_edit_closure_source_verifier import protects_literal
from .edit_closure_copy_rank import rank_after_read, witness_text
from .edit_closure_entity_belief import valid
from .edit_closure_lineage import materialized_lineage
from .edit_closure_multiwoz import actual_draw
from .edit_closure_noisy_dialogue import SEEDS
from .edit_closure_open_replan import materialize, opening
from .edit_closure_read_decision import ReadDecision
from .edit_closure_source_verifier import candidates, score_candidates, verified_choice


def preserves_sources(before, after):
    return all(old < 0 or new == old for old, new in zip(before, after, strict=True))


@dataclass(frozen=True)
class StateOptions:
    before: int
    alternatives: tuple
    matrix: np.ndarray

    def choose(self, weights, margin):
        if not self.alternatives:
            return self.before
        index = int(np.argmax(weights))
        return self.alternatives[index] if weights[index] > margin else self.before


class StateCorrection(ReadDecision):
    def __init__(self, frame, field, parser, old, decoder, support, section=False, local=False, fixed=False):
        super().__init__(frame, field, parser, old, decoder)
        if field not in frame.case.fields or field[1] >= frame.case.turn:
            raise ValueError('The purchased field must belong to the historical window')
        self.support = support
        self.section = section
        self.local = local
        self.fixed = fixed
        self.strong_names = {name for names, p in frame.case.priors.values()
                             for name, weight in zip(names, p, strict=True) if weight >= support}

    def response_class(self, response):
        return ('literal', response) if response in self.strong_names else self.canonical.get(response, ('paid', response))

    @cached_property
    def classes(self):
        groups = {}
        for value in self.read.names:
            key = self.response_class(value)
            groups.setdefault(key, []).append(value)
        return groups

    def original(self, response):
        frame, read, old, decoder = self.frame, self.read, self.old, self.decoder
        if decoder['gate'] is None:
            return rank_after_read(frame.rank, read, response, old['ranker'], old['blend'],
                                   local=self.local, fixed=self.fixed, source_penalty=decoder['source_penalty'])
        base, options = candidates(frame, read, response, old, local=self.local, fixed=self.fixed)
        if decoder.get('protect_route', False):
            options = [p for p in options if protects_literal(frame, read.key, response, p)]
        return verified_choice(base, options, decoder['model'], *decoder['gate'])

    def lineage(self, index, response):
        case = self.frame.case
        world = case.worlds[index]
        return world if self.fixed else materialized_lineage(world, case, self.read.key, response, self.support)

    def options(self, response):
        """Construct features using the visible prefix, one value and valid closed plans."""
        frame, read = self.frame, self.read
        before = self.original(response)
        if self.fixed:
            return StateOptions(before, (), np.empty((0, 0)))
        case = frame.case
        scores, _, allowed = score_candidates(frame, read, response, self.old, local=self.local)
        indices = tuple(map(int, np.flatnonzero(allowed)))
        answers = {i: materialize(case.worlds[i], read.key, response) for i in indices}
        initial = answers[before]
        prior = frame.rank.prior
        likelihood = read.emission[read.buckets.get(response, read.buckets[None])]
        belief = prior*likelihood
        belief /= belief.sum()
        weighted = softmax(scores)

        groups = {}
        for index in indices:
            groups.setdefault(answers[index], []).append(index)
        masses = {answer: (float(belief[ids].sum()), float(weighted[ids].sum())) for answer, ids in groups.items()}
        ordered = sorted(groups, key=lambda answer: (-max(masses[answer]), answer))
        # The hypothesis with the highest individual score can differ from the
        # best grouped state. Always include the pre-read and original states.
        representative = answers[max(indices, key=scores.__getitem__)]
        baseline_answer = case.worlds[frame.rank.start].answer
        shortlist = dict.fromkeys((*ordered[:9], representative, baseline_answer, initial))
        old_sources = source_signature(self.lineage(before, response))
        user, system = frame.history[-1][1:3]
        witness_cache = {}
        def evidence(value):
            if value not in witness_cache:
                mention, agent, pickup, dropoff = witness_text(user, system, value)
                past_user = max((1./(1.+case.turn-t) for t, u, _, _ in frame.history
                                 if value and ' '+value+' ' in u), default=0.)
                past_system = max((1./(1.+case.turn-t) for t, _, s, _ in frame.history
                                   if value and ' '+value+' ' in s), default=0.)
                witness_cache[value] = (mention, agent, pickup, dropoff, past_user, past_system)
            return witness_cache[value]

        def describe(answer, i, sources):
            slots = np.asarray([[v == target for v, target in zip(other, answer, strict=True)] for other in groups])
            posterior = slot_mass @ slots
            world = case.worlds[i]
            out = [*masses[answer], log1p(len(groups[answer])), scores[i], belief[i], weighted[i],
                   float(opening(world) == read.key), sum(k == read.key for k in world.plan),
                   sum(a != b for a, b in zip(answer, initial, strict=True)),
                   sum(a != b for a, b in zip(answer, baseline_answer, strict=True))]
            for slot, value in enumerate(answer):
                out.extend((bool(value), value == response, value == initial[slot], value == baseline_answer[slot],
                            *posterior[:, slot], *evidence(value)))
            out.extend((*[s >= 0 for s in sources], *[s == read.key[0] for s in sources],
                        bool(answer[3] and answer[3] == answer[4])))
            return np.asarray(out, dtype=float)

        slot_mass = np.asarray(list(masses.values())).T
        options, rows = [], []
        base = describe(initial, before, old_sources)
        context = [float(self.section), *(read.key[0] == i for i in range(3)),
                   1./(1.+case.turn-read.key[1]), log1p(case.turn), *evidence(response),
                   response in frame.rank.allowed_names[read.key], response in read.buckets,
                   read.buckets.get(response, read.buckets[None]) == read.buckets[None], log1p(len(groups))]
        for answer in shortlist:
            if answer == initial or answer not in groups:
                continue
            sorted_members = sorted(groups[answer], key=lambda i: -scores[i])
            for index in sorted_members:
                corrected = source_signature(self.lineage(index, response))
                if preserves_sources(old_sources, corrected):
                    options.append(index)
                    candidate = describe(answer, index, corrected)
                    rows.append(np.r_[base, candidate-base, context])
                    break
        return StateOptions(before, tuple(options), np.asarray(rows))

    def replay_correction(self, calibrator, margin):
        frame, read = self.frame, self.read
        case = frame.case
        paid = case.hidden[read.key]
        clean = read.names.index(paid) if paid in read.names else len(read.names)
        decisions, outcomes, clean_record = {}, [], None
        before = source_signature(case.worlds[frame.rank.start])
        for index, value in enumerate((*read.names, paid)):
            key = self.response_class(value)
            if key not in decisions:
                options = self.options(value)
                gain = calibrator.predict(options.matrix) if options.alternatives else ()
                decisions[key] = options.before, options.choose(gain, margin)
            previous, chosen = decisions[key]
            final = self.lineage(chosen, value)
            sources = source_signature(final)
            if not preserves_sources(source_signature(self.lineage(previous, value)), sources):
                raise ValueError('A response changed a supported COPY source')
            answer = materialize(final, read.key, value)
            exact = valid(answer, case.reference)
            labeled = sum(s >= 0 and s == g for s, g in zip(sources, case.sources, strict=True))
            repaired = sum(s >= 0 and s == g and b != g for s, b, g in zip(sources, before, case.sources, strict=True))
            outcomes.append((exact, labeled, repaired, bool(exact and repaired), sources != before))
            if index == clean:
                clean_record = {'field': read.key, 'paid_value': value, 'plan': final.plan, 'answer': answer,
                                'sources': sources, 'correct': bool(exact),
                                'grounded_paid_name': opening(case.worlds[chosen]) == read.key,
                                'old_answer': materialize(case.worlds[previous], read.key, value),
                                'old_sources': source_signature(self.lineage(previous, value))}
        matrix = np.asarray(outcomes)
        sampled = [actual_draw(case.dialogue, read.key, clean, len(read.names), RATE, seed) for seed in SEEDS]
        totals = (1.-RATE)*matrix[clean] + RATE*matrix[:-1].mean(axis=0)
        return QueryReplay(*totals.tolist(), matrix[sampled, 0].astype(int).tolist(), clean_record)
