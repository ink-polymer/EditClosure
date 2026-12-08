"""Decision-aware scoring of complete states under a one-field observation."""

from collections import defaultdict

import numpy as np
from scipy.special import softmax

from .benchmark_edit_closure_copy_rank import RATE, QueryReplay
from .benchmark_edit_closure_replan import source_signature
from .benchmark_edit_closure_source_verifier import names_compatible, protects_literal, response_key
from .edit_closure_copy_rank import rank_after_read, read_view
from .edit_closure_entity_belief import valid
from .edit_closure_lineage import materialized_lineage
from .edit_closure_multiwoz import actual_draw
from .edit_closure_noisy_dialogue import SEEDS
from .edit_closure_open_replan import materialize, opening
from .edit_closure_source_verifier import candidates, score_candidates, verified_choice


def aggregate_states(weights, outputs, eligible):
    """Sum mass for observationally equivalent, feasible complete states."""
    groups = defaultdict(float)
    for i in np.flatnonzero(eligible):
        groups[outputs[i]] += weights[i]
    return groups


class ReadDecision:
    def __init__(self, frame, field, parser, old, decoder):
        self.frame = frame
        self.read = read_view(frame.rank, field, RATE, parser['trust'])
        self.old = old
        self.decoder = decoder
        self.names = {v for w in frame.case.worlds for v in w.answer if isinstance(v, str)}
        self.canonical = {value: response_key(frame, self.read, value, self.names) for value in self.read.names}
        if decoder['gate'] is not None and decoder.get('protect_route', False):
            literals = [v for v in frame.case.worlds[frame.rank.start].plan[3:] if isinstance(v, str) and v]
            for value, key in self.canonical.items():
                self.canonical[value] = (*key, *(names_compatible(literal, value) for literal in literals))

    def choices(self, response, local=False, fixed=False):
        frame, read, old, decoder = self.frame, self.read, self.old, self.decoder
        scores, _, allowed = score_candidates(frame, read, response, old, local, fixed)
        if decoder['gate'] is None:
            original = rank_after_read(frame.rank, read, response, old['ranker'], old['blend'], local=local, fixed=fixed,
                                       source_penalty=decoder['source_penalty'])
            recovering = original
        else:
            base, options = candidates(frame, read, response, old, local=local, fixed=fixed)
            recovering = verified_choice(base, options, decoder['model'], *decoder['gate'])
            protected = [p for p in options if protects_literal(frame, read.key, response, p)]
            original = verified_choice(base, protected if decoder.get('protect_route') else options,
                                       decoder['model'], *decoder['gate'])
        indices = np.flatnonzero(allowed)
        worlds = frame.case.worlds
        outputs = {i: materialize(worlds[i], read.key, response) for i in indices}
        probability = softmax(scores)
        mass = aggregate_states(probability, outputs, allowed)
        best = max(mass, key=mass.__getitem__)
        representative = max((i for i in indices if outputs[i] == best), key=scores.__getitem__)
        gap = mass[best]-mass[outputs[original]]
        return (original, recovering, representative), (mass[outputs[original]], mass[outputs[recovering]], mass[best], gap)

    def inspect(self):
        """Forecast each decoder's chosen state over public response classes."""
        groups = {}
        names, weights = self.frame.case.priors[self.read.key]
        for name, weight in zip(names, weights, strict=True):
            key = self.canonical[name]
            old_name, amount, count = groups.get(key, (name, 0., 0))
            groups[key] = old_name, amount + float(weight), count + 1
        mass = self.read.emission @ self.frame.rank.prior
        normalized = defaultdict(float)
        for key, (_, weight, count) in groups.items():
            normalized[key[0]] += .75*weight + .25*count/len(names)
        values = np.zeros(4)
        for key, (name, weight, count) in groups.items():
            _, forecast = self.choices(name)
            chance = mass[key[0]]*(.75*weight + .25*count/len(names))/normalized[key[0]]
            values += chance*np.asarray(forecast)
        # This hypothetical observed name must not alias an absent or known slot.
        unknown = '\x00unseen historical name'
        while unknown in self.names or unknown in self.read.buckets:
            unknown += '\x00'
        _, forecast = self.choices(unknown)
        values += mass[-1]*np.asarray(forecast)
        return values

    def replay(self, mode, support, local=False, fixed=False):
        frame, read = self.frame, self.read
        case, worlds = frame.case, frame.case.worlds
        reference = np.asarray(case.sources)
        has_source = reference >= 0
        before = source_signature(worlds[frame.rank.start])
        wrong = has_source & (before != reference)
        paid = case.hidden[read.key]
        values = (*read.names, paid)
        clean = read.names.index(paid) if paid in read.names else len(read.names)
        decisions = {}
        scores = []
        clean_record = None
        for index, value in enumerate(values):
            key = self.canonical.get(value, ('paid', value))
            if key not in decisions:
                choices, forecasts = self.choices(value, local, fixed)
                if mode == 'recover':
                    chosen = choices[1]
                elif mode == 'mass' and forecasts[-1] >= .04:
                    chosen = choices[2]
                else:
                    chosen = choices[0]
                decisions[key] = chosen
            initial = worlds[decisions[key]]
            answer = materialize(initial, read.key, value)
            world = initial if fixed else materialized_lineage(initial, case, read.key, value, support)
            sources = source_signature(world)
            correct = has_source & (sources == reference)
            repaired = int((correct & wrong).sum())
            exact = valid(answer, case.reference)
            scores.append((exact, int(correct.sum()), repaired, bool(exact and repaired), bool(sources != before)))
            if index == clean:
                clean_record = {'field': read.key, 'paid_value': value, 'plan': world.plan, 'answer': answer,
                                'sources': sources, 'correct': bool(exact), 'grounded_paid_name': opening(initial) == read.key}
        matrix = np.asarray(scores)
        sampled = [actual_draw(case.dialogue, read.key, clean, len(read.names), RATE, seed) for seed in SEEDS]
        totals = (1.-RATE)*matrix[clean] + RATE*matrix[:-1].mean(axis=0)
        return QueryReplay(*totals.tolist(), matrix[sampled, 0].astype(int).tolist(), clean_record)
