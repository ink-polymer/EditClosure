"""Estimate source evidence from the report channel before changing a binding."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax

from . import edit_closure_frames_binding as binding
from . import edit_closure_frames_confidence as old
from . import edit_closure_frames_model as models
from . import edit_closure_frames_native as native
from . import edit_closure_frames_state_rank as state_rank
from . import edit_closure_frames_switch as switch


RATE = .25
SOURCE_MARGINS = (.05, .08, .12, .20)
READ_FLOORS = (.025, .055, .095)


@dataclass(frozen=True)
class Evidence:
    strata: dict
    examples: int
    temperature: float


def shadow_status(public, f, slot, cues):
    resident = public.bank[f].get(slot, ())
    if not resident:
        return 'unknown'
    return 'match' if set(resident).intersection(cues) else 'other'


def profile(rows):
    tables = defaultdict(Counter)
    n = 0
    for public, history, turn in rows:
        _, sources = native.target(turn, public)
        address = set(public.menu)
        exact = {(frame['frame_id'], s): v for frame in history
                 for s, v in native.info(frame['info']).items()}
        for link, gold in zip(public.links, sources, strict=True):
            if not gold:
                continue
            for s, cues in link.cues.items():
                for f in public.frames:
                    q = f, s
                    if q not in address:
                        continue
                    good = f == gold
                    hit = bool(set(exact.get(q, ())).intersection(cues))
                    tag = shadow_status(public, f, s, cues)
                    for key in ((s, link.action, tag), (s, tag), (tag,), ()):
                        tables[key][good, hit] += 1
                    n += 1
    if n < 100:
        raise ValueError('Insufficient original training examples to fit the read channel')
    return Evidence(dict(tables), n, 1.)


def temperature(calibration, assets, state):
    _, chooser, refs, original, vocabulary = assets
    rows = []
    for public, _, turn in calibration:
        _, targets = native.target(turn, public)
        if not public.links:
            continue
        q = binding.choose(public, vocabulary, chooser)
        pool = models.prior_options(public, vocabulary)
        raw = old.table(public, pool, q, None, state, original, refs)
        scores = binding.source_table(raw, True)
        ids = raw[2]
        rows.extend((s, ids.index(i)) for s, i in zip(scores, targets, strict=True) if i)
    grid = (.6, .85, 1., 1.3, 1.7, 2.3, 3.)
    losses = {t: float(np.mean([logsumexp(s/t)-s[i]/t for s, i in rows])) for t in grid}
    return min(grid, key=losses.__getitem__), losses


def reliability(channel, public, link, f, s):
    tag = shadow_status(public, f, s, link.cues[s])
    answers = []
    for good in (False, True):
        rate = .5
        for key in ((), (tag,), (s, tag), (s, link.action, tag)):
            rows = channel.strata.get(key, {})
            hits, misses = rows.get((good, True), 0), rows.get((good, False), 0)
            rate = (hits + 24.*rate)/(hits+misses+24.)
        answers.append(rate)
    return answers


def evidence_for(channel, public, q, vocabulary):
    by_link = {}
    f, s = q
    for i, link in enumerate(public.links):
        if s not in link.cues:
            continue
        tokens = set(link.cues[s])
        alphabet = vocabulary.get(s, (native.EMPTY,))
        random_match = sum(bool(set(v)&tokens) for v in alphabet)/len(alphabet)
        p0, p1 = reliability(channel, public, link, f, s)
        if p1-p0 > .035:
            by_link[i] = (tokens, (1.-RATE)*p0+RATE*random_match, (1.-RATE)*p1+RATE*random_match)
    return by_link


def choose(public, prior, channel, vocabulary, fallback, minimum):
    if minimum is None or not public.links:
        return fallback, 0.
    _, _, ids, _, _ = prior
    priors = softmax(binding.source_table(prior, True)/channel.temperature, axis=1)
    best_address, best_value = fallback, minimum
    cue_slots = {s for link in public.links for s in link.cues}
    indices = {f: i for i, f in enumerate(ids)}
    for q in public.menu:
        if q[1] not in cue_slots:
            continue
        pos = indices[q[0]]
        value = 0.
        for i, (_, p0, p1) in evidence_for(channel, public, q, vocabulary).items():
            prior = priors[i]
            own = prior[pos]
            other = max(v for j, v in enumerate(prior) if j != pos)
            value += max(own*p1, other*p0) + max(own*(1.-p1), other*(1.-p0)) - max(own, other)
        if value > best_value:
            best_address, best_value = q, value
    return best_address, best_value if best_address != fallback else 0.


def update(prior, after, q, report, channel, evidence):
    _, _, ids, before, witnesses = prior
    pool, state, _, _, _ = after
    score = before.copy()
    col = ids.index(q[0])
    for i, (cues, p0, p1) in evidence.items():
        hit = bool(set(report)&cues)
        top, bottom = (p1, p0) if hit else (1.-p1, 1.-p0)
        score[i, col] += channel.temperature*np.log(top/bottom)
    # Keep the public prior's cue bonus fixed; the report is accounted for once.
    return pool, state, ids, score, witnesses


def ref_decision(public, after, old_refs, new_refs, channel, threshold, evidence, rules):
    if old_refs == new_refs or not evidence:
        return old_refs, False
    ids = after[2]
    probabilities = softmax(binding.source_table(after, rules)/channel.temperature, axis=1)
    margins = [float(probabilities[i, ids.index(b)]-probabilities[i, ids.index(a)])
               for i, (a, b) in enumerate(zip(old_refs, new_refs, strict=True))]
    changed = [i for i, (a, b) in enumerate(zip(old_refs, new_refs, strict=True)) if a != b]
    relevant = set(evidence).intersection(changed)
    if not relevant:
        return old_refs, False
    compare = {i for i, link in enumerate(public.links) if link.action == 'request_compare'}
    jointly_changed = compare.intersection(changed)
    picked = list(old_refs)
    for i in relevant - compare:
        if margins[i] > threshold:
            picked[i] = new_refs[i]
    if jointly_changed & relevant and sum(margins[i] for i in jointly_changed) > threshold:
        for i in jointly_changed:
            picked[i] = new_refs[i]
    return tuple(picked), tuple(picked) != old_refs


def hold_snapshot(public, prepared, plan, refs, rules):
    if not switch.pure_switch(public) or not refs or not refs[0]:
        return plan
    pool, state, ids, scores, witnesses = prepared
    fixed = scores.copy()
    column = ids.index(refs[0])
    fixed[0, column] = max(fixed[0])+3.
    result, _ = binding.restore(public, (pool, state, ids, fixed, witnesses), rules=rules)
    return result


def compile_one(public, assets, state, channel, minimum, *, with_trip=True):
    _, chooser, source, original, vocab = assets
    base = models.prior_options(public, vocab)
    fallback = binding.choose(public, vocab, chooser)
    risk = old.table(public, base, fallback, None, state, original, source)
    q, predicted_value = choose(public, risk, channel, vocab, fallback, minimum)
    prior = old.table(public, base, q, None, state, original, source)
    locks = {rules: binding.restore(public, prior, rules=rules) for rules in (True, False)}
    evidence = evidence_for(channel, public, q, vocab)
    signature = state_rank.signature(public, q, base)
    if with_trip:
        z, = original.pca.transform(public.embedding[None, :])
        gate_features = {f'mpnet_{i}': v for i, v in enumerate(z)}

    def conditions(report):
        raw_after = old.table(public, base, q, report, state, original, source)
        after = update(prior, raw_after, q, report, channel, evidence)
        old_plan, old_refs = locks[True]
        common = {
            'rules_on_independent': models.decode(public, after, rules=True, closed=False),
            'rules_off_independent': models.decode(public, after, rules=False, closed=False)
        }
        if with_trip:
            common['trippy_mpnet'] = models.trippy(public, after, old_plan, q, report, original, gate_features)
        rows = {}
        for rules in (True, False):
            start, refs = locks[rules]
            fixed = {s: models.materialize(s, option, q, report) for s, option in start.items()}, refs
            suggested = binding.restore(public, after, rules=rules)
            supported = (fixed[0] if switch.pure_switch(public) and refs == (0,) else
                         hold_snapshot(public, after, suggested[0], refs, rules))
            rows[rules] = (fixed, suggested, supported)
        return common, rows, after
    return q, predicted_value, signature, conditions, evidence, prior, locks


def tally(public, earlier, turn, assets, state, gate, channel, minimum, margins):
    _, _, _, _, vocab = assets
    q, voi, signature, conditions, evidence, prior, _ = compile_one(public, assets, state, channel, minimum)
    if q not in public.menu:
        raise ValueError('Expected one strictly earlier field')
    report = native.read_log(earlier, q)
    alphabet = set(vocab.get(q[1], (native.EMPTY,)))
    worlds = [(values, min(values), conditions(min(values))) for values in old.letter_groups(alphabet, report, signature)]
    # Native current gold is accessed after all prospective plans are built.
    gold, truth = native.target(turn, public)
    branches = []
    x = []
    for values, response, (common, options, after) in worlds:
        for enabled, (locked, proposed, same_source) in options.items():
            x.append(old.confidence_features(public, q, response, locked, proposed, prior, after))
            x.append(old.confidence_features(public, q, response, locked, (same_source, locked[1]), prior, after))
        branches.append((values, common, options, after))
    estimates = iter(gate.deltas.predict(gate.vectorizer.transform(x)))
    counters = {cutoff: defaultdict(lambda: np.zeros((2, 2), dtype=np.int64)) for cutoff in margins}
    activation = {cutoff: np.zeros(2) for cutoff in margins}
    exposure = {cutoff: np.zeros(2) for cutoff in margins}
    n = len(alphabet)
    for values, common, options, after in branches:
        mass = (1.-RATE)*int(report in values)+RATE*len(values & alphabet)/n
        predictions = {rules: (next(estimates), next(estimates)) for rules in options}
        for cutoff in margins:
            output = dict(common)
            for rules, (locked, proposed, same_source) in options.items():
                full, saved = predictions[rules]
                frame_refs, changed = ref_decision(public, after, locked[1], proposed[1], channel, cutoff, evidence, rules)
                atomic_switch = switch.pure_switch(public)
                if atomic_switch and changed:
                    allowed = full[0] > .02 or proposed[0] == locked[0]
                    if not allowed:
                        frame_refs, changed = locked[1], False
                if atomic_switch and changed:
                    plan = proposed[0]
                else:
                    plan = same_source if saved[0] > .02 else locked[0]
                cell = 'candidate' if rules else 'rules_off_closed'
                output[cell] = plan, frame_refs
                if rules:
                    changed_state = plan != locked[0]
                    activation[cutoff] += mass*np.asarray((changed_state, changed))
                    exposure[cutoff] += mass*np.asarray((proposed[1] != locked[1], bool(evidence)))
                    output['fixed_plan'] = locked
                    output['ungated'] = proposed
            for method, plan in output.items():
                counters[cutoff][method] += old.conditional_points(plan, q, values, alphabet, report, gold, truth)
    return {cutoff: {'key': public.key, 'address': q, 'menu_size': len(public.menu), 'alphabet': n,
                     'copy_labels': sum(bool(i) for i in truth), 'outcomes': {m: a.tolist() for m, a in c.items()},
                     'accepted_response_mass': activation[cutoff].tolist(), 'source_exposure': exposure[cutoff].tolist(),
                     'predicted_source_voi': voi, 'ablation_prediction_disagreements': {}}
            for cutoff, c in counters.items()}
