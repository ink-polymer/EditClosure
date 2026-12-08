"""Calibrate a post-read gate for Frames without changing the read budget."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

from . import edit_closure_frames_binding as binding
from . import edit_closure_frames_model as base
from . import edit_closure_frames_native as native
from . import edit_closure_frames_state_rank as state_rank
from . import edit_closure_frames_switch as switch


@dataclass(frozen=True)
class Gate:
    vectorizer: DictVectorizer
    deltas: Ridge


CUTOFFS = tuple((s, r) for s in (0., .02, .06, .12) for r in (0., .015, .05)) + ((1., 1.),)
EMPTY = base.Choice('clear', 0, native.EMPTY)


def table(public, pool, q, response, state, original, reference):
    if state is None:
        return switch.prepare(public, pool, q, response, original, reference)
    return state_rank.table(public, pool, q, response, state, reference)


def confidence_features(public, q, response, before, after, prior, current):
    before_slots, before_sources = before
    after_slots, after_sources = after
    pool, scores, ids, source_scores, witnesses = current
    _, _, _, old_source_scores, _ = prior
    changes = [(s, before_slots.get(s, EMPTY), after_slots.get(s, EMPTY))
               for s in sorted(before_slots.keys() | after_slots.keys())
               if before_slots.get(s, EMPTY) != after_slots.get(s, EMPTY)]
    value_changes = [(s, a, b) for s, a, b in changes if a.value != b.value]
    delta_scores, support = [], []
    for s, first, second in changes:
        lookup = {o: float(v) for o, v in zip(pool[s], scores[s], strict=True)}
        a, b = lookup.get(first), lookup.get(second)
        if a is not None and b is not None:
            delta_scores.append(b-a)
        if b is not None:
            support.append(b)
    ref_changes = [i for i, (a, b) in enumerate(zip(before_sources, after_sources, strict=True)) if a != b]
    gaps = [source_scores[i, ids.index(after_sources[i])]-source_scores[i, ids.index(before_sources[i])]
            for i in ref_changes]
    old_gaps = [old_source_scores[i, ids.index(after_sources[i])]-old_source_scores[i, ids.index(before_sources[i])]
                for i in ref_changes]
    _, slot = q
    hint_match = any(set(response) & set(link.cues.get(slot, ())) for link in public.links)
    return {
        f'field={slot}': 1, 'pure_switch': switch.pure_switch(public), 'links': len(public.links),
        'one_explicit_switch': len(public.links) == 1 and public.links[0].action == 'switch_frame',
        'writes': len(public.current), 'state_value_changes': len(value_changes),
        'binding_changes': len(changes), 'changed_away_from_report': sum(s != slot for s, _, _ in value_changes),
        'changed_read_slot': any(s == slot for s, _, _ in value_changes),
        'pay_enters_plan': any(s == slot and b.frame == q[0] and a.frame != q[0] for s, a, b in changes),
        'pay_leaves_plan': any(s == slot and b.frame != q[0] and a.frame == q[0] for s, a, b in changes),
        'response_matches_shadow': response == public.bank[q[0]].get(slot, native.EMPTY),
        'response_matches_recent': response == public.recent.get(slot, native.EMPTY),
        'response_matches_act': response == public.mentions.get(slot, native.EMPTY),
        'response_matches_link': hint_match, 'changed_link_count': len(ref_changes),
        'new_source_paid': any(after_sources[i] == q[0] for i in ref_changes),
        'old_source_paid': any(before_sources[i] == q[0] for i in ref_changes),
        'supported_source_change': any(witnesses.get(i) == after_sources[i] for i in ref_changes),
        'protect_source_witness': any(witnesses.get(i) == before_sources[i] for i in ref_changes),
        'post_minus_pre_source_gap': float(sum(gaps)-sum(old_gaps)),
        'post_source_gap': float(sum(gaps)), 'lowest_post_source_gap': float(min(gaps, default=0.)),
        'slot_score_gain': float(sum(delta_scores)), 'lowest_slot_gain': float(min(delta_scores, default=0.)),
        'mean_new_slot_score': float(sum(support)/max(len(support), 1)),
        'no_more_than_one_value_changes': len(value_changes) <= 1,
    }


def compile_frame(public, q, state, original, reference, vocab, *, with_trip=True, structured=False):
    pool = base.prior_options(public, vocab)
    prior = table(public, pool, q, None, state, original, reference)
    restore = binding.restore if structured else switch.restore
    start, refs = restore(public, prior, rules=True)
    no_rules, refs_no_rules = restore(public, prior, rules=False)
    signature = state_rank.signature(public, q, pool)
    if with_trip:
        z, = original.pca.transform(public.embedding[None, :])
        gate_features = {f'mpnet_{i}': f for i, f in enumerate(z)}

    def branch(value):
        current = table(public, pool, q, value, state, original, reference)
        fixed = {s: base.materialize(s, o, q, value) for s, o in start.items()}, refs
        fixed_no_rules = {s: base.materialize(s, o, q, value) for s, o in no_rules.items()}, refs_no_rules
        raw = restore(public, current, rules=True)
        raw_no_rules = restore(public, current, rules=False)
        outcomes = {
            'fixed_plan': fixed, 'fixed_rules_off': fixed_no_rules, 'ungated': raw,
            'ungated_rules_off': raw_no_rules,
            'rules_on_independent': base.decode(public, current, rules=True, closed=False),
            'rules_off_independent': base.decode(public, current, rules=False, closed=False),
        }
        if with_trip:
            outcomes['trippy_mpnet'] = base.trippy(public, current, start, q, value, original, gate_features)
        converted = {enabled: confidence_features(public, q, value, a, b, prior, current)
                     for enabled, a, b in ((True, fixed, raw), (False, fixed_no_rules, raw_no_rules)) if a != b}
        return outcomes, converted
    return signature, branch


def fit_trip(samples, vocabulary, state, original, source, *, structured=False):
    features, targets = [], []
    z = original.pca.transform([p.embedding for p, *_ in samples])
    for (p, q, reply, (gold, _)), embedding in zip(samples, z, strict=True):
        pool = base.prior_options(p, vocabulary)
        prior = table(p, pool, q, None, state, original, source)
        restore = binding.restore if structured else switch.restore
        start, _ = restore(p, prior, rules=True)
        pool, scores, *_ = table(p, pool, q, reply, state, original, source)
        rows = base.gate_rows(p, start, pool, {f'mpnet_{i}': f for i, f in enumerate(embedding)}, scores)
        for (s, choices), row in zip(pool.items(), rows, strict=True):
            expected = gold.get(s, native.EMPTY)
            admissible = {o.mode for o in choices if o.value == expected}
            if base.materialize(s, start.get(s, EMPTY), q, reply).value == expected:
                admissible.add('keep')
            if admissible:
                features.append(row)
                targets.append(next(mode for mode in native.MODES if mode in admissible))
    if set(targets) != set(native.MODES):
        raise ValueError('The same-start baseline fit must exercise every TripPy gate')
    model = base.logit_fit(features, targets, c=8., balance='balanced')
    return replace(original, gate=model), {'counts': dict(Counter(targets)), 'iterations': model[1].n_iter_.tolist()}


def letter_groups(alphabet, clean, signature):
    groups = defaultdict(set)
    for value in sorted(alphabet | {clean}):
        groups[signature(value)].add(value)
    return groups.values()


def conditional_points(plan, q, values, alphabet, clean, gold, truth):
    slots, references = plan
    only_uniform = alphabet & values
    present = clean in values
    hit = sum(y != 0 and y == h for y, h in zip(truth, references, strict=True))
    _, slot = q
    compare = {s: o.value for s, o in slots.items() if s != slot and o.value}
    other = {s: v for s, v in gold.items() if s != slot}
    wish = gold.get(slot, native.EMPTY)
    picked = slots.get(slot, EMPTY)
    factual_state, uniform_state = 0, 0
    if compare == other:
        if picked.frame == q[0]:
            factual_state, uniform_state = int(present and wish == clean), int(wish in only_uniform)
        elif picked.value == wish:
            factual_state, uniform_state = int(present), len(only_uniform)
    return [factual_state, hit*int(present)], [uniform_state, hit*len(only_uniform)]


def process_case(public, earlier, row, lexicon_assets, state, *, with_trip=True):
    _, ranker, reference, original, vocab = lexicon_assets
    q = binding.choose(public, vocab, ranker)
    if q not in public.menu:
        raise ValueError('Noncausal read address')
    clean = native.read_log(earlier, q)
    alphabet = set(vocab.get(q[1], (native.EMPTY,)))
    signature, predict = compile_frame(public, q, state, original, reference, vocab, with_trip=with_trip,
                                       structured=isinstance(ranker, binding.ReferenceRead))
    cases = [(values, *predict(min(values))) for values in letter_groups(alphabet, clean, signature)]
    gold, truth = native.target(row, public)
    return cases, q, clean, alphabet, gold, truth


def deltas_for_fit(inputs, assets, ranker):
    features, targets, weights = [], [], []
    for public, earlier, row in inputs:
        cases, q, clean, alphabet, gold, refs = process_case(public, earlier, row, assets, ranker, with_trip=False)
        n = len(alphabet)
        for values, plans, evidence in cases:
            mass = .75*int(clean in values) + .25*len(values & alphabet)/n
            for rules, x in evidence.items():
                before = plans['fixed_plan' if rules else 'fixed_rules_off']
                after = plans['ungated' if rules else 'ungated_rules_off']
                fixed, uniform = conditional_points(before, q, values, alphabet, clean, gold, refs)
                drawn, changed = conditional_points(after, q, values, alphabet, clean, gold, refs)
                marginal = (.75*(np.asarray(drawn)-fixed)+.25*(np.asarray(changed)-uniform)/n)/mass
                features.append(x)
                targets.append(marginal)
                weights.append(mass/2.)
    return features, np.asarray(targets), weights


def fit_gate(inputs, assets, ranker):
    features, target, weights = deltas_for_fit(inputs, assets, ranker)
    if len(features) < 30:
        raise ValueError('Insufficient paired responses to calibrate the replan gate')
    supported = np.count_nonzero(target, axis=0) >= 5
    columns = DictVectorizer()
    matrix = columns.fit_transform(features)
    policy = Ridge(alpha=4., solver='lsqr').fit(matrix, target*supported, sample_weight=weights)
    receipt = {'response_rows_with_binding_changes': len(features),
               'state_improvements': int(sum(target[:, 0] > 0)), 'state_regressions': int(sum(target[:, 0] < 0)),
               'source_improvements': int(sum(target[:, 1] > 0)), 'source_regressions': int(sum(target[:, 1] < 0)),
               'supported_targets': supported.tolist()}
    return Gate(columns, policy), receipt


def merge(old, new, features, predicted, cutoff):
    if predicted is None:
        return old, (False, False)
    old_state, old_sources = old
    new_state, new_sources = new
    state_delta, source_delta = predicted
    changed_state = old_state != new_state
    changed_source = old_sources != new_sources
    use_state = changed_state and state_delta > cutoff[0]
    use_source = changed_source and source_delta > cutoff[1]
    if features['one_explicit_switch'] and changed_source:
        # A switch's source and inherited state are one snapshot binding.
        use_both = use_source and (state_delta > cutoff[0] if changed_state else True)
        use_state, use_source = use_both and changed_state, use_both
    return (new_state if use_state else old_state, new_sources if use_source else old_sources), (use_state, use_source)


def calculate(inputs, assets, ranker, gate, policies):
    """Score several frozen thresholds on the identical weighted response table."""
    results = {tag: [] for tag in policies}
    for public, earlier, row in inputs:
        cases, q, clean, alphabet, gold, refs = process_case(public, earlier, row, assets, ranker)
        evidence_rows = [features for _, _, items in cases for features in items.values()]
        estimates = iter(gate.deltas.predict(gate.vectorizer.transform(evidence_rows))
                         if gate is not None and evidence_rows else ())
        tallies = {tag: defaultdict(lambda: np.zeros((2, 2), dtype=np.int64)) for tag in policies}
        disagreements = {tag: Counter() for tag in policies}
        activation = {tag: np.zeros(2) for tag in policies}
        n = len(alphabet)
        for values, options, evidence in cases:
            mass = .75*int(clean in values) + .25*len(values & alphabet)/n
            prediction = {k: next(estimates) if gate is not None else None for k in evidence}
            for tag, cutoff in policies.items():
                if cutoff is None:
                    outcomes = {**options, 'candidate': options['ungated'],
                                'rules_off_closed': options['ungated_rules_off']}
                else:
                    outcomes = dict(options)
                    for rules, suffix, cell in ((True, '', 'candidate'), (False, '_rules_off', 'rules_off_closed')):
                        fixed = options['fixed_plan' if rules else 'fixed_rules_off']
                        modified, accepted = merge(fixed, options['ungated'+suffix], evidence.get(rules),
                                                   prediction.get(rules), cutoff)
                        outcomes[cell] = modified
                        if rules:
                            activation[tag] += np.asarray(accepted)*mass
                record = tallies[tag]
                for m in (*base.METHODS, 'ungated'):
                    record[m] += conditional_points(outcomes[m], q, values, alphabet, clean, gold, refs)
                for name, terms in base.CONTRASTS.items():
                    if len(terms) == 2:
                        a, b = (outcomes[m] for m in terms)
                        disagreements[tag][name] += len(values)*(a != b)
        for tag, record in tallies.items():
            results[tag].append({'key': public.key, 'address': q, 'menu_size': len(public.menu),
                                 'alphabet': n, 'copy_labels': sum(y != 0 for y in refs),
                                 'outcomes': {m: a.tolist() for m, a in record.items()},
                                 'ablation_prediction_disagreements': dict(disagreements[tag]),
                                 'accepted_response_mass': activation[tag].tolist()})
    return results
