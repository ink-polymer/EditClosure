"""A one-field selector and snapshot restoration for explicit frame switches."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from . import edit_closure_frames_model as models
from . import edit_closure_frames_native as native
from . import edit_closure_frames_source_rank as source_rank


@dataclass(frozen=True)
class ReadRanker:
    utility: tuple


def pure_switch(public):
    return len(public.links) == 1 and public.links[0].action == 'switch_frame' and not public.current


def read_features(public, vocab):
    pool = models.prior_options(public, vocab)
    strongest = native.majority_anchor(public)
    frequencies = {s: len({o.value for o in opt if o.value}) for s, opt in pool.items()}
    mentions = {s for link in public.links for s in link.cues} | set(public.mentions)
    anchor_slots = public.bank[strongest].keys()
    return [{'slot='+s: 1, 'prefer_anchor': f == strongest, 'latest': f == public.frames[-1],
             'frame_recency': 1./(public.key[1]-public.created[f]), 'frame_text': public.similarity.get(f, 0.),
             'known_value': s in public.bank[f], 'known_anchor_value': s in anchor_slots,
             'most_recent_agreement': public.bank[f].get(s) == public.recent.get(s),
             'slot_choices': frequencies.get(s, 0), 'current_value': s in public.current,
             'mentioned': s in mentions, 'pure_switch': pure_switch(public)}
            for f, s in public.menu]


def fit_selector(samples, vocabulary):
    features, targets, weights = [], [], []
    for public, history, (gold, _) in samples:
        base = models.prior_options(public, vocabulary)
        missing = {s for s in gold if all(o.value != gold[s] for o in base.get(s, ()))}
        local = read_features(public, vocabulary)
        for row, q in zip(local, public.menu, strict=True):
            s = q[1]
            covered = (s in missing and native.read_log(history, q) == gold[s])
            targets.append(covered)
            weights.append(2 if covered and len(missing) == 1 else 1)
            features.append(row)
    # Duplicating the positive one-missing-slot examples implements integer
    # sample weights, without a second fit or a test-time label dependency.
    rows = [x for x, n in zip(features, weights, strict=True) for _ in range(n)]
    labels = [y for y, n in zip(targets, weights, strict=True) for _ in range(n)]
    return ReadRanker(models.logit_fit(rows, labels, balance='balanced')), {
        'fit_addresses': len(targets), 'addresses_covering_missing_values': sum(targets),
        'addresses_covering_one_missing_value': sum(w == 2 for w in weights),
    }


def choose(public, vocabulary, ranker):
    if ranker is None:
        return native.query(public)
    probabilities = models.logits(ranker.utility, read_features(public, vocabulary))
    backup = native.query(public)
    # Keep the historical address preference in ties. No paid values are used.
    index = max(range(len(public.menu)), key=lambda i: (probabilities[i], public.menu[i] == backup))
    return public.menu[index]


def restore(public, prepared, *, rules):
    if not pure_switch(public):
        return models.decode(public, prepared, rules=rules, closed=True)
    pool, _, _, _, _ = prepared
    fallback, refs = models.decode(public, prepared, rules=rules, closed=False)
    source, = refs
    if not source:
        return fallback, refs
    # The scoped switch references a single existing snapshot. Its slot
    # bindings travel together, including the paid address when it belongs to
    # this snapshot. Unrelated slots from another offer do not persist.
    update = {}
    for s, choices in pool.items():
        for option in choices:
            if option.frame == source:
                update[s] = option
                break
    return update, refs


def prepare(public, base, q, response, model, reference_ranker):
    ordinary = models.table(public, base, q, response, model.slot, model.link)
    if reference_ranker is None:
        return ordinary
    pool, state, ids, _, witnesses = ordinary
    return pool, state, ids, source_rank.scores(reference_ranker, public, q, response), witnesses


def worlds(public, q, model, vocabulary, reference_ranker=None):
    base = models.prior_options(public, vocabulary)
    start, refs = restore(public, prepare(public, base, q, None, model, reference_ranker), rules=True)
    z, = model.pca.transform(public.embedding[None, :])
    gate_features = {f'mpnet_{i}': val for i, val in enumerate(z)}
    signature, _ = models.predict(public, q, vocabulary, model)

    def respond(value):
        prepared = prepare(public, base, q, value, model, reference_ranker)
        return {
            'rules_off_independent': models.decode(public, prepared, rules=False, closed=False),
            'rules_off_closed': restore(public, prepared, rules=False),
            'rules_on_independent': models.decode(public, prepared, rules=True, closed=False),
            'candidate': restore(public, prepared, rules=True),
            'fixed_plan': ({s: models.materialize(s, option, q, value) for s, option in start.items()}, refs),
            'trippy_mpnet': models.trippy(public, prepared, start, q, value, model, gate_features),
        }
    return signature, respond


def fit_same_start_gate(samples, vocabulary, model, reference_ranker=None):
    public_vectors = model.pca.transform([public.embedding for public, *_ in samples])
    gate_x, gate_y = [], []
    for (public, q, response, (state, _)), z in zip(samples, public_vectors, strict=True):
        base = models.prior_options(public, vocabulary)
        start, _ = restore(public, prepare(public, base, q, None, model, reference_ranker), rules=True)
        pool, scores, *_ = prepare(public, base, q, response, model, reference_ranker)
        rows = models.gate_rows(public, start, pool, {f'mpnet_{i}': x for i, x in enumerate(z)}, scores)
        for (s, options), features in zip(pool.items(), rows, strict=True):
            want = state.get(s, native.EMPTY)
            initial = start.get(s, models.Choice('clear', 0, native.EMPTY))
            succeeds = {o.mode for o in options if o.value == want}
            if models.materialize(s, initial, q, response).value == want:
                succeeds.add('keep')
            if succeeds:
                gate_x.append(features)
                gate_y.append(next(mode for mode in native.MODES if mode in succeeds))
    if set(gate_y) != set(native.MODES):
        raise ValueError('Training must cover all five TripPy routes')
    gate = models.logit_fit(gate_x, gate_y, c=8., balance='balanced')
    return replace(model, gate=gate), Counter(gate_y)


def tally(public, history, row, vocabulary, model, ranker, reference_ranker=None):
    address = choose(public, vocabulary, ranker)
    if address not in public.menu:
        raise ValueError('One read must select a legal earlier address')
    clean = native.read_log(history, address)
    signature, predict = worlds(public, address, model, vocabulary, reference_ranker)
    slot = address[1]
    alphabet = set(vocabulary.get(slot, (native.EMPTY,)))
    groups = defaultdict(set)
    for value in sorted(alphabet | {clean}):
        groups[signature(value)].add(value)
    branches = [(values, predict(min(values))) for values in groups.values()]
    gold, true_refs = native.target(row, public)
    target_value = gold.get(slot, native.EMPTY)
    other_gold = {s: value for s, value in gold.items() if s != slot}
    hits = {m: [[0, 0], [0, 0]] for m in models.METHODS}
    changes = Counter()
    for values, outcomes in branches:
        uniform = values & alphabet
        factual = clean in values
        for name, (plan, refs) in outcomes.items():
            other = {s: o.value for s, o in plan.items() if s != slot and o.value}
            if other == other_gold:
                selected = plan.get(slot, models.Choice('clear', 0, native.EMPTY))
                if selected.frame == address[0]:
                    hits[name][1][0] += target_value in uniform
                    if factual:
                        hits[name][0][0] = int(target_value == clean)
                elif selected.value == target_value:
                    hits[name][1][0] += len(uniform)
                    if factual:
                        hits[name][0][0] = 1
            source_hits = sum(y != 0 and y == pred for pred, y in zip(refs, true_refs, strict=True))
            hits[name][1][1] += len(uniform)*source_hits
            if factual:
                hits[name][0][1] = source_hits
        for k, terms in models.CONTRASTS.items():
            if len(terms) == 2:
                a, b = (outcomes[m] for m in terms)
                changes[k] += len(values)*(a != b)
    return {'key': public.key, 'address': address, 'menu_size': len(public.menu), 'alphabet': len(alphabet),
            'copy_labels': sum(y != 0 for y in true_refs), 'outcomes': hits,
            'ablation_prediction_disagreements': dict(changes)}
