"""Buy one confirming observation of a plausible alternative historical source."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from . import edit_closure_frames_binding as binding
from . import edit_closure_frames_confidence as decode
from . import edit_closure_frames_lineage as witness
from . import edit_closure_frames_model as models
from . import edit_closure_frames_native as native
from . import edit_closure_frames_state_rank as state_rank
from . import edit_closure_frames_switch as switch


FLOORS = (.004, .012, .025, .05)
MARGINS = (.12, .18, .25)


@dataclass(frozen=True)
class Alternative:
    link: int
    frame: int
    incumbent: int
    address: tuple
    signature: tuple
    match_probability: float
    features: dict


@dataclass(frozen=True)
class Confirmation:
    vectorizer: DictVectorizer
    model: LogisticRegression
    include_disputed: bool = False
    acquisition: object = None


def before(public, assets, state, model, minimum, *, include_disputed=False):
    *_, vocabulary = assets
    q, _, _, _, _, prior, locks = witness.compile_one(public, assets, state, model, minimum, with_trip=False)
    pending = []
    if not public.links:
        return q, prior, locks, pending
    ids = prior[2]
    indices = {f: j for j, f in enumerate(ids)}
    allowed = set(public.menu)
    probs = softmax(binding.source_table(prior, True)/model.temperature, axis=1)
    for i, (link, incumbent) in enumerate(zip(public.links, locks[True][1], strict=True)):
        row = probs[i]
        a = row[indices[incumbent]]
        for s, cues in link.cues.items():
            if not cues:
                continue
            alphabet = vocabulary.get(s, (native.EMPTY,))
            random_hit = sum(bool(set(x)&set(cues)) for x in alphabet)/len(alphabet)
            lock_match = bool(set(public.bank.get(incumbent, {}).get(s, ())).intersection(cues))
            for f in public.frames:
                address = f, s
                if f == incumbent or address not in allowed:
                    continue
                b = row[indices[f]]
                p0, p1 = witness.reliability(model, public, link, f, s)
                if not include_disputed and p1 <= p0:
                    continue
                noisy0 = (1-witness.RATE)*p0 + witness.RATE*random_hit
                noisy1 = (1-witness.RATE)*p1 + witness.RATE*random_hit
                rate = b*noisy1+(1.-b)*noisy0
                positive_delta = (b*noisy1-a*noisy0)/rate
                bank = public.bank.get(f, {})
                first = bool(set(bank.get(s, ())).intersection(cues))
                matched = sum(bool(set(v).intersection(bank.get(k, ()))) for k, v in link.cues.items() if k != s)
                other = public.bank.get(incumbent, {})
                old_matched = sum(bool(set(v).intersection(other.get(k, ()))) for k, v in link.cues.items() if k != s)
                if link.action == 'request_compare' and any(
                        j != i and l.action == 'request_compare' and locks[True][1][j] == f
                        for j, l in enumerate(public.links)):
                    continue
                x = {
                    f'action={link.action}': 1, f'slot={s}': 1, 'prior_alternative': b, 'prior_incumbent': a,
                    'prior_log_odds': np.log(max(b, 1e-10)/max(a, 1e-10)),
                    'likelihood_log_ratio': np.log(noisy1/noisy0), 'analytic_gain_if_confirmed': positive_delta,
                    'shadow_matches': first, 'incumbent_shadow_matches': lock_match,
                    'other_matching_cues': matched, 'other_incumbent_matching_cues': old_matched,
                    'cue_count': len(link.cues), 'alternatives': len(public.frames),
                    'alt_public_recency': 1./(public.key[1]-public.created[f]),
                    'incumbent_public_recency': 1./(public.key[1]-public.created.get(incumbent, -1)),
                    'alt_is_latest': f == public.frames[-1],
                    'alt_public_similarity': public.similarity.get(f, 0.),
                    'incumbent_public_similarity': public.similarity.get(incumbent, 0.),
                    'unknown_shadow': s not in bank, 'unknown_incumbent_shadow': s not in other,
                    'same_offer_turn': public.created[f] == public.created.get(incumbent),
                }
                pending.append(Alternative(i, f, incumbent, address, tuple(cues), rate, x))
    return q, prior, locks, pending


def fit(rows, assets, state, profile, minimum, *, include_disputed=False):
    features, targets, weights = [], [], []
    stats = Counter()
    vocab = assets[-1]
    for public, history, turn in rows:
        _, _, _, pending = before(public, assets, state, profile, minimum, include_disputed=include_disputed)
        if not pending:
            continue
        native_values = {(f['frame_id'], s): v for f in history for s, v in native.info(f['info']).items()}
        _, truth = native.target(turn, public)
        for c in pending:
            f = truth[c.link]
            if not f:
                continue
            values = set(c.signature)
            report = native_values.get(c.address, native.EMPTY)
            slot = c.address[1]
            alphabet = vocab.get(slot, (native.EMPTY,))
            mass = (1-witness.RATE)*bool(values.intersection(report))+witness.RATE*sum(
                bool(values.intersection(x)) for x in alphabet)/len(alphabet)
            if not mass:
                continue
            role = 'alternative' if f == c.frame else 'incumbent' if f == c.incumbent else 'neither'
            features.append(c.features)
            targets.append(role)
            weights.append(mass)
            stats['fit_'+role+'_responses'] += 1
            stats['fit_'+role+'_mass'] += mass
    if set(targets) != {'alternative', 'incumbent', 'neither'}:
        raise ValueError('Confirmation fitting did not cover the three possible winners')
    vectorizer = DictVectorizer()
    x = vectorizer.fit_transform(features)
    learner = LogisticRegression(C=.4, max_iter=1500, random_state=737).fit(x, targets, sample_weight=weights)
    if learner.n_iter_[0] >= learner.max_iter:
        raise ValueError('Confirmation probability fitting did not converge')
    return Confirmation(vectorizer, learner, include_disputed), dict(stats)


def gains(probe, alternatives):
    if not alternatives:
        return ()
    probs = probe.model.predict_proba(probe.vectorizer.transform([a.features for a in alternatives]))
    labels = list(probe.model.classes_)
    return probs[:, labels.index('alternative')]-probs[:, labels.index('incumbent')]


def select(original, alternatives, probe, floor):
    candidates = list(zip(alternatives, gains(probe, alternatives), strict=True))
    ranker = probe.acquisition
    choose = getattr(ranker, 'choose_address', None)
    if choose is None:
        q, targeted = legacy_address(original, candidates, ranker, floor)
    else:
        q, targeted = choose(original, candidates, floor)
    return q, [(c, g) for c, g in candidates if c.address == q], targeted


def legacy_address(original, candidates, ranker, floor):
    best = None
    benefit = ranker.legacy_floor if ranker is not None else floor
    for c, posterior_gain in candidates:
        score = c.match_probability*posterior_gain
        if score > benefit:
            best, benefit = c, score
    if ranker is not None and candidates:
        revised = ranker.scores([c for c, _ in candidates], [value for _, value in candidates])
        index = int(np.argmax(revised))
        if revised[index] > floor:
            best = candidates[index][0]
    return (best.address, True) if best is not None else (original, False)


def compile_one(public, assets, state, model, probe, minimum, floor, *, trip=True, prepared=None, address=None):
    _, _, reference, original, vocab = assets
    if prepared is None:
        prepared = before(public, assets, state, model, minimum, include_disputed=probe.include_disputed)
    fallback, prior, locks, pending = prepared
    if address is None:
        q, nominations, targeted = select(fallback, pending, probe, floor)
    else:
        if address not in public.menu:
            raise ValueError('A counterfactual address must be legal before the read')
        q = address
        active = [c for c in pending if c.address == q]
        nominations = list(zip(active, gains(probe, active), strict=True))
        targeted = bool(active)
    pool = models.prior_options(public, vocab)
    signature = state_rank.signature(public, q, pool)
    report_gate = getattr(probe, 'report_gate', None)
    if report_gate is not None and nominations:
        original_signature = signature
        cue_tokens = set().union(*(c.signature for c, _ in nominations))
        signature = lambda value: (original_signature(value), value if cue_tokens.intersection(value) else None)
    if trip:
        z, = original.pca.transform(public.embedding[None, :])
        embed = {f'mpnet_{i}': v for i, v in enumerate(z)}
    # The pre-read starts above were committed before changing the address.
    evidence = witness.evidence_for(model, public, q, vocab)

    def conditional(value):
        raw = decode.table(public, pool, q, value, state, original, reference)
        posterior = witness.update(prior, raw, q, value, model, evidence)
        eligible = [(c, delta) for c, delta in nominations if set(c.signature).intersection(value)]
        if eligible:
            pools, scores, ids, local, rules_witnesses = posterior
            calibrated = binding.source_table(posterior, True)/model.temperature
            local = local.copy()
            for c, gain in eligible:
                if gain <= 0.:
                    continue
                col, initial = ids.index(c.frame), ids.index(c.incumbent)
                raw_row = calibrated[c.link]
                weights = np.exp(raw_row-max(raw_row))
                others = weights.sum()-weights[col]
                desired = (weights[initial]+gain*others)/max(1.-gain, 1e-10)
                shift = np.log(max(desired, weights[col])/weights[col])*model.temperature
                local[c.link, col] += shift
            posterior = pools, scores, ids, local, rules_witnesses
        common = {
            'rules_on_independent': models.decode(public, posterior, rules=True, closed=False),
            'rules_off_independent': models.decode(public, posterior, rules=False, closed=False),
        }
        if trip:
            common['trippy_mpnet'] = models.trippy(public, posterior, locks[True][0], q, value, original, embed)
        paired = {}
        for rules in (True, False):
            start, incumbent = locks[rules]
            fixed = ({s: models.materialize(s, x, q, value) for s, x in start.items()}, incumbent)
            proposal = binding.restore(public, posterior, rules=rules)
            under_old = fixed[0] if switch.pure_switch(public) and incumbent == (0,) else witness.hold_snapshot(
                public, posterior, proposal[0], incumbent, rules)
            paired[rules] = (fixed, proposal, under_old)
        if report_gate is not None and eligible:
            eligible = report_gate.rescore(public, value, eligible, pending)
        return common, paired, posterior, eligible

    return q, signature, conditional, targeted, prior, locks


def admit(public, fixed, eligible, threshold):
    result = list(fixed)
    for a, gain in sorted(eligible, key=lambda p: -p[1]):
        i = a.link
        if gain <= threshold or result[i] != fixed[i] or a.incumbent != fixed[i] or a.frame == fixed[i]:
            continue
        if public.links[i].action == 'request_compare' and any(
                j != i and link.action == 'request_compare' and result[j] == a.frame
                for j, link in enumerate(public.links)):
            continue
        result[i] = a.frame
    return tuple(result)


def tally(public, history, turn, assets, state, gate, channel, probe, minimum, floor, thresholds, *,
          prepared=None, address=None, trace=None):
    q, sign, compile_branch, targeted, prior, _ = compile_one(
        public, assets, state, channel, probe, minimum, floor,
        trip=trace is None, prepared=prepared, address=address)
    if q not in public.menu:
        raise ValueError('The challenger must come from the earlier read menu')
    clean = native.read_log(history, q)
    alphabet = set(assets[-1].get(q[1], (native.EMPTY,)))
    branches = [(values, min(values), compile_branch(min(values))) for values in decode.letter_groups(alphabet, clean, sign)]
    gold, references = native.target(turn, public)
    n = len(alphabet)
    sums = {m: defaultdict(lambda: np.zeros((2, 2), dtype=np.int64)) for m in thresholds}
    acceptance = {m: np.zeros(2) for m in thresholds}
    factual = {m: [0, 0, 0] for m in thresholds}
    hit_mass = 0.
    feature_rows = []
    for values, report, (_, options, post, _) in branches:
        feature_rows.extend(decode.confidence_features(public, q, report, fixed, (replan, fixed[1]), prior, post)
                            for fixed, _, replan in options.values())
    estimates = iter(gate.deltas.predict(gate.vectorizer.transform(feature_rows)))
    for responses, report, (common, paired, post, eligible) in branches:
        mass = .75*int(clean in responses)+.25*len(alphabet.intersection(responses))/n
        hit_mass += mass*bool(eligible)
        forecast = {r: next(estimates)[0] for r in paired}
        for margin in thresholds:
            outputs = dict(common)
            for rules, (fixed, proposal, modest) in paired.items():
                refs = admit(public, fixed[1], eligible, margin)
                changed = refs != fixed[1]
                state_vector = modest if forecast[rules] > .02 else fixed[0]
                if changed and switch.pure_switch(public):
                    # In a pure switch the new reference and its state are
                    # atomic. Retain existing bindings when state risk rises.
                    snapshot = witness.hold_snapshot(public, post, proposal[0], refs, rules)
                    feats = decode.confidence_features(public, q, report, fixed, (snapshot, refs), prior, post)
                    net = gate.deltas.predict(gate.vectorizer.transform([feats]))[0][0]
                    if snapshot != fixed[0] and net <= .02:
                        refs, changed = fixed[1], False
                    else:
                        state_vector = snapshot
                name = 'candidate' if rules else 'rules_off_closed'
                outputs[name] = state_vector, refs
                if rules:
                    outputs['fixed_plan'] = fixed
                    outputs['legacy_ungated'] = proposal
                    acceptance[margin] += mass*np.asarray((state_vector != fixed[0], changed))
                    if trace is not None:
                        trace[margin].append((set(responses), state_vector, refs))
                    if clean in responses and changed:
                        factual[margin][0] += 1
                        for y, a, b in zip(references, fixed[1], refs, strict=True):
                            if y:
                                factual[margin][1] += y != a and y == b
                                factual[margin][2] += y == a and y != b
            for arm, output in outputs.items():
                sums[margin][arm] += decode.conditional_points(output, q, responses, alphabet, clean, gold, references)
    return {m: {'key': public.key, 'address': q, 'menu_size': len(public.menu), 'alphabet': n,
                'copy_labels': sum(bool(t) for t in references), 'outcomes': {a: v.tolist() for a, v in s.items()},
                'accepted_response_mass': acceptance[m].tolist(), 'confirmed_challenger_mass': hit_mass,
                'targeted_challenger': targeted, 'factual_source_rebind': factual[m],
                'ablation_prediction_disagreements': {}} for m, s in sums.items()}
