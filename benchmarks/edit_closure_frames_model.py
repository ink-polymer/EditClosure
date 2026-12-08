"""Matched native Frames decoders under a single field read."""

from collections import defaultdict
from dataclasses import dataclass
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .edit_closure_frames_native import EMPTY, MODES, OTHER


CELLS = ('rules_off_independent', 'rules_off_closed', 'rules_on_independent', 'candidate')
PRIMARY = ('fixed_plan', 'rules_on_independent', 'trippy_mpnet')
METHODS = ('candidate', *PRIMARY, *CELLS[:2])
CONTRASTS = {
    'rules_at_independent': {CELLS[2]: 1, CELLS[0]: -1},
    'rules_at_closed': {CELLS[3]: 1, CELLS[1]: -1},
    'closure_without_rules': {CELLS[1]: 1, CELLS[0]: -1},
    'closure_with_rules': {CELLS[3]: 1, CELLS[2]: -1},
    'interaction': {CELLS[3]: 1, CELLS[1]: -1, CELLS[2]: -1, CELLS[0]: 1},
}


@dataclass(frozen=True)
class Choice:
    mode: str
    frame: int
    value: tuple


@dataclass(frozen=True)
class Decoder:
    slot: tuple
    link: tuple
    gate: tuple
    pca: PCA


def logit_fit(features, labels, *, c=1., balance=None):
    dv = DictVectorizer()
    x = dv.fit_transform(features)
    binary = len(set(labels)) == 2
    lr = LogisticRegression(C=c, max_iter=500 if binary else 4000, class_weight=balance, random_state=737,
                            solver='liblinear' if binary else 'lbfgs')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        lr.fit(x, labels)
    return dv, lr


def logits(model, rows):
    dv, lr = model
    return lr.decision_function(dv.transform(rows))


def prior_options(public, vocabulary):
    slots = sorted((public.current.keys() | public.recent.keys() | {s for _, s in public.menu}) & vocabulary.keys())
    frame_by_slot = defaultdict(list)
    for frame, s in public.menu:
        if public.bank[frame].get(s):
            frame_by_slot[s].append(frame)
    options = {}
    for s in slots:
        choices = [Choice('clear', 0, EMPTY)]
        choices.extend(Choice('span', 0, p) for p in (public.current.get(s), public.recent.get(s)) if p)
        choices.extend(Choice('refer', f, public.bank[f][s]) for f in frame_by_slot[s])
        options[s] = tuple(dict.fromkeys(choices))
    return options


def slot_features(public, slot, choice, address, response):
    mode, frame, value = choice.mode, choice.frame, choice.value
    current, recent = public.current.get(slot, EMPTY), public.recent.get(slot, EMPTY)
    known = public.mentions.get(slot, EMPTY)
    stamp = public.created.get(frame, -1)
    paid = response is not None and address == (frame, slot)
    return {f'slot={slot}': 1, f'mode={mode}': 1, f'slot={slot}/mode={mode}': 1,
            'frame_present': bool(frame), 'recency': 1./(public.key[1]-stamp) if frame else 0.,
            'source_text_cosine': public.similarity.get(frame, 0.), 'value_empty': not value,
            'more_than_one_value': len(value) > 1 and not paid, 'has_current': bool(current),
            'matches_current': bool(current) and current == value, 'matches_recent': bool(recent) and recent == value,
            'matches_public_act': bool(known) and known == value,
            'matches_cue': any(link.cues.get(slot) == value for link in public.links) and bool(value),
            'source_is_latest': bool(frame) and frame == public.frames[-1],
            'same_paid_frame': bool(frame) and address[0] == frame,
            'slot_is_paid': address[1] == slot, 'actual_report': paid,
            'latest_utterance_has_link': bool(public.links)}


def materialize(slot, choice, address, response):
    return Choice(choice.mode, choice.frame, response) if address == (choice.frame, slot) and response is not None else choice


def slot_pool(base, address, response):
    if response is None:
        return base
    result = dict(base)
    f, s = address
    original = base.get(s, (Choice('clear', 0, EMPTY),))
    options = [materialize(s, x, address, response) for x in original]
    options.append(Choice('inform', f, response))
    result[s] = tuple(dict.fromkeys(options))
    return result


def link_features(public, link, frame, address, response):
    values = public.bank.get(frame, {})
    hit, size = 0, len(link.cues)
    for s, v in link.cues.items():
        use = response if response is not None and address == (frame, s) else values.get(s, EMPTY)
        hit += bool(set(v).intersection(use))
    return {f'act={link.action}': 1, 'null': frame == 0,
            'sim': public.similarity.get(frame, 0.), 'latest': frame == public.frames[-1],
            'recency': 1./(public.key[1]-public.created[frame]) if frame else 0.,
            'rank_distance': 1./(1+sum(f > frame for f in public.frames)) if frame else 0.,
            'cue_count': size, 'matched': hit, 'all_matched': size > 0 and size == hit,
            'fraction_matched': hit/max(size, 1), 'same_paid_frame': frame == address[0],
            'raw_paid_cue_match': response is not None and frame == address[0]
            and bool(set(response).intersection(link.cues.get(address[1], EMPTY))),
            f'act={link.action}/nonnull': frame != 0,
            'more_than_one_link': len(public.links) > 1}


def table(public, base, address, response, slot_model, link_model):
    pool = slot_pool(base, address, response)
    features = [slot_features(public, s, opt, address, response) for s, opts in pool.items() for opt in opts]
    state = dict(zip(pool, np.split(logits(slot_model, features), np.cumsum([len(p) for p in pool.values()])[:-1]),
                     strict=True)) if features else {}
    sources = (0, *public.frames)
    link_rows = [[link_features(public, stub, f, address, response) for f in sources] for stub in public.links]
    link_scores = logits(link_model, [row for rows in link_rows for row in rows]).reshape(len(link_rows), len(sources)) \
        if link_rows else np.empty((0, len(sources)))
    witnesses = {}
    for i, rows in enumerate(link_rows):
        winners = [f for f, row in zip(sources, rows, strict=True) if f and row['all_matched']]
        if len(winners) == 1:
            f, = winners
            witnesses[i] = f
    return pool, state, sources, link_scores, witnesses


def decode(public, prepared, *, rules, closed):
    pool, scores, frames, ref_scores, witnesses = prepared
    attach = 0 if len(public.links) == 1 and public.links[0].action == 'switch_frame' else None
    if rules:
        ref_scores = ref_scores.copy()
        for i, f in witnesses.items():
            ref_scores[i, frames.index(f)] += 1.
        witness = witnesses.get(attach)
        if witness is not None:
            scores = {s: v + np.asarray([.5*(o.frame == witness) for o in pool[s]]) for s, v in scores.items()}
    refs = [frames[i] for i in ref_scores.argmax(axis=1)]
    if not closed:
        return {s: p[int(scores[s].argmax())] for s, p in pool.items()}, tuple(refs)

    # Solve exactly for a single inherited frame. The local WRITE/CLEAR choices
    # are shared by all hypotheses. One explicit frame switch shares its ID.
    utility = dict.fromkeys(frames, 0.)
    for s, choices in pool.items():
        scores_s = scores[s]
        best_local = max(v for o, v in zip(choices, scores_s, strict=True) if o.frame == 0)
        best = {}
        for o, v in zip(choices, scores_s, strict=True):
            if o.frame:
                best[o.frame] = max(best.get(o.frame, best_local), v)
        for f, v in best.items():
            utility[f] += v-best_local
    if attach is not None:
        common = ref_scores[attach]
        top = float(common.max())
        for i, f in enumerate(frames):
            if f:
                utility[f] += float(common[i])-top
    anchor = max(frames, key=utility.__getitem__)
    if attach is not None and anchor:
        refs[attach] = anchor
    plan = {s: max((i for i, opt in enumerate(opts) if opt.frame in (0, anchor)),
                   key=scores[s].__getitem__) for s, opts in pool.items()}
    return {s: pool[s][i] for s, i in plan.items()}, tuple(refs)


def gate_rows(public, start, pool, pca_features, pointer_scores):
    rows = []
    for s, opts in pool.items():
        initial = start.get(s, Choice('clear', 0, EMPTY))
        row = {f'slot={s}': 1, 'start_empty': not initial.value, 'bound': bool(initial.frame),
               'has_act': bool(public.current.get(s)), 'has_link': bool(public.links),
               **pca_features}
        for mode in MODES[1:]:
            matching = [v for v, opt in zip(pointer_scores[s], opts, strict=True) if opt.mode == mode]
            if matching:
                row[f'best={mode}'] = max(matching)
        rows.append(row)
    return rows


def fit(samples, vocabulary):
    state_x, state_y, link_x, link_y = [], [], [], []
    for public, address, response, (state, refs) in samples:
        pool = slot_pool(prior_options(public, vocabulary), address, response)
        for s, choices in pool.items():
            want = state.get(s, EMPTY)
            state_x.extend(slot_features(public, s, p, address, response) for p in choices)
            state_y.extend(p.value == want for p in choices)
        for link, true in zip(public.links, refs, strict=True):
            for f in (0, *public.frames):
                link_x.append(link_features(public, link, f, address, response))
                link_y.append(f == true)
    state_model = logit_fit(state_x, state_y, balance='balanced')
    link_model = logit_fit(link_x, link_y, balance='balanced')
    del state_x, state_y, link_x, link_y
    pca = PCA(n_components=24, svd_solver='randomized', random_state=737)
    reduced = pca.fit_transform(np.stack([p.embedding for p, *_ in samples]))
    gate_x, gate_y = [], []
    for (public, address, response, (state, _)), embedding in zip(samples, reduced, strict=True):
        base = prior_options(public, vocabulary)
        start, _ = decode(public, table(public, base, address, None, state_model, link_model), rules=True, closed=True)
        pool, scores, *_ = table(public, base, address, response, state_model, link_model)
        rows = gate_rows(public, start, pool, {f'mpnet_{i}': x for i, x in enumerate(embedding)}, scores)
        for (s, choices), row in zip(pool.items(), rows, strict=True):
            want = state.get(s, EMPTY)
            initial = materialize(s, start.get(s, Choice('clear', 0, EMPTY)), address, response)
            allowed = {p.mode for p in choices if p.value == want}
            if initial.value == want:
                allowed.add('keep')
            if allowed:
                gate_x.append(row)
                gate_y.append(next(m for m in MODES if m in allowed))
    if set(gate_y) != set(MODES):
        raise ValueError('Native TripPy requires training examples for all five gates')
    gate_model = logit_fit(gate_x, gate_y, c=8., balance='balanced')
    return Decoder(state_model, link_model, gate_model, pca), {
        'state_pointer_iterations': state_model[1].n_iter_.tolist(),
        'link_pointer_iterations': link_model[1].n_iter_.tolist(),
        'trippy_gate_iterations': gate_model[1].n_iter_.tolist(),
        'gate_targets': {m: gate_y.count(m) for m in MODES},
        'link_targets': sum(len(y[1]) for *_, y in samples),
    }


def trippy(public, prepared, start, address, response, model, pca_features):
    pool, scores, sources, ref_scores, _ = prepared
    if not pool:
        return {}, tuple(sources[i] for i in ref_scores.argmax(axis=1))
    gates = logits(model.gate, gate_rows(public, start, pool, pca_features, scores))
    classes = model.gate[1].classes_
    result = {}
    for (s, options), gate in zip(pool.items(), gates, strict=True):
        first = materialize(s, start.get(s, Choice('clear', 0, EMPTY)), address, response)
        available = {o.mode for o in options} | {'keep'}
        mode = max((m for m, v in zip(classes, gate, strict=True) if m in available),
                   key=dict(zip(classes, gate, strict=True)).__getitem__)
        if mode == 'keep':
            result[s] = first
        else:
            i = max((i for i, o in enumerate(options) if o.mode == mode), key=scores[s].__getitem__)
            result[s] = options[i]
    return result, tuple(sources[i] for i in ref_scores.argmax(axis=1))


def predict(public, address, vocabulary, model):
    base = prior_options(public, vocabulary)
    start, original_refs = decode(public, table(public, base, address, None, model.slot, model.link),
                                  rules=True, closed=True)
    embedding, = model.pca.transform(public.embedding[None, :])
    pca_features = {f'mpnet_{i}': x for i, x in enumerate(embedding)}
    _, slot = address
    significant = {EMPTY, *(c.value for c in base.get(slot, ())), public.current.get(slot, EMPTY),
                   public.recent.get(slot, EMPTY), public.mentions.get(slot, EMPTY),
                   *(link.cues.get(slot, EMPTY) for link in public.links)}
    cue_tokens = set().union(*(link.cues.get(slot, ()) for link in public.links))
    # All unrecognized reports give identical scoring features except whether
    # they intersect a public reference cue. One symbolic output per signature.
    def signature(value):
        return value if value in significant else (OTHER, tuple(sorted(set(value) & cue_tokens)))

    def respond(representative):
        prepared = table(public, base, address, representative, model.slot, model.link)
        arms = {name: decode(public, prepared, rules=rules, closed=closed)
                for name, (rules, closed) in zip(CELLS, ((False, False), (False, True), (True, False), (True, True)),
                                                  strict=True)}
        arms['fixed_plan'] = ({s: materialize(s, p, address, representative) for s, p in start.items()}, original_refs)
        arms['trippy_mpnet'] = trippy(public, prepared, start, address, representative, model, pca_features)
        return arms

    return signature, respond
