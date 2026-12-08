"""Response-aware state ranking over the fixed Frames candidate menu."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from functools import partial

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import edit_closure_frames_model as base
from . import edit_closure_frames_native as native
from . import edit_closure_frames_source_rank as references
from . import edit_closure_frames_switch as switch


@dataclass(frozen=True)
class Ranker:
    slots: dict
    model: HistGradientBoostingClassifier


def context(public, address, response, reference_model):
    ids = (0, *public.frames)
    links = references.scores(reference_model, public, address, response)
    historical_schema = defaultdict(set)
    for f, slot in public.menu:
        historical_schema[f].add(slot)
    heads = [ids[i] for i in links.argmax(axis=1)]
    agreements = Counter(heads)
    best = native.majority_anchor(public)
    for link, f in zip(public.links, heads, strict=True):
        if f and link.action == 'switch_frame':
            best = f
            break
    margins = np.max(links, axis=1, keepdims=True)-links if len(public.links) else links
    ref_gap = dict(zip(ids, margins.min(axis=0), strict=True)) if len(public.links) else {}
    return ids, links, historical_schema, agreements, best, ref_gap


def options(public, q, response, pool, slot_ids, ctx):
    _, _, schema, agreements, anchor, gap = ctx
    before = public.bank.get(q[0], {}).get(q[1], native.EMPTY)
    latest = public.frames[-1]
    result = []
    for slot, choices in pool.items():
        known = public.mentions.get(slot, native.EMPTY)
        current = public.current.get(slot, native.EMPTY)
        previous = public.recent.get(slot, native.EMPTY)
        local = {c.value for c in choices if not c.frame}
        counts = Counter(c.value for c in choices if c.frame)
        anchor_value = (response if q == (anchor, slot) and response is not None else
                        public.bank.get(anchor, {}).get(slot, native.EMPTY))
        cue_values = {v for link in public.links for v in link.cues.get(slot, ())}
        for opt in choices:
            f, value = opt.frame, opt.value
            paid = q == (f, slot) and response is not None
            result.append([
                slot_ids.get(slot, len(slot_ids)), native.MODES.index(opt.mode), bool(f), not value,
                0 if paid else min(len(value), 3), len(public.current), len(public.links),
                len(public.frames), public.key[1], len(choices), len(counts),
                counts[value], value in local, bool(known), bool(value) and known == value,
                bool(current), bool(value) and value == current,
                bool(previous), bool(value) and value == previous,
                slot in schema[anchor], bool(value) and anchor_value == value, len(schema[anchor]),
                bool(value) and bool(cue_values.intersection(value)), bool(cue_values),
                f == anchor, f == latest, f == q[0], agreements[f], gap.get(f, 0.),
                public.similarity.get(f, 0.), (public.key[1]-public.created[f]) if f else 0.,
                len(schema[f]), switch.pure_switch(public), any(l.action == 'switch_frame' for l in public.links),
                paid, q[1] == slot, response is not None, paid and response == before,
                paid and bool(known) and response == known,
                paid and response in local,
            ])
    return np.asarray(result, dtype=np.float32)


def fit_ranker(samples, vocabulary, reference_model):
    slot_ids = {slot: i for i, slot in enumerate(vocabulary)}
    features, targets, weights = [], [], []
    for public, q, report, (state, _) in samples:
        base_pool = base.prior_options(public, vocabulary)
        alphabet = vocabulary.get(q[1], (native.EMPTY,))
        index = int.from_bytes(sha256(f'{public.key}/noise-fit'.encode()).digest()[:4], 'little')
        other = alphabet[index % len(alphabet)]
        for response, mass in ((None, .5), (report, .375), (other, .125)):
            pool = base.slot_pool(base_pool, q, response)
            ctx = context(public, q, response, reference_model)
            if not pool:
                continue
            features.append(options(public, q, response, pool, slot_ids, ctx))
            covered = all(any(o.value == value for o in pool.get(s, ())) for s, value in state.items())
            for s, choices in pool.items():
                truth = state.get(s, native.EMPTY)
                copies = Counter(o.value for o in choices)
                for opt in choices:
                    targets.append(opt.value == truth)
                    # Repeated aliases do not get repeated mass. Complete
                    # candidate sets matter more for exact-state decisions.
                    weights.append(mass*(1.5 if covered else 1.)/(len(copies)*copies[opt.value]))
    fit = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=.12, max_leaf_nodes=31, min_samples_leaf=22,
        l2_regularization=1., categorical_features=[0, 1], random_state=737, early_stopping=False)
    fit.fit(np.concatenate(features), targets, sample_weight=weights)
    return Ranker(slot_ids, fit), {'option_rows': len(targets), 'positive_options': sum(targets),
                                   'trees': fit.n_iter_, 'regimes': ['no_read', 'factual', 'uniform']}


def table(public, base_pool, q, response, ranker, source):
    pool = base.slot_pool(base_pool, q, response)
    ctx = context(public, q, response, source)
    ids, links, *_ = ctx
    if pool:
        logits = ranker.model.decision_function(options(public, q, response, pool, ranker.slots, ctx))
        scores = dict(zip(pool, np.split(logits, np.cumsum([len(c) for c in pool.values()])[:-1]), strict=True))
    else:
        scores = {}
    witnesses = {}
    for i, link in enumerate(public.links):
        matches = [f for f in public.frames if base.link_features(public, link, f, q, response)['all_matched']]
        if len(matches) == 1:
            witnesses[i] = matches[0]
    return pool, scores, ids, links, witnesses


def signature(public, q, base_pool):
    """All response-dependent input features are covered by this partition."""
    s = q[1]
    exact = {native.EMPTY, *(c.value for c in base_pool.get(s, ())), public.current.get(s, native.EMPTY),
             public.recent.get(s, native.EMPTY), public.mentions.get(s, native.EMPTY),
             public.bank[q[0]].get(s, native.EMPTY), *(l.cues.get(s, native.EMPTY) for l in public.links)}
    tokens = set().union(*(l.cues.get(s, ()) for l in public.links))
    return lambda value: value if value in exact else (native.OTHER, tuple(sorted(set(value) & tokens)))
