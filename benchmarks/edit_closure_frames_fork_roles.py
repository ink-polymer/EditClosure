"""Rank historical Frames by what changed when a public offer forked."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import re

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.feature_extraction import DictVectorizer


INTENTS = {
    'change': r'\b(instead|change|what if|how about|rather|upgrade|different|another|other|else)\b',
    'return': r'\b(original|earlier|back|previous|before|first|again|stick|initial)\b',
    'accept': r"\b(book|reserve|choose|take|prefer|go with|sounds good|like the)\b",
    'contrast': r'\b(compare|both|each|all|between|their|differences|side by side)\b',
    'price': r'\b(cost|price|cheaper|budget|expensive|cheapest)\b',
    'current': r'\b(this|that|it|last|latter|second)\b',
}
FAMILIES = {
    'location': ('or_city', 'dst_city', 'country'),
    'dates': ('str_date', 'end_date', 'duration', 'min_duration', 'max_duration'),
    'party': ('n_adults', 'n_children'),
    'lodging': ('name', 'category', 'gst_rating', 'breakfast', 'wifi', 'parking'),
    'flight': ('seat', 'flight', 'dep_time', 'arr_time', 'airline'),
    'cost': ('price', 'budget'),
}
FAMILY = {s: family for family, slots in FAMILIES.items() for s in slots}
NUMBERS = {k: str(i) for i, k in enumerate('zero one two three four five six seven eight nine ten'.split())}


@lru_cache(maxsize=32768)
def words(text):
    return ' ' + ' '.join(NUMBERS.get(w, w).removesuffix('.0') for w in
                         re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.casefold())) + ' '


@lru_cache(maxsize=65536)
def literal(token):
    neg, v = json.loads(token)
    return words(v) if not neg and isinstance(v, str) and v and v not in ('-1',) and not v.startswith('$') else ''


def mentioned(slot, values, text):
    for token in values:
        v = literal(token)
        if not v or v not in text:
            continue
        if not v.strip().isdigit():
            return True
        unit = {'category': 'star', 'duration': 'day', 'min_duration': 'day', 'max_duration': 'day',
                'n_adults': 'adult', 'n_children': 'child'}.get(slot)
        if (unit and v + unit in text) or (slot in ('price', 'budget') and len(v.strip()) >= 3):
            return True
    return False


def public_history(turns):
    # Snapshot IDs, parent pointers and slot *names* are public. All candidate
    # values below come from the resident public ledger, never the snapshots.
    history = {}
    for t, turn in enumerate(turns):
        schema = {f['frame_id']: set(f['info']) for f in turn['labels']['frames']}
        born = [f for f in turn['labels']['frames'] if f['frame_id'] not in history]
        for j, f in enumerate(born):
            source, parent = f['frame_id'], f['frame_parent_id']
            history[source] = (t, turn['author'], j, len(born), parent,
                               schema[source] - schema.get(parent, set()))
    return history


def path(source, history):
    route = []
    while source:
        if source in route:
            raise ValueError('Cyclic frame parent pointers')
        route.append(source)
        source = history[source][4]
    return route


def role(source, start, history):
    if source == start:
        return 'incumbent'
    if not source or not start:
        return 'null_pair'
    a, b = path(source, history), path(start, history)
    if source in b:
        return 'parent' if b[1] == source else 'ancestor'
    if start in a:
        return 'child' if a[1] == start else 'descendant'
    return 'sibling' if len(a) > 1 and len(b) > 1 and a[1] == b[1] else 'other'


@dataclass
class Position:
    key: tuple
    position: int
    rotation: int
    ids: tuple
    target: int
    start: int
    action: str
    prior: np.ndarray
    design: list


def designs(record, history, fold, labels):
    frame, _, _, (events, parents) = record
    pub = frame.original[0][0]
    ids = tuple(frame.original[2][1][2])
    d, t = pub.key
    now, previous = words(pub.text), words(pub.previous_text)
    # history is indexed up front, but only entries in the currently visible
    # menu can be accessed and each birth is checked against the query time.
    visible = {f: history[f] for f in pub.frames}
    assert all(v[0] < t and v[4] == parents.get(f) for f, v in visible.items())
    written = defaultdict(dict)
    for s, log in events.items():
        for e in log:
            assert e.turn < t
            if e.destination:
                written[e.destination][s] = e.value
    banks = {f: {**pub.bank.get(f, {}), **written[f]} for f in ids}
    counts = Counter((s, val) for f in pub.frames for s, val in banks[f].items())
    goals = [k for k, expr in INTENTS.items() if re.search(expr, pub.text)]
    latest = max(v[0] for v in visible.values())
    groups = defaultdict(list)
    for i, link in enumerate(pub.links):
        groups[link.action].append(i)
    out = []
    for i, (link, p, start, y) in enumerate(zip(pub.links, frame.ordering[1],
            frame.original[2][2][True][1], labels, strict=True)):
        acts = groups[link.action]
        pos = acts.index(i)
        matrices = []
        for f in ids:
            rel = role(f, start, visible)
            flags = {f'relation/{rel}': 1., 'null': float(not f)}
            if f:
                birth, speaker, j, n, parent, added = visible[f]
                flags.update({f'born/{speaker}': 1., 'latest': birth == latest, 'cohort': n > 1,
                              'creation_recency': 1 / (t - birth), 'position': (j + .5) / n,
                              'first_sibling': j == 0, 'last_sibling': j == n - 1,
                              'order_agrees': len(acts) == n and j == pos,
                              'order_distance': abs((j + .5) / n - (pos + .5) / len(acts)),
                              'similarity': pub.similarity.get(f, 0.)})
                for s in added:
                    flags['introduced/' + FAMILY.get(s, 'other')] = 1.
                parent_bank, base_bank = banks.get(parent, {}), banks.get(start, {})
                for s, v in banks[f].items():
                    if not v:
                        continue
                    family = FAMILY.get(s, 'other')
                    at_fork = parent_bank.get(s) != v
                    contrast = base_bank.get(s) != v
                    typed = bool(set(v) & set(link.cues.get(s, ())))
                    now_match = mentioned(s, v, now)
                    old_match = mentioned(s, v, previous)
                    for tag, present in (('fork', at_fork), ('differs', contrast), ('text', now_match),
                            ('reply', old_match), ('typed', typed), ('fork_text', at_fork and now_match),
                            ('alternative_text', contrast and now_match),
                            ('alternative_cue', contrast and typed), ('reply_only', old_match and not now_match),
                            ('unique_text', counts[s, v] == 1 and now_match)):
                        if present:
                            flags[f'{tag}/{family}'] = 1.
                    if at_fork and (s in pub.current or s in link.cues):
                        flags['edits_same_dimension/' + family] = 1.
            xs = {k: float(v) for k, v in flags.items() if v}
            # Structural roles mean different things for a new search and a
            # return to a quoted offer. Learn these interactions only on training dialogues.
            for prefix in [link.action, *goals]:
                xs.update({prefix + '/' + k: float(v) for k, v in flags.items() if v})
            matrices.append(xs)
        prior = np.asarray(p, dtype=float)
        out.append(Position((d, t), i, fold, ids, ids.index(y), ids.index(start), link.action,
                            prior, matrices))
    return out


def fit(rows):
    vec = DictVectorizer()
    x = vec.fit_transform([a for r in rows for a in r.design]).tocsr()
    sizes = np.array([len(r.ids) for r in rows])
    offsets = np.r_[0, np.cumsum(sizes)[:-1]]
    idx = np.repeat(np.arange(len(rows)), sizes)
    y = offsets + [r.target for r in rows]
    logp = np.log(np.maximum(np.concatenate([r.prior for r in rows]), 1e-25))
    def objective(w):
        s = logp + x @ w
        m = np.maximum.reduceat(s, offsets)
        ex = np.exp(s - m[idx])
        den = np.add.reduceat(ex, offsets)
        probs = ex / den[idx]
        probs[y] -= 1.
        return (m + np.log(den) - s[y]).sum() + 5 * (w @ w), x.T @ probs + 10 * w
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'maxiter': 400, 'ftol': 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    return vec, result.x


def corrections(model, rows):
    vec, w = model
    return [vec.transform(r.design) @ w for r in rows]


def crossfit(rows):
    blocks = [[r for r in rows if r.rotation == k] for k in range(3)]
    singles = [fit(block) for block in blocks]
    results, models = {}, {}
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        training = blocks[a] + blocks[b]
        assert {r.key[0] for r in training}.isdisjoint(r.key[0] for r in blocks[k])
        cross = corrections(singles[b], blocks[a]) + corrections(singles[a], blocks[b])
        pairs = [(np.log(np.maximum(r.prior, 1e-25)), z, r.target) for r, z in zip(training, cross, strict=True)]
        def loss(t):
            return sum(logsumexp(p + t*z) - p[j] - t*z[j] for p, z, j in pairs)
        opt = minimize_scalar(loss, bounds=(0., 1.), method='bounded')
        weight = min((0., float(opt.x), 1.), key=loss)
        head = fit(training)
        models[k] = head, weight
        for r, change in zip(blocks[k], corrections(head, blocks[k]), strict=True):
            results[r.key, r.position] = softmax(np.log(np.maximum(r.prior, 1e-25)) + weight*change)
    return models, results
