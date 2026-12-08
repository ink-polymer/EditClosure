"""Measure response stability separately under lexical and uniform observations."""

from collections import Counter

import numpy as np


def distribution(predictions, names, weights):
    mass = Counter()
    for name, weight in zip(names, weights, strict=True):
        mass[predictions[name]] += float(weight)
    return mass


def response_laws(predictions, names, lexical, nominated=None):
    names = tuple(names)
    if predictions.keys() != set(names) | ({nominated} if nominated is not None else set()):
        raise ValueError('A public decoder table omitted or repeated a replacement value')
    clean = (Counter({predictions[nominated]: 1.}) if nominated is not None
             else distribution(predictions, names, lexical))
    noisy = distribution(predictions, names, np.full(len(names), 1./len(names)))
    return clean, noisy


def same_mass(left, right):
    return sum(mass*right.get(state, 0.) for state, mass in left.items())


def marginals(law):
    states, copy = Counter(), Counter()
    for (state, signature), prob in law.items():
        states[state] += prob
        copy[signature] += prob
    return states, copy


def combine(laws, fields, candidates):
    """Give each venue domain equal weight even if it has many old addresses."""
    domains = Counter(fields[i][0] for i in candidates)
    result = Counter()
    for i in candidates:
        scale = 1./(len(domains)*domains[fields[i][0]])
        for state, mass in laws[i].items():
            result[state] += scale*mass
    return result


def features(tables, fields, incumbent, witnessed):
    if len(tables) != len(fields) or len(fields) < 2 or len(witnessed) != len(fields):
        raise ValueError('Response stability requires the original legal address menu')
    clean = [law[0] for law in tables]
    fallback = marginals(clean[incumbent])[0]
    rows = []
    for i, (a, b) in enumerate(tables):
        peers = [j for j, key in enumerate(fields) if key[0] != fields[i][0]]
        if not peers:
            peers = [j for j in range(len(fields)) if i != j]
        target = combine(clean, fields, peers)
        a_state, a_copy = marginals(a)
        b_state, b_copy = marginals(b)
        peer_state, peer_copy = marginals(target)
        rows.append([same_mass(a_state, peer_state), same_mass(b_state, peer_state),
                     same_mass(a_copy, peer_copy), same_mass(b_copy, peer_copy),
                     same_mass(a_state, fallback), same_mass(b_state, fallback),
                     same_mass(a_state, b_state), same_mass(a_copy, b_copy),
                     max(a_state.values()), max(b_state.values()), float(witnessed[i])])
    return np.asarray(rows)
