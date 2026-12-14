"""Screen shared numeric evidence and forecast the utility of complete response tables."""

import re

import numpy as np

from benchmarks.edit_closure_dialogue import TOKEN
from benchmarks.edit_closure_noisy_dialogue import SCENARIOS
from benchmarks import edit_closure_sgd_argument_ownership as owners
from benchmarks import edit_closure_sgd_unread_commitment as unread


STRICT, TYPED, BOUND = 'empty_first', 'empty_top_two_with_other_unit', 'unbound_value_from_other_unit'
MODES = (STRICT, TYPED, BOUND)
ADDITIONAL = {'number_checked_bags': {'checked', 'checking', 'check', 'items', 'item', 'carryon'},
              'passengers': {'traveler', 'travelers', 'traveller', 'travellers', 'children', 'child'}}
OTHER_COUNT = re.compile(r'\b('+owners.NUMERAL+r')\s+(?:days?|nights?|hours?|minutes?|stars?|layovers?)\b')
EPS = 1e-12
IID25 = next(i for i, (name, _, _) in enumerate(SCENARIOS) if name == 'iid25')


def proposals(dialogue, prefix, menu):
    units = [words | owners.UNITS.get(slot, set()) | ADDITIONAL.get(slot, set())
             for slot, words in zip(dialogue.slots, unread.unit_names(dialogue), strict=True)]
    history = dialogue.turns[:prefix.turn+1]
    messages = tuple(unread.preference.normalize(text) for row in history for text in (row.user, row.system))
    words = {w for text in messages for w in TOKEN.findall(text)}
    logged = {i for i, _ in menu} | {i for row in history for i in row.earlier_call}
    modes = {mode: [] for mode in MODES}
    unrelated = {unread.number.CARDINALS.get(value, value) for line in messages for value in OTHER_COUNT.findall(line)}
    bound, licensed = {}, set()
    for i, (slot, domain, names) in enumerate(zip(dialogue.slots, dialogue.domains, units, strict=True)):
        if not names:
            continue
        for line in messages:
            present, value = unread.recap_count(line, domain, names, slot)
            if present:
                licensed.add(i)
            if value is not None:
                bound.setdefault(i, set()).add(domain[value])
        unit = '|'.join(re.escape(name) for name in sorted(names))
        if any(re.search(r'\b(?:a|an|one) (?:'+unit+r')\b', line) for line in messages):
            licensed.add(i)
        if any('?' in row.system and unread.ASK_COUNT.search(unread.preference.normalize(row.system))
               and names.intersection(TOKEN.findall(unread.preference.normalize(row.system)))
               and unread.NUMERAL.search(unread.preference.normalize(row.user)) for row in history):
            licensed.add(i)
    for i, (slot, domain, allowed_words, posterior) in enumerate(
            zip(dialogue.slots, dialogue.domains, units, prefix.posterior, strict=True)):
        if i in logged or slot not in owners.COUNT_SLOTS:
            continue
        values = tuple(j for j, v in enumerate(domain[2:], 2) if v.isdecimal() and int(v) > 0)
        if not values or not allowed_words:
            continue
        ranks = np.argsort(-posterior, kind='stable')
        other_counts = unrelated.union(*(v for j, v in bound.items() if j != i))
        if not allowed_words & words:
            edit = unread.Edit(i, 0, values, 'unsupported_numeric_slot', prefix.turn)
            if ranks[0] == 0:
                modes[STRICT].append(edit)
            if 0 in ranks[:2] and other_counts:
                modes[TYPED].append(edit)
        contradicted = tuple(j for j in values if domain[j] in other_counts)
        if i not in licensed and 0 in ranks[:2] and contradicted:
            modes[BOUND].append(unread.Edit(i, 0, contradicted, 'numeric_value_owned_by_another_unit', prefix.turn))
    return modes


def forecast(tables, grid, prefix):
    """Use causal slot priors and the archived overwrite and observation channels."""
    forecasts = []
    for (paid, (_, prior, keep, writes)), table in zip(prefix.anchors, tables, strict=True):
        states = grid[table]
        names = np.asarray(prior[2:])
        clean = np.diag(names)
        replacement = np.broadcast_to(names/len(names), clean.shape)
        rotation = np.roll(clean, 1, axis=0)
        other = np.ones(len(states))
        for slot, p in enumerate(prefix.posterior):
            if slot != paid:
                other *= p[states[:, slot]]
        scores = []
        for _, rate, kind in SCENARIOS:
            emission = (1.-rate)*clean + rate*(rotation if kind == 'shift' else replacement)
            joint = np.outer(emission.sum(axis=1), writes)
            joint[:, 2:] += keep*emission
            scores.append(float(other @ joint[np.arange(len(states)), states[:, paid]]))
        forecasts.append(scores)
    return np.asarray(forecasts)


def choose(scores, incumbent, margin):
    """Require positive forecast gain at the original margin and no channel loss."""
    gain = scores - scores[incumbent]
    safe = (gain >= -EPS).all(axis=1)
    proposed = int(np.argmax(np.where(safe, gain[:, IID25], -np.inf)))
    return proposed if gain[proposed, IID25] > margin+EPS else incumbent
