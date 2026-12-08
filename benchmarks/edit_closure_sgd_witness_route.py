"""Certify an alternative one-read address from a publicly followed request."""

from dataclasses import replace
import re

import numpy as np

from . import edit_closure_sgd_boolean_evidence as boolean
from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_enum_commitment as enum
from . import edit_closure_sgd_preference_scope as preference
from .edit_closure_sgd_quantity_scope import normalize_intent
from .edit_closure_sgd_request_act import action_request


MODES = ('full', 'direct_logged', 'proposal_logged', 'proposal_exact', 'typed_polarity', 'typed_exact',
         'normalized_transaction', 'logged_transaction', 'confirmed_transaction')
_PROPOSAL = re.compile(r'(?:^|[,;])\s*(?:how|what) about\s+(?=(?:something|one|an?|the|more)\b)')


def witnesses(dialogue, turn):
    """Bind a Boolean polarity only when an ensuing API request exposes its slot key."""
    if not 0 <= turn < len(dialogue.turns):
        raise ValueError('The witness requires a visible prefix')
    anchors = boolean.concepts(dialogue)
    if not anchors:
        return {}, {}
    direct, expanded = {}, {}
    for stamp, item in enumerate(dialogue.turns[:turn+1]):
        user = preference.normalize(item.user)
        if boolean.RESET.search(user) or preference.REOPEN.search(user):
            direct.clear()
            expanded.clear()
            continue
        for retained in (direct, expanded):
            for slot, (value, at, followed) in retained.items():
                if not followed and 0 < stamp-at <= 2 and dialogue.slots[slot] in item.earlier_call:
                    retained[slot] = (value, at, True)

        explicit = boolean.assertions(user, anchors)
        alternatives = {}
        for sentence in boolean.CLAUSES.findall(user):
            proposal = _PROPOSAL.search(sentence)
            rewritten = ('i want '+sentence[proposal.end():].rstrip('.!?')) if proposal else action_request(
                sentence.strip().rstrip('.!?'))
            if rewritten:
                alternatives.update(boolean.assertions(rewritten, anchors))
        for slot, value in explicit.items():
            code = dialogue.domains[slot].index(str(value).lower())
            direct[slot] = expanded[slot] = (code, stamp, False)
        for slot, value in alternatives.items():
            if slot not in explicit:
                code = dialogue.domains[slot].index(str(value).lower())
                direct.pop(slot, None)
                expanded[slot] = (code, stamp, False)
    return ({i: v for i, (v, _, followed) in direct.items() if followed},
            {i: v for i, (v, _, followed) in expanded.items() if followed})


def allowed_states(coordinates, claims, *, exact):
    mask = np.ones(len(coordinates), dtype=bool)
    for slot, value in claims.items():
        column = coordinates[:, slot]
        mask &= (column == value) if exact else ((column <= 1) | (column == value))
    return mask


def request_values(dialogue, turn):
    """Compare general typed constraints with transaction-only corroboration."""
    _, active, _, _, _ = revisions.trace(dialogue, turn)
    values = {i: fact.value for i, fact in active.items()}
    classes = enum.commitments(dialogue, turn)['recap']
    values.update((i, v) for i, v in classes.items() if dialogue.slots[i] in revisions.earlier.PREFERENCE_SLOTS)
    logged, confirmed = transaction_values(dialogue, turn, active)
    utterances = tuple(normalize_intent(line.user) for line in dialogue.turns[:turn+1])
    if any(user != preference.normalize(line.user) for user, line in
           zip(utterances, dialogue.turns[:turn+1], strict=True)):
        visible = replace(dialogue, turns=tuple(replace(line, user=user) for user, line in
                                                zip(utterances, dialogue.turns[:turn+1], strict=True)))
        fixed = revisions.trace(visible, turn)[1]
        normalized, _ = transaction_values(visible, turn, fixed)
    else:
        normalized = logged
    return values, logged, confirmed, normalized


def transaction_values(dialogue, turn, active):
    logged, confirmed = {}, {}
    earlier = revisions.earlier
    names = earlier.unit_names(dialogue)
    for i, fact in active.items():
        name, domain = dialogue.slots[i], dialogue.domains[i]
        if name not in earlier.TRANSACTION_SLOTS:
            continue
        followed, agreement, contradicted = False, fact.source == 'accepted_recap', False
        for stamp, item in enumerate(dialogue.turns[fact.turn+1:turn+1], fact.turn+1):
            followed |= stamp-fact.turn <= 2 and name in item.earlier_call
            system = preference.normalize(item.system)
            user = preference.normalize(item.user)
            known, value = earlier.recap_count(system, domain, names[i], name)
            if known:
                contradicted = value != fact.value
                if contradicted:
                    agreement = False
                elif earlier.RECAP.search(system) and earlier.ACCEPTANCE.search(user) and not earlier.REVISION.search(user):
                    agreement = True
        if not contradicted:
            if followed:
                logged[i] = fact.value
            if agreement:
                confirmed[i] = fact.value
    return logged, confirmed


def constraints(dialogue, turn):
    direct, proposed = witnesses(dialogue, turn)
    values, logged, confirmed, normalized = request_values(dialogue, turn)
    typed = proposed | values
    return dict(zip(MODES, (({}, False), (direct, False), (proposed, False), (proposed, True),
                            (typed, False), (typed, True), (proposed | normalized, False), (proposed | logged, False),
                            (proposed | confirmed, False)), strict=True))


def choose(tables, states, reference, scopes, margin):
    """A switch must preserve every credible incumbent hit for any pair of receipts."""
    best = {m: (reference, margin) for m in MODES}
    fixed = tables[reference]
    for q, table in enumerate(tables):
        if q == reference or np.array_equal(fixed, table):
            continue
        pair = np.union1d(fixed, table)
        coordinates = states[pair]
        old_hits = fixed[:, None] == pair
        new_hits = table[:, None] == pair
        old_can_hit, new_must_hit = old_hits.any(axis=0), new_hits.all(axis=0)
        safe = ~old_can_hit | new_must_hit
        # Among safe addresses, rank by the average worst-case IID-25 gain.
        gain = .75*(new_must_hit.astype(int)-old_can_hit)+.25*(new_hits.mean(axis=0)-old_hits.mean(axis=0))
        for mode, (claims, exact) in scopes.items():
            if mode != 'full' and not claims:
                continue
            credible = allowed_states(coordinates, claims, exact=exact)
            if not credible.any() or not safe[credible].all():
                continue
            score = float(gain[credible].mean())
            if score > best[mode][1]:
                best[mode] = q, score
    return {m: choice[0] for m, choice in best.items()}
