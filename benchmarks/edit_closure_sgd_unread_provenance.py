"""Propose scoped removal of unread counts copied from a different quantity."""

import re

from . import edit_closure_sgd_count_revisions as revisions
from . import edit_closure_sgd_quantity_scope as scope
from .edit_closure_dialogue import TOKEN


# Prefer the smaller intervention when alternatives tie on the training screen.
MODES = {'recent_request': 2, 'persistent_confirmed_recap': None, 'persistent_request': None}
earlier, persistent = revisions.earlier, revisions.persistent
number = revisions.numeric
_NEW_REQUEST = re.compile(r'\band\s+(?=(?:i|we)\s+(?:want|need|would|will|have)\b)')


def proposals(dialogue, turn, legal_addresses):
    """Use public units and the visible address menu, with no history payloads."""
    if not 0 <= turn < len(dialogue.turns):
        raise ValueError('Count provenance requires a valid visible turn')
    names = earlier.unit_names(dialogue)
    typed = [(i, name, domain, unit) for i, (name, domain, unit) in
             enumerate(zip(dialogue.slots, dialogue.domains, names, strict=True))
             if unit and name in persistent._ARCHIVE_SLOTS]
    readable = {slot for slot, _ in legal_addresses}
    if len(typed) < 2 or all(i in readable for i, *_ in typed):
        return {m: [] for m in MODES}

    statement_units = frozenset().union(*(unit for *_, unit in typed))
    owned, confirmed, foreign = set(), set(), {}
    for stamp, line in enumerate(dialogue.turns[:turn + 1]):
        user = scope.normalize_intent(line.user)
        system = revisions.preference.normalize(line.system)
        reset = number.RESET.search(user) or revisions.preference.REOPEN.search(user)
        if reset:
            owned.clear()
            confirmed.clear()
            foreign.clear()
            user, system = user[reset.end():].lstrip(' .,!;'), ''
        utterances = tuple(persistent.clauses(_NEW_REQUEST.sub('; ', user)))
        system_words = set(TOKEN.findall(system))
        asked = [i for i, _, _, unit in typed if unit & system_words]
        bare_reply = earlier.BARE_COUNT.fullmatch(user) and '?' in system and earlier.ASK_COUNT.search(system)
        assent = earlier.ACCEPTANCE.search(user) and not earlier.REVISION.search(user)
        recap = earlier.RECAP.search(system) and not earlier.DETAIL.search(system)
        transaction = earlier.TRANSACTION.search(system)
        for i, name, domain, unit in typed:
            for clause, ending in utterances:
                known, value = revisions.user_event(clause, ending, domain, unit, name, statement_units)
                if known:
                    owned.add(i)
                    if value is not None:
                        foreign[i, domain[value]] = stamp
                if not persistent._INFO.search(clause) and earlier.recap_count(clause, domain, unit, name)[0]:
                    # A possible same-unit mention makes erasure unsafe even without a parsed request.
                    owned.add(i)
            if bare_reply and asked == [i]:
                owned.add(i)
            if assent and recap and earlier.recap_count(system, domain, unit, name)[0]:
                confirmed.add(i)
                if transaction:
                    owned.add(i)

    edits = {m: [] for m in MODES}
    for i, _, domain, _ in typed:
        if i in readable or i in owned:
            continue
        for mode, horizon in MODES.items():
            if mode == 'persistent_confirmed_recap' and i in confirmed:
                continue
            other_values = {val for (slot, val), stamp in foreign.items() if i != slot and
                            (horizon is None or turn - stamp <= horizon)}
            matched = tuple(j for j, value in enumerate(domain[2:], 2) if value in other_values)
            if matched:
                edits[mode].append(earlier.Edit(i, 0, matched, mode, turn))
    return edits
