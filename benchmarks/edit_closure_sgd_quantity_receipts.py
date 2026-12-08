"""Link an explicit quantity to a later public API field identifier."""

from dataclasses import replace
import re

from . import edit_closure_sgd_booking_receipts as booking
from . import edit_closure_sgd_count_revisions as revisions


WINDOWS = {'one_round': 1, 'two_rounds': 2, 'three_rounds': 3}
_NUMBER = r'\d+|'+'|'.join(revisions.numeric.CARDINALS)
_SEATS = re.compile(r'\b(?:(?:i|we) (?:need|want|would like)|(?:please )?'
                    r'(?:find|book|reserve|get)(?: (?:me|us))?)\s+('
                    +_NUMBER+r')\s+(?:(?:one[- ]way|round[- ]trip)\s+)?(?:flight\s+)?(?:tickets?|seats?)\b', re.I)
_BLOCK = re.compile(r'\b(?:no|not|never|rather than|instead of|if|unless|or)\b', re.I)
_SPLIT = re.compile(r'(?<=[.?!;])')
_SOURCES = {'explicit_user', 'explicit_answer', 'accepted_recap'}
_COUNTED = revisions.earlier.TRANSACTION_SLOTS | revisions.earlier.OTHER_QUANTITIES


def quantity_prefix(dialogue, turn):
    if not dialogue.service.startswith('Flights_') or 'passengers' not in dialogue.slots:
        return dialogue
    turns = []
    for line in dialogue.turns[:turn+1]:
        user = revisions.preference.normalize(line.user)
        normalized = ' '.join(_SEATS.sub(r'I need \1 passengers', part) if not _BLOCK.search(part) else part
                              for part in _SPLIT.split(user))
        turns.append(replace(line, user=normalized))
    return replace(dialogue, turns=tuple(turns))


def evidence(dialogue, turn, history):
    """Bind a receipt from earlier intent, and keep only still-active terminal claims."""
    scoped = [(i, stamp) for i, stamp in history if 0 < stamp <= turn and dialogue.slots[i] in _COUNTED]
    if not scoped:
        return dict.fromkeys(WINDOWS, ({}, {}))
    public = quantity_prefix(dialogue, turn)
    current = revisions.trace(public, turn)[1]
    active_before = {stamp: revisions.trace(public, stamp-1)[1] for stamp in {t for _, t in scoped}}
    proposed = {(i, t): fact for i, t in scoped if (fact := active_before[t].get(i)) and fact.source in _SOURCES}
    result = {}
    for name, window in WINDOWS.items():
        receipts = {q: fact.value for q, fact in proposed.items() if 0 < q[1]-fact.turn <= window}
        terminal = {i: current[i].value for i, stamp in receipts if i in current and current[i].value == receipts[i, stamp]}
        result[name] = terminal, receipts
    return result


def route(tables, grid, history, incumbent, margin, facts, prior):
    terminal, receipts = facts
    active, logged = prior
    if (not terminal or any(value not in (active[i] if isinstance(active[i], tuple) else (active[i],))
                            for i, value in terminal.items() if i in active)
            or any(value != logged[q] for q, value in receipts.items() if q in logged)):
        return incumbent, {}, {}
    claims, witnessed = active | terminal, logged | receipts
    return booking.decide(tables, grid, history, incumbent, margin, claims, witnessed), claims, witnessed
