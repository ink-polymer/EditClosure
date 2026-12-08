"""Let a current cabin waiver supersede an older uncommitted cabin quote."""

import re

from . import edit_closure_sgd_cabin_flexibility as flexible
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('inquiry_reply', 'uncommitted_quote')
commitment = flexible.cabin
inquiry = commitment.cabin
itinerary = flexible.itinerary
STATEMENT = re.compile(
    r"\b(?:it|this|that|the)(?: (?:flight|ticket|seat|fare|option|cabin|class))? "
    r"(?:is|was|will be|has)\b|\b(?:it|this|that)'s\b"
)


def proposals(dialogue, turn):
    """Index the concrete public values that were quoted without a commitment."""
    result = dict.fromkeys(MODES, ())
    anchor = flexible.proposals(dialogue, turn)['retain_flexible_cabin']
    if not anchor:
        return result
    waiver, = anchor
    if turn-waiver.stamp > 2:
        return result
    preference, enum = commitment.preference, commitment.enum
    schema = preference.schema(dialogue)[waiver.slot]
    _, labels, _ = schema
    concrete = {code: tokens for code, tokens in labels.items() if code != waiver.value}
    typed = {waiver.slot: schema}
    for line in dialogue.turns[waiver.stamp+1:turn+1]:
        user, system = map(preference.normalize, (line.user, line.system))
        if enum.confirmed(user, system, concrete):
            return result
    quoted, answered, accepted = set(), set(), set()
    pending = False
    for i, line in enumerate(dialogue.turns[:waiver.stamp+1]):
        user, system = map(preference.normalize, (line.user, line.system))
        if (enum.RESET.search(user) or preference.REOPEN.search(user) or commitment.REOPEN_BOOKING.search(user)
                or itinerary.OFF_TASK.search(user) or itinerary.OFF_TASK.search(system)):
            quoted.clear()
            answered.clear()
            accepted.clear()
            pending = False
            continue
        values = set()
        for clause in enum.CLAUSES.findall(system):
            if (not clause.rstrip().endswith('?') and STATEMENT.search(clause) and inquiry._CABIN.search(clause)
                    and not commitment.BLOCK.search(clause)):
                values.update(itinerary.positive_values(clause, concrete))
        if len(values) == 1:
            quoted.update(values)
            if pending:
                answered.update(values)
        if i < waiver.stamp:
            accepted.update(enum.explicit(user, concrete, True))
            accepted.update(enum.confirmed(user, system, concrete))
            if preference.turn_events(user, system, typed).get(waiver.slot) == 'concrete':
                accepted.update(itinerary.positive_values(user, concrete))
            if flexible.ACK.search(user) and flexible.OFFER.search(system):
                accepted.update(itinerary.positive_values(system, concrete))
        pending = any(clause.rstrip().endswith('?') and inquiry.inquiry(clause, concrete)
                      for clause in enum.CLAUSES.findall(user))
    for name, values in zip(MODES, (answered, quoted), strict=True):
        stale = tuple(sorted(values-accepted))
        if stale:
            result[name] = (Edit(waiver.slot, waiver.value, stale, name, waiver.stamp),)
    return result
