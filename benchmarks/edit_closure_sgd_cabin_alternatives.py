"""Retain an explicitly accepted choice of cabins until it is superseded."""

import re

from . import edit_closure_sgd_cabin_commitment as cabin
from .edit_closure_dialogue import ANY
from .edit_closure_sgd_unread_commitment import Edit


MODES = ('existing_scope', 'alternative_fill', 'alternative_replace')
SENTENCES = re.compile(r'[^.;!?]+[.;!?]?')
CHOICE = re.compile(r'^\s*(?:or|and)\s+(?:the |in )?$')
INTRO = re.compile(r'\b(?:look for|search for|find(?: me)?|choose|accept|take|prefer|want|'
                   r'can (?:do|take|accept|use)|either via|either in)\s+(?:a |an |either |both |the )*$')
CONTINUE = re.compile(r'^\s*,?\s*(?:anything|either|both)?\s*'
                      r'(?:is fine|are fine|will work|work(?:s)?|will do|is okay|are okay)\b')
BARE = re.compile(r"^\s*(?:for (?:me|us)\s+|either\s+)?$")
HEDGE = re.compile(r'\b(?:not|never|no longer|without|if|unless|whether|except|only|but|however|rather than)\b')
CANCEL = re.compile(r"\b(?:never mind|cancel (?:it|my (?:booking|reservation)|the (?:booking|reservation))|forget (?:it|that))\b")


def choices(text, labels):
    """Return accepted specific values when the user permits an alternative."""
    accepted = set()
    for sentence in SENTENCES.findall(text):
        clause = sentence.strip().rstrip('.;!?')
        if HEDGE.search(clause) or cabin.enum.INFORMATION.search(clause):
            continue
        tokens, _, mentions = cabin.enum.matches(clause, labels, longest=True)
        mentions.sort()
        if len(mentions) != 2:
            continue
        (a, b, left), (c, d, right) = mentions
        if left == right or c < b:
            continue
        middle = clause[tokens[b-1].end():tokens[c].start()]
        middle = re.sub(r'^\s+(?:class(?:es)?|cabin(?:s)?|seats?|tickets?|fares?)\b', '', middle, count=1)
        conjunction = CHOICE.fullmatch(middle)
        if not conjunction:
            continue
        before = clause[:tokens[a].start()]
        after = clause[tokens[d-1].end():]
        after = re.sub(r'^\s+(?:class(?:es)?|cabin(?:s)?|seats?|tickets?|fares?)\b', '', after, count=1)
        bare = BARE.fullmatch(before) and not after.strip() and not sentence.endswith('?')
        if conjunction[0].strip().startswith('and'):
            licensed = bool(re.search(r'\b(?:accept|take|can do)\s+both\s*$', before)
                            or re.match(r'^\s*both\b', after) and CONTINUE.match(after))
        else:
            licensed = bare or bool(INTRO.search(before) or CONTINUE.match(after))
        if licensed:
            accepted.update((left, right))
    return accepted


def proposals(dialogue, turn, history):
    """Propose a fill or a rewrite of one explicitly accepted alternative."""
    empty = dict.fromkeys(MODES, ())
    if not dialogue.service.startswith('Flights_'):
        return empty
    typed = {i: t for i, t in cabin.preference.schema(dialogue).items()
             if dialogue.slots[i] in cabin.cabin.CABIN_SLOTS}
    if len(typed) != 1:
        return empty
    slot, = typed
    if any(i == slot for i, _ in history) or any(dialogue.slots[slot] in line.earlier_call
                                               for line in dialogue.turns[:turn+1]):
        return empty
    _, labels, code = typed[slot]
    if dialogue.domains[slot][code] != ANY:
        raise ValueError('The cabin waiver does not map to the original slot value')

    existing = active = None
    for at, line in enumerate(dialogue.turns[:turn+1]):
        user, system = map(cabin.preference.normalize, (line.user, line.system))
        if cabin.enum.RESET.search(user) or cabin.preference.REOPEN.search(user) or CANCEL.search(user):
            existing = active = None
            continue
        conventional = cabin.preference.turn_events(user, system, typed).get(slot)
        proposed = choices(user, labels)
        mentioned = cabin.unread.alternatives(user, labels)
        _, _, named = cabin.enum.matches(user, labels, longest=True)
        if conventional == 'concrete' or (named and {v for _, _, v in named} != proposed and conventional is None):
            active = None
        if conventional == 'concrete':
            existing = None
        elif conventional in ('explicit', 'scoped'):
            existing = at
            active = at, tuple(sorted(proposed)) if proposed == mentioned else ()
        elif proposed and proposed == mentioned:
            active = at, tuple(sorted(proposed))

    if existing is not None:
        empty['existing_scope'] = (Edit(slot, code, (0,), 'existing_cabin_scope', existing),)
    if active is not None:
        stamp, values = active
        empty['alternative_fill'] = (Edit(slot, code, (0,), 'accepted_cabin_alternatives', stamp),)
        empty['alternative_replace'] = (Edit(slot, code, (0, *values), 'accepted_cabin_alternatives', stamp),)
    return empty
