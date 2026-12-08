"""Track explicit indifference as a distinct categorical edit in a causal prefix."""

import re

import numpy as np

from .edit_closure_dialogue import ANY, TOKEN
from .edit_closure_sgd_count_commitment import RESET
from .edit_closure_sgd_enum_commitment import INFORMATION, explicit, matches, write_table
from .edit_closure_sgd_evidence import negatively_mentioned


SCOPE = {
    'seating_class': r'(?:seat preference|seating class|cabin class|ticket class|flight class|seating|class)',
    'flight_class': r'(?:seat preference|seating class|cabin class|ticket class|flight class|seating|class)',
    'fare_type': r'(?:fare type|ticket type|ticket class|fare class|class)',
    'airlines': r'(?:airlines?|carrier)',
    'airline': r'(?:airlines?|carrier)',
}
MODES = ('explicit_now', 'scoped_now', 'two_turns', 'until_change', 'fill_blank')
CLAUSE = re.compile(r'\s*(?:[,;.!?]+|\b(?:but|however|instead|whereas)\b)\s*')
QUALIFIER = re.compile(r'\b(?:if|unless|might|maybe|whether|except|neither|as long as|provided that)\b')
REOPEN = re.compile(r'\b(?:start|begin) (?:a )?(?:new|separate) (?:search|booking|reservation)|'
                    r'\b(?:new|separate|different) (?:trip|itinerary)\b')
DEPENDENT = re.compile(r'^\s*(?:i (?:have no|do not have (?:a|any)) (?:specific |particular )?preferences?|'
                       r'no (?:specific |particular )?preferences?|(?:either|anything|any one)(?: one)? '
                       r'(?:is fine|works|will work|will do)|(?:it )?does not matter)[.!]?\s*$')
QUESTION = re.compile(r'\b(?:what|which|preferences?|prefer|choose|(?:what|which) kind)\b')
SUPPORT = re.compile(r'\b(?:fine|acceptable|okay|ok|works?|will (?:do|work)|prefer|want|book|find|choose|take|'
                     r'reserve|fly|travel|looking for|can be|is enough|would do)\b')
NEGATIVE = re.compile(r'\b(?:(?:not|never) (?:want|need|prefer|book|choose|take|fly|travel|looking|acceptable|fine|any)|'
                      r'none of|cannot)\b')
INQUIRY = re.compile(r'\b(?:want|would like|need) to (?:know|ask|learn|hear|check)\b')
BARE_CHOICE = re.compile(r'^\s*(?:just|only|make it)\b')


def normalize(text):
    normalized = re.sub(r"n't\b", ' not', text.casefold().replace('’', "'"))
    return re.sub(r"\b(i|we)(?:'d| would) like\b(?! to (?:know|ask|hear|learn|see))", r'\1 want', normalized)


def schema(dialogue):
    return {i: (SCOPE[s], {j: tuple(TOKEN.findall(word)) for j, word in enumerate(d[2:], 2)}, d.index(ANY))
            for i, (s, d) in enumerate(zip(dialogue.slots, dialogue.domains, strict=True)) if s in SCOPE and ANY in d}


def direct_relaxation(text, scope):
    pattern = rf'(?:\b(?:any|whatever|whichever) (?:type of |kind of )?{scope}\b)'
    if re.search(pattern, text) and SUPPORT.search(text):
        return True
    release = (r'\b(?:no (?:specific |particular )?preferences?|do not have (?:a |any )?(?:specific |particular )?preferences?|'
               r'do not (?:really )?(?:care|mind)|does not (?:really )?matter)\b')
    return bool(re.search(rf'\b{scope}\b', text) and (re.search(release, text)
                or re.search(rf'\b(?:no |do not have (?:a |any )?){scope} preferences?\b', text)
                or re.search(r'\b(?:no |do not have (?:a |any )?)seat preferences?\b', text) and 'seat preference' in scope))


def acceptable_alternatives(text, labels):
    _, words, present = matches(text, labels, longest=True)
    if not SUPPORT.search(text):
        return False
    positive = [(lo, hi, v) for lo, hi, v in present if not negatively_mentioned(words, lo)]
    return any(v != w and hi <= lo2 and 'or' in words[hi:lo2] for _, hi, v in positive for lo2, _, w in positive)


def mask_values(text, labels):
    """A word inside a named carrier or class does not identify the slot."""
    tokens, _, observed = matches(text, labels, longest=True)
    for lo, hi, _ in observed:
        start, stop = tokens[lo].start(), tokens[hi-1].end()
        text = text[:start]+' '*(stop-start)+text[stop:]
    return text


def question_scope(system, typed):
    asked = set()
    for clause in re.findall(r'[^.!?]+\?', system):
        for slot, (scope, labels, _) in typed.items():
            if (QUESTION.search(clause) and re.search(rf'\b{scope}\b', mask_values(clause, labels))) or acceptable_alternatives(clause, labels):
                asked.add(slot)
    return asked


def turn_events(user, system, typed):
    events = {}
    if DEPENDENT.fullmatch(user):
        asked = question_scope(system, typed)
        if len(asked) == 1:
            slot, = asked
            events[slot] = 'scoped'
    for clause in CLAUSE.split(user):
        if not clause or INFORMATION.search(clause) or INQUIRY.search(clause) or QUALIFIER.search(clause) or NEGATIVE.search(clause):
            continue
        for slot, (scope, labels, _) in typed.items():
            if direct_relaxation(mask_values(clause, labels), scope):
                events[slot] = 'explicit'
            elif acceptable_alternatives(clause, labels):
                events[slot] = 'scoped'
            elif len(explicit('i choose '+clause if BARE_CHOICE.search(clause) else clause, labels, True)) == 1:
                events[slot] = 'concrete'
    return events


def preference_edits(dialogue, turn):
    typed = schema(dialogue)
    edits = {m: {} for m in MODES}
    if not typed:
        return edits
    retained = {}
    current = {}
    for at, item in enumerate(dialogue.turns[:turn+1]):
        user, system = map(normalize, (item.user, item.system))
        current = {}
        if RESET.search(user) or REOPEN.search(user):
            retained.clear()
        for slot, event in turn_events(user, system, typed).items():
            if event == 'concrete':
                retained.pop(slot, None)
            else:
                current[slot] = event
                retained[slot] = at
    edits['explicit_now'] = {i: typed[i][2] for i, event in current.items() if event == 'explicit'}
    edits['scoped_now'] = {i: typed[i][2] for i in current}
    edits['two_turns'] = {i: typed[i][2] for i, at in retained.items() if turn-at <= 2}
    edits['until_change'] = {i: typed[i][2] for i in retained}
    edits['fill_blank'] = edits['until_change'].copy()
    return edits


def preference_write(table, states, patch, mode):
    if not patch or mode != 'fill_blank':
        return write_table(table, states, patch)
    changed = table.copy()
    for i, target in patch.items():
        edited = write_table(changed, states, {i: target})
        changed = np.where(states[changed, i] == 0, edited, changed)
    return changed
