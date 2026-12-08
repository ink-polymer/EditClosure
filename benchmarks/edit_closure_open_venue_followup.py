"""Resolve exact public venue names absent from the fitted vocabulary."""

import re

from .edit_closure_entities import canonical
from .edit_closure_open_spans import TOKENS


ATTRIBUTE_NAME = re.compile(r'\b(?:address|location|phone (?:number|call)|telephone(?: number)?|rating|price|cost|'
                            r'opening hours|opening time|menu|facilities|ticket prices?)\s+(?:of|for)\s+([^,;:!?]+)', re.I)
LEADING_TYPE = re.compile(r'^(?:this|that|the)\s+(?:hotel|restaurant|attraction|scenic spot)\s+', re.I)
NAME_END = re.compile(r'\s+(?:please|for me|thank you|as well)$', re.I)
TYPES = tuple(re.compile(r'\b(?:' + names + r')\b', re.I) for names in (
    'hotel|hostel|inn|guesthouse|guest house|accommodation',
    'restaurant|dining|cafe|buffet|bistro',
    'attraction|scenic spot|museum|gallery|temple|park|palace|theatre|theater|zoo',
))


def named_objects(phrase):
    for match in ATTRIBUTE_NAME.finditer(phrase):
        object_text = NAME_END.sub('', LEADING_TYPE.sub('', match[1].strip())).rstrip(' .')
        tokens = [t.group() for t in TOKENS.finditer(object_text)]
        if 2 <= len(tokens) <= 14 and sum(t[0].isupper() for t in tokens) >= 2:
            yield canonical(object_text)


def venue_types(text):
    return {i for i, expression in enumerate(TYPES) if expression.search(text)}


def match_object(phrase, offers, extractor, positive):
    """Require an earlier public system occurrence and a unique venue type."""
    proven = set()
    for name in named_objects(phrase):
        occurrences = [kind for line, kind in offers if positive(line, name)]
        if not occurrences:
            continue
        lexical = {i for i, known in enumerate(extractor.venue_counts) if name in known}
        hinted = {kind for kind in occurrences if kind is not None}
        typed = lexical or venue_types(name) or hinted
        if len(typed) != 1:
            continue
        slot = next(iter(typed))
        if hinted and slot not in hinted:
            continue
        proven.add((slot, name))
    return next(iter(proven)) if len(proven) == 1 else None
