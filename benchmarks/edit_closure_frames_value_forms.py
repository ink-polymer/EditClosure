"""Fit lexical value mappings for the public Frames ledger on training utterances."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import re

from . import edit_closure_frames_native as native
from . import edit_closure_frames_repair as repair


COUNT = {'n_adults', 'n_children', 'duration', 'max_duration', 'min_duration'}
DATE = {'end_date', 'str_date'}
LEVEL = {'gst_rating', 'category'}
WORDS = dict(repair.WORD_NUMBERS, eleven=11, twelve=12, thirteen=13, fourteen=14,
             fifteen=15, sixteen=16, seventeen=17, eighteen=18, nineteen=19, twenty=20)
MONTH = '|'.join(sorted(native.MONTH_ALIASES, key=len, reverse=True))
DAY = r'(\d{1,2})(?:st|nd|rd|th)?'
MONTH_FIRST = re.compile(r'(?:on |the )?(' + MONTH + r')\.?\s+(?:the )?' + DAY +
                         r'(?:,?\s+20\d{2})?')
DAY_FIRST = re.compile(r'(?:on |the )?' + DAY + r'\s+(?:of\s+)?(' + MONTH + r')\.?(?:,?\s+20\d{2})?')


@lru_cache(maxsize=65536)
def lexical(slot, token):
    neg, text = json.loads(token)
    if not isinstance(text, str):
        return None
    value = text.strip()
    if slot in COUNT:
        m = re.fullmatch(r'(?:with |for |a group of |party of )?(\d+|[a-z]+)(?:\s+(?:adults?|children|child|people|persons?|days?|nights?|travel[le]+rs?))?', value)
        if m and (m[1].isdigit() or m[1] in WORDS):
            number = int(m[1]) if m[1].isdigit() else WORDS[m[1]]
            return 'count', native.atom(slot, str(number), neg)
    if slot in LEVEL:
        m = re.fullmatch(r'(\d+(?:\.\d+)?)\s*[- ]?\s*(?:stars?|/\s*10|out of 10)(?:\s+(?:rating|hotel))?', value)
        if m:
            normalized = repair.normalize_token(slot, native.atom(slot, m[1], neg))
            return 'rating', normalized
    if slot in DATE:
        if m := MONTH_FIRST.fullmatch(value):
            month, day = m[1], int(m[2])
        elif m := DAY_FIRST.fullmatch(value):
            month, day = m[2], int(m[1])
        else:
            return None
        if 1 <= day <= 31:
            return 'calendar', native.atom(slot, f'{native.MONTH_ALIASES[month]} {day}', neg)
    return None


@dataclass(frozen=True)
class ValueForms:
    grammars: frozenset
    aliases: dict

    def render(self, slot, token):
        mapped = self.aliases.get((slot, token))
        if mapped is not None:
            return mapped
        candidate = lexical(slot, token)
        if candidate and (slot, candidate[0]) in self.grammars:
            return candidate[1]
        return token

    def fields(self, fields):
        return {s: tuple(sorted({self.render(s, token) for token in tokens})) for s, tokens in fields.items()}

    def public(self, public):
        return replace(public, bank={f: self.fields(info) for f, info in public.bank.items()},
                       current=self.fields(public.current), recent=self.fields(public.recent),
                       mentions=self.fields(public.mentions),
                       links=tuple(replace(link, cues=self.fields(link.cues)) for link in public.links))


def fit(cases):
    by_rule, by_token = defaultdict(dict), defaultdict(dict)
    for public, _, turn in cases:
        truth, _ = native.target(turn, public)
        for s, tokens in public.current.items():
            if len(tokens) != 1:
                continue
            token, = tokens
            label = truth.get(s, ())
            label = label[0] if len(label) == 1 else None
            d = public.key[0]
            candidate = lexical(s, token)
            if candidate and candidate[1] != token:
                c = by_rule[s, candidate[0]].setdefault(d, Counter())
                c[label == candidate[1]] += 1
            if s in COUNT | DATE | LEVEL | {'budget', 'price'}:
                by_token[s, token].setdefault(d, Counter())[label] += 1
    rules, aliases, receipt = set(), {}, {}
    for key, dialogs in by_rule.items():
        probability = sum(c[True] / c.total() for c in dialogs.values()) / len(dialogs)
        used = len(dialogs) >= 5 and probability >= .8
        receipt['/'.join(key)] = {'dialogues': len(dialogs), 'agreement': probability, 'used': used}
        if used:
            rules.add(key)
    for (s, token), dialogs in by_token.items():
        if len(dialogs) < 3:
            continue
        weights = Counter()
        for c in dialogs.values():
            for label, n in c.items():
                weights[label] += n / c.total()
        best, score = weights.most_common(1)[0]
        if (best and best != token and score / len(dialogs) >= .9
                and json.loads(best)[0] == json.loads(token)[0]):
            # Keep canonical observed values intact, including numeric and date
            # literals; allow a lexical alias only for a surface expression.
            text = json.loads(token)[1]
            if isinstance(text, str) and re.search('[a-z]', text) and not re.fullmatch(
                    r'(?:' + MONTH + r') \d{1,2}', text):
                aliases[s, token] = best
    return ValueForms(frozenset(rules), aliases), receipt
