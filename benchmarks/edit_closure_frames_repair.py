"""Recover a better causal shadow of the public Microsoft Frames ledger."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
import re

from . import edit_closure_frames_native as native


INTEGER_FIELDS = {'n_adults', 'n_children', 'duration', 'min_duration', 'max_duration'}
WORD_NUMBERS = {s: i for i, s in enumerate('zero one two three four five six seven eight nine ten'.split())}
UNITS = re.compile(r'\s*(?:adults?|children|child|people|person|persons|days?|nights?|travellers?|travelers?)\b')
ORDINAL_DAY = re.compile(r'(?<=\d)(st|nd|rd|th)\b')
NUMERIC_VALUE = re.compile(r'^\d+(?:\.\d+)?$')
RATING = re.compile(r'^(\d+(?:\.\d+)?)\s*(?:/\s*10|out of 10|stars?)$')


@dataclass(frozen=True)
class Lexicon:
    alias: dict
    default: dict


def normalize_token(slot, token):
    neg, val = json.loads(token)
    if isinstance(val, str):
        if slot in INTEGER_FIELDS:
            val = UNITS.sub('', val).strip()
            if val in WORD_NUMBERS:
                val = str(WORD_NUMBERS[val])
        if slot in {'str_date', 'end_date'}:
            val = ORDINAL_DAY.sub('', val)
        if slot in {'gst_rating', 'category'} and (found := RATING.fullmatch(val)):
            val = found[1]
        if slot == 'category' and NUMERIC_VALUE.fullmatch(val):
            val = str(float(val))
        if slot == 'gst_rating' and NUMERIC_VALUE.fullmatch(val):
            val = str(float(val)).removesuffix('.0')
    return native.atom(slot, val, neg)


def normalize(options, aliases):
    return {s: tuple(sorted({aliases.get((s, token), normalize_token(s, token)) for token in tokens}))
            for s, tokens in options.items() if s != 'id'}


def offer_groups(turn):
    """Use direct write destinations from past turns, with reference IDs masked."""
    actions = native.acts(turn)
    by_frame, free_actions = defaultdict(list), []
    for act in actions:
        if act['name'] not in native.WRITES and act['name'] != 'negate':
            free_actions.append(act)
            continue
        destinations = {a.get('val') for a in act['args']
                        if a['key'] == 'id' and type(a.get('val')) is int}
        if len(destinations) == 1:
            f, = destinations
            by_frame[f].append(act)
        else:
            free_actions.append(act)
    return {f: native.arguments(acts, writes_only=True) for f, acts in by_frame.items()}, native.arguments(
        free_actions, writes_only=True)


def advance(turn, bank, lexicon):
    tagged, free = offer_groups(turn)
    frame_index = {snapshot['frame_id']: snapshot for snapshot in turn['labels']['frames']}
    added = set(frame_index) - bank.keys()
    if len(added) == 1:
        f, = added
        tagged[f] = {**free, **tagged.get(f, {})}
    updated = {}
    for f, snapshot in sorted(frame_index.items()):
        parent = snapshot['frame_parent_id']
        prior = bank.get(f, updated.get(parent, bank.get(parent, {})))
        local = normalize(tagged.get(f, {}), lexicon.alias)
        slots = snapshot['info'].keys()
        guessed = {**prior, **local}
        # This view consumes only the address index (keys) of a past frame.
        updated[f] = {s: v for s, v in guessed.items() if s in slots}
    return updated, normalize(native.arguments(native.acts(turn), writes_only=True), lexicon.alias)


def aliases_calibration(dialogues, train_ids):
    histograms = defaultdict(Counter)
    for key in train_ids:
        for turn in dialogues[key]['turns']:
            index = {f['frame_id']: f for f in turn['labels']['frames']}
            tagged, free = offer_groups(turn)
            if turn['author'] == 'user':
                active = turn['labels']['active_frame']
                tagged[active] = {**free, **tagged.get(active, {})}
            for source, options in tagged.items():
                if source not in index:
                    continue
                target = native.info(index[source]['info'])
                for s, tokens in options.items():
                    if s not in target or len(tokens) != 1 or len(target[s]) != 1:
                        continue
                    token, = tokens
                    gold, = target[s]
                    before, after = normalize_token(s, token), normalize_token(s, gold)
                    if before == after:
                        histograms[s, token][gold] += 1
    return {k: v for k, c in histograms.items()
            for v, n in c.most_common(1) if n >= 2 and n/sum(c.values()) >= .75}


def fit_lexicon(dialogues, train_ids, *, defaults=True):
    aliases = aliases_calibration(dialogues, train_ids)
    if not defaults:
        return Lexicon(aliases, {})
    empty = Lexicon(aliases, {})
    histograms = defaultdict(Counter)
    for key in train_ids:
        bank, used = {}, set()
        for turn in dialogues[key]['turns']:
            bank, _ = advance(turn, bank, empty)
            for frame in turn['labels']['frames']:
                f = frame['frame_id']
                for s, token in native.info(frame['info']).items():
                    if s not in bank[f] and (f, s) not in used:
                        histograms[s][token] += 1
                        used.add((f, s))
    defaults = {s: value for s, c in histograms.items() for value, n in c.most_common(1)
                if n >= 15 and n/sum(c.values()) >= .5}
    return Lexicon(aliases, defaults)


def observations(dialogues, wanted, vectors, lexicon):
    key, at, shadow, recent = None, 0, {}, {}
    for public, previous, turn in native.observations(dialogues, wanted, vectors):
        d, t = public.key
        if d != key:
            key, at, shadow, recent = d, 0, {}, {}
        turns = dialogues[d]['turns']
        for older in turns[at:t]:
            shadow, seen = advance(older, shadow, lexicon)
            recent.update(seen)
        at = t
        guessed = {f: values.copy() for f, values in shadow.items()}
        for f, s in public.menu:
            if s in lexicon.default:
                guessed[f].setdefault(s, lexicon.default[s])
        links = tuple(replace(link, cues=normalize(link.cues, lexicon.alias)) for link in public.links)
        yield replace(public, bank=guessed, recent=recent.copy(), links=links,
                      current=normalize(public.current, lexicon.alias),
                      mentions=normalize(public.mentions, lexicon.alias)), previous, turn
