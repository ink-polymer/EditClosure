"""Compile public Frames inputs and isolate the single paid log response."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from functools import cached_property
import json
import re
import unicodedata

import numpy as np

from .edit_closure_frames_data import menu


EMPTY = ()
# A symbolic value for arbitrary replacement reports, never a real JSON token.
OTHER = ('<unmatched report>',)
MONTHS = 'january february march april may june july august september october november december'.split()
DAYS = 'monday tuesday wednesday thursday friday saturday sunday'.split()
MONTH_ALIASES = {**{m[:3]: m for m in MONTHS}, **{m: m for m in MONTHS}, 'sept': 'september'}
NUMBERS = re.compile(r'^(?:\$|usd\s*)?([+-]?[\d,]+(?:\.\d+)?)\s*(?:usd|dollars?)?$')
WRITES = {'inform', 'offer', 'suggest', 'recommend', 'confirm', 'affirm'}
FLAGS = {'no_result': 'NO_RESULT', 'moreinfo': 'MOREINFO'}
MODES = ('keep', 'clear', 'span', 'inform', 'refer')


def scalar(slot, val):
    if isinstance(val, str):
        val = ' '.join(unicodedata.normalize('NFKC', val).casefold().split())
        number = NUMBERS.fullmatch(val)
        if number and (slot in {'budget', 'price', 'duration', 'max_duration', 'min_duration', 'gst_rating'}
                       or slot.startswith(('n_', 'count'))):
            number = float(number[1].replace(',', ''))
            val = str(int(number)) if number.is_integer() else str(number)
        if slot in {'str_date', 'end_date'}:
            terms = [w for w in re.findall(r'[a-z]+|\d+', val) if w not in DAYS]
            modifier = next((m for m in ('$gt ', '$lt ') if val.startswith(m)), '')
            if modifier:
                terms = terms[1:]
            dates = [w for w in terms if not (w.isdigit() and len(w) == 4)]
            months = [MONTH_ALIASES[w] for w in dates if w in MONTH_ALIASES]
            days = [int(w) for w in dates if w.isdigit() and 1 <= int(w) <= 31]
            if len(dates) == 2 and len(months) == len(days) == 1:
                val = f'{modifier}{months[0]} {days[0]}'
            else:
                try:
                    parsed = date.fromisoformat(val)
                    val = f'{MONTHS[parsed.month-1]} {parsed.day}'
                except ValueError:
                    pass
    elif isinstance(val, list):
        val = [scalar(slot, item) for item in val]
    return val


def atom(slot, value, negated=False):
    return json.dumps([bool(negated), scalar(slot, value)], ensure_ascii=False, separators=(',', ':'))


def info(raw):
    return {s: tuple(sorted({atom(s, v['val'], v['negated']) for v in vals}))
            for s, vals in raw.items() if vals}


def acts(turn):
    labels = turn['labels']
    return labels['acts_without_refs'] if turn['author'] == 'user' else [
        {'name': a['name'], 'args': [x for x in a['args'] if x['key'] != 'ref']} for a in labels['acts']]


def arguments(actions, *, writes_only):
    values = defaultdict(set)
    for action in actions:
        name = action['name']
        if name in FLAGS:
            s = FLAGS[name]
            values[s].add(atom(s, True))
        if writes_only and name not in WRITES and name != 'negate':
            continue
        for a in action['args']:
            slot, val = a['key'], a.get('val')
            if slot not in {'ref', 'ref_anaphora', 'impl_anaphora'} and val is not None:
                values[slot].add(atom(slot, val, name == 'negate'))
    return {s: tuple(sorted(v)) for s, v in values.items()}


@dataclass(frozen=True)
class Link:
    action: str
    cues: dict


@dataclass(frozen=True)
class Public:
    key: tuple
    text: str
    previous_text: str
    embedding: np.ndarray
    menu: tuple
    bank: dict
    created: dict
    similarity: dict
    recent: dict
    current: dict
    mentions: dict
    links: tuple

    @cached_property
    def frames(self):
        return tuple(sorted({f for f, _ in self.menu}))


def reference_items(turn):
    for act in turn['labels']['acts']:
        for arg in act['args']:
            if arg['key'] == 'ref':
                for link in arg['val']:
                    yield act['name'], link


def reference_stubs(turn):
    return tuple(Link(action, arguments([{'name': 'inform', 'args': item['annotations']}], writes_only=False))
                 for action, item in reference_items(turn))


def observations(dialogues, wanted, vectors):
    """Before yielding, inspect only historical index keys and public shadow values."""
    selected = defaultdict(set)
    for d, t in wanted:
        selected[d].add(t)
    for d, turns in selected.items():
        previous, bank, created, embeds, history = (), {}, {}, {}, {}
        previous_text = ''
        last_embedding = None
        for t, turn in enumerate(dialogues[d]['turns'][:max(turns)+1]):
            actions = acts(turn)
            written = arguments(actions, writes_only=True)
            if turn['author'] == 'user':
                last_embedding = vectors[d, t]
            if t in turns:
                addresses = menu(previous)
                if len(addresses) < 2 or turn['author'] != 'user':
                    raise ValueError('Historical menu differs from the locked roster')
                stubs = reference_stubs(turn)
                sim = {f: float(last_embedding @ v) for f, v in embeds.items() if v is not None}
                public = Public((d, t), turn['text'].casefold(), previous_text.casefold(), last_embedding, addresses,
                                bank, created.copy(), sim, history.copy(), written,
                                arguments(actions, writes_only=False), stubs)
                yield public, previous, turn
            # Stage the public shadow ledger for the following turn. Values from
            # the official snapshot are absent here. Structural IDs, parents
            # and slot keys are the public index to the historical log.
            snapshots = turn['labels']['frames']
            keys = {p['frame_id']: set(p['info']) for p in snapshots}
            next_bank = {}
            for p in snapshots:
                f, slots = p['frame_id'], keys[p['frame_id']]
                if f in bank:
                    guessed = bank[f].copy()
                    fresh = {s: v for s, v in written.items() if s not in guessed}
                else:
                    parent = p['frame_parent_id']
                    guessed = next_bank.get(parent, bank.get(parent, {})).copy()
                    fresh = written
                    created[f], embeds[f] = t, last_embedding
                guessed.update(fresh)
                next_bank[f] = {s: v for s, v in guessed.items() if s in slots}
            bank = next_bank
            history.update(written)
            if turn['author'] == 'wizard':
                previous_text = turn['text']
            previous = snapshots


def target(turn, public):
    labels = turn['labels']
    active, = (p for p in labels['frames'] if p['frame_id'] == labels['active_frame'])
    ids = set(public.frames)
    return info(active['info']), tuple(item['frame'] if item['frame'] in ids else 0
                                       for _, item in reference_items(turn))


def read_log(snapshots, address):
    f, slot = address
    frame, = (p for p in snapshots if p['frame_id'] == f)
    return info({slot: frame['info'][slot]}).get(slot, EMPTY)


def majority_anchor(public):
    if not public.frames:
        raise ValueError('Expected a historical frame')
    match = Counter()
    evidence = list(public.mentions.items()) + [(s, v) for link in public.links for s, v in link.cues.items()]
    for f in public.frames:
        for s, v in evidence:
            match[f] += bool(set(v) & set(public.bank[f].get(s, ())))
    return max(public.frames, key=lambda f: (match[f], public.similarity.get(f, 0.), public.created[f], f))


def query(public):
    preferred = majority_anchor(public)
    hint_keys = {s for link in public.links for s in link.cues} | public.mentions.keys()
    contents = defaultdict(set)
    for f, s in public.menu:
        contents[s].add(public.bank[f].get(s, EMPTY))
    stable = {'dst_city', 'or_city', 'name', 'str_date', 'end_date', 'budget', 'price', 'n_adults', 'n_children'}
    return max(public.menu, key=lambda q: (
        4*(q[0] == preferred) + 2*(q[1] in hint_keys) + (q[1] in stable)
        + .5*(len(contents[q[1]]) > 1) + .25*(q[1] in public.bank[q[0]]),
        public.created[q[0]], q))
