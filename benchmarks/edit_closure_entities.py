"""Sparse closed COPY updates for MultiWOZ venue and taxi-place states."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import re

import numpy as np
from scipy import sparse

from experiments.io import sha
from .edit_closure_multiwoz_reader import raw_split, text_bundle, text_matrix


VENUES = ('hotel', 'restaurant', 'attraction')
SLOTS = (*(d+'-name' for d in VENUES), 'taxi-departure', 'taxi-destination')
KEEP, CLEAR, USER_TEXT, SYSTEM_TEXT, BIND, COPY = 0, 1, 2, 3, 4, 7
HISTORY = 3
UNKNOWN = '<unresolved>'
TAXI = re.compile(r'\b(?:taxi|taxis|cab|cabs)\b', re.I)
WORDS = re.compile(r'[a-z0-9]+')
DIRECTION = (re.compile(r'\b(?:from|leav(?:e|ing)|pick(?:up| me up)(?: at)?)\b', re.I),
             re.compile(r'\b(?:to|arriv(?:e|ing)(?: at)?|drop(?:off| me off)(?: at)?)\b', re.I))
VENUE_WORDS = (r'hotel|guest house|guesthouse', r'restaurant', r'attraction|museum|college|park|theatre|church')
VENUE_REFERENCES = tuple(re.compile(r'\b(?:'+names+r')\b') for names in VENUE_WORDS)
NULLS = {'', 'none', 'not mentioned', 'dontcare', 'dont care', 'any', 'unknown'}


def canonical(value):
    value = value.casefold().replace('&', ' and ').replace("'", '')
    return ' '.join(WORDS.findall(value)).removeprefix('the ')


def release_values(raw_turn):
    states = {slot: vals for frame in raw_turn['frames'] for slot, vals in frame.get('state', {}).get('slot_values', {}).items()}
    return tuple(frozenset(canonical(v) for v in states.get(slot, [''])) for slot in SLOTS)


def log_fields(turn, values):
    possible = defaultdict(set)
    for label, fields in values.get('dialog_act', {}).items():
        service, _, kind = label.casefold().partition('-')
        permitted = ('inform', 'recommend') if turn['speaker'] == 'SYSTEM' else ('inform',)
        if service in VENUES and kind in permitted:
            for slot, value in fields:
                value = canonical(value)
                if slot.casefold() == 'name' and value not in NULLS:
                    possible[VENUES.index(service)].add(value)
    return [(i, next(iter(tokens))) for i, tokens in sorted(possible.items()) if len(tokens) == 1]


def learn_vocabulary(raw, acts):
    vocab = [Counter() for _ in VENUES]
    places = Counter()
    for d in raw:
        dialogue = acts.get(d['dialogue_id'], {})
        for t in d['turns']:
            for i, value in log_fields(t, dialogue.get(t['turn_id'], {})):
                vocab[i][value] += 1
            if t['speaker'] == 'USER':
                for i, values in enumerate(release_values(t)):
                    for value in values-NULLS:
                        if i < len(VENUES):
                            vocab[i][value] += 1
                        places[value] += 1
    return tuple(dict(sorted(values.items())) for values in vocab), frozenset(places)


def matcher(entities):
    names = sorted(set(entities)-NULLS, key=lambda x: (-len(x), x))
    return re.compile(r'(?<!\w)(?:'+ '|'.join(map(re.escape, names))+r')(?!\w)')


def mentions(text, pattern):
    return tuple(dict.fromkeys(m.group() for m in pattern.finditer(canonical(text))))


def directional_value(text, pattern, direction):
    source = canonical(text)
    matches = list(pattern.finditer(source))
    cues = [m.end() for m in direction.finditer(source)]
    if not matches:
        return None
    ranked = [(m.start()-c, m.start(), m.group()) for m in matches for c in cues if 0 <= m.start()-c <= 48]
    if ranked:
        return min(ranked)[-1]
    return matches[-1 if direction is DIRECTION[1] else 0].group() if len(matches) <= 2 else None


@dataclass(frozen=True)
class Field:
    domain: int
    timestamp: int
    speaker: str
    text_mentions: tuple
    recent_text: tuple

    @property
    def key(self):
        return self.domain, self.timestamp


@dataclass(frozen=True)
class Prefix:
    timestamp: int
    user: str
    system: str
    log_keys: tuple
    user_values: tuple
    system_values: tuple
    reference: tuple
    explicit: tuple
    taxi_seen: bool


@dataclass(frozen=True)
class Dialogue:
    key: str
    prefixes: tuple
    public: dict
    hidden: dict


@dataclass(frozen=True)
class BindingPolicy:
    align: bool = False
    fill: bool = False
    direction: bool = False
    keep_weight: float = 1.


@dataclass(frozen=True)
class Assignment:
    target: int
    binding: str | tuple | None
    copy: int | None = None

    def apply(self, state):
        state[self.target] = self.binding if self.copy is None else state[self.copy]


def build_dialogues(raw, acts, vocabularies, places):
    venue_patterns = [matcher(values) for values in vocabularies]
    place_pattern = matcher(places.union(*vocabularies))
    output = []
    for d in raw:
        earlier = [[] for _ in VENUES]
        recent = [() for _ in VENUES]
        system = ''
        taxi_seen = False
        prefixes, public, hidden = [], {}, {}
        values = acts.get(d['dialogue_id'], {})
        for turn in d['turns']:
            text, timestamp = turn['utterance'], int(turn['turn_id'])
            current = [mentions(text, p) for p in venue_patterns]
            if turn['speaker'] == 'USER':
                taxi_seen |= bool(TAXI.search(text))
                user_places = [v[-1] if v else None for v in current]
                system_places = [next(iter(mentions(system, p)), None) for p in venue_patterns]
                user_places.extend(directional_value(text, place_pattern, direction) for direction in DIRECTION)
                system_places.extend(directional_value(system, place_pattern, direction) for direction in DIRECTION)
                official = {s['slot']: s['copy_from'] for f in turn['frames'] for s in f.get('slots', []) if 'copy_from' in s}
                prefixes.append(Prefix(timestamp, text, system, tuple(tuple(v) for v in earlier), tuple(user_places),
                                       tuple(system_places), release_values(turn),
                                       tuple(official.get(slot) for slot in SLOTS), taxi_seen))
            else:
                system = text
            # The current user log is published only after its own prediction.
            for i, value in log_fields(turn, values.get(turn['turn_id'], {})):
                field = Field(i, timestamp, turn['speaker'], current[i], recent[i])
                public[field.key], hidden[field.key] = field, value
                earlier[i] = [field.key, *earlier[i][:HISTORY-1]]
            for i, names in enumerate(current):
                if names:
                    recent[i] = names
        output.append(Dialogue(d['dialogue_id'], tuple(prefixes), public, hidden))
    return output


def public_features(dialogues):
    rows = []
    for d in dialogues:
        for t in d.prefixes:
            utterance = canonical(t.user)
            interaction = canonical(t.system)
            logits_features = [t.taxi_seen, bool(TAXI.search(t.user)), bool(TAXI.search(t.system)),
                               'both' in utterance.split(), 'same' in utterance.split(), len(utterance.split())/20]
            for i, domain in enumerate(VENUES):
                tokens = {'hotel', 'guesthouse', 'guest'} if i == 0 else {'restaurant', 'dine'} if i == 1 else {'attraction', 'museum', 'college', 'park'}
                fields = t.log_keys[i]
                recent = d.public[fields[0]] if fields else None
                logits_features.extend((bool(tokens.intersection(utterance.split())), bool(tokens.intersection(interaction.split())),
                                        bool(fields), len(fields)/HISTORY, np.log1p(t.timestamp-recent.timestamp)/4 if recent else 0.,
                                        bool(recent and recent.speaker == 'USER')))
            rows.append([*logits_features, *(v is not None for v in t.user_values), *(v is not None for v in t.system_values)])
    return sparse.csr_matrix(np.asarray(rows, dtype=np.float32))


def training_labels(dialogues):
    labels = []
    for d in dialogues:
        previous = (frozenset(['']),)*len(SLOTS)
        for turn in d.prefixes:
            actions = []
            for i, desired in enumerate(turn.reference):
                name = turn.explicit[i]
                physical_copy = i >= len(VENUES) and name in SLOTS[:len(VENUES)]
                if physical_copy:
                    action = COPY+SLOTS.index(name)
                elif previous[i] & desired:
                    action = KEEP
                elif '' in desired:
                    action = CLEAR
                elif turn.user_values[i] in desired:
                    action = USER_TEXT
                elif i < len(VENUES):
                    match = next((rank for rank, key in enumerate(turn.log_keys[i]) if d.hidden[key] in desired), None)
                    if match is not None:
                        action = BIND+match
                    else:
                        action = SYSTEM_TEXT if turn.system_values[i] in desired else CLEAR
                else:
                    matches = [j for j, group in enumerate(turn.reference[:len(VENUES)]) if (group-NULLS) & desired]
                    if len(matches) == 1:
                        action = COPY+matches[0]
                    else:
                        action = SYSTEM_TEXT if turn.system_values[i] in desired else CLEAR
                actions.append(action)
            labels.append(actions)
            previous = turn.reference
    return np.asarray(labels)


def load(root, cache, split, acts, vocabularies, places, vectorizer):
    raw, paths = raw_split(root, split)
    texts, digest = text_bundle(raw)
    file = cache/f'{split}.npz'
    with np.load(file, allow_pickle=False) as feature:
        if str(feature['text_sha']) != digest:
            raise ValueError('Frozen reader inputs disagree with the entity replay')
        dense = feature['features']
        manifest = {'text_sha': digest, 'weight_sha': str(feature['weight_sha']), 'cache_sha': sha(file),
                    'files': {f.name: sha(f) for f in paths}}
    dialogues = build_dialogues(raw, acts, vocabularies, places)
    text, _ = text_matrix(texts, dense, vectorizer)
    return dialogues, sparse.hstack((text, public_features(dialogues)), format='csr'), manifest


def viable_actions(slot, turn, state):
    actions = {KEEP: state[slot], CLEAR: None}
    for action, values in ((USER_TEXT, turn.user_values), (SYSTEM_TEXT, turn.system_values)):
        if values[slot] is not None:
            actions[action] = values[slot]
    if slot < len(VENUES):
        actions.update((BIND+i, key) for i, key in enumerate(turn.log_keys[slot]))
    else:
        for source in range(len(VENUES)):
            if state[source] is not None:
                actions[COPY+source] = state[source]
            elif turn.log_keys[source]:
                actions[COPY+source] = turn.log_keys[source][0]
    return actions


def explicit_reference(utterance, direction):
    normalized = canonical(utterance)
    candidates = []
    for cues in DIRECTION[direction].finditer(normalized):
        later = DIRECTION[1-direction].search(normalized, cues.end())
        stop = min(cues.end()+36, later.start()) if later else cues.end()+36
        segment = normalized[cues.end():stop]
        for domain, pattern in enumerate(VENUE_REFERENCES):
            match = pattern.search(segment)
            if match and re.fullmatch(r'\s*(?:(?:the|my|our|this|that|a|back)\s+)*', segment[:match.start()]):
                candidates.append(domain)
    return candidates[0] if len(set(candidates)) == 1 else None


def assign_slot(i, action, choices, d, turn, state, policy):
    value = choices[action]
    if i < len(VENUES):
        visible = turn.log_keys[i]
        if policy.align and isinstance(value, str):
            linked = next((key for key in visible if d.public[key].text_mentions == (value,)), None)
            if linked is not None:
                value = linked
        if policy.fill and turn.taxi_seen and value is None and visible:
            value = visible[0]
    copy = action-COPY if action >= COPY and state[action-COPY] is not None else None
    return Assignment(i, value, copy)


def state_plans(dialogues, matrix, heads, policy=BindingPolicy()):
    scores = []
    for head in heads:
        p = np.full((matrix.shape[0], COPY+len(VENUES)), -np.inf)
        p[:, head.classes_] = head.predict_proba(matrix)
        scores.append(p)
    row = 0
    for d in dialogues:
        state = [None]*len(SLOTS)
        for t in d.prefixes:
            operations, program = [], []
            for i, score in enumerate(scores):
                choices = viable_actions(i, t, state)
                fresh_taxi = i >= len(VENUES) and bool(TAXI.search(t.user)) and state[i] is None
                keep_weight = policy.keep_weight if fresh_taxi else 1.
                action = max(choices, key=lambda a: (keep_weight if a == KEEP else 1.)*score[row, a])
                if policy.direction and i >= len(VENUES) and t.taxi_seen and not t.user_values[i]:
                    named = explicit_reference(t.user, i-len(VENUES))
                    if named is not None and COPY+named in choices:
                        action = COPY+named
                command = assign_slot(i, action, choices, d, t, state, policy)
                before = state[i]
                command.apply(state)
                if state[i] != before:
                    program.append(command)
                operations.append(action)
            yield d, t, tuple(state), tuple(operations), tuple(program)
            row += 1
    if row != len(scores[0]):
        raise ValueError('Entity replay and text head output lengths differ')
