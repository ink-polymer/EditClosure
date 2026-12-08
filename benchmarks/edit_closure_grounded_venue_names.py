"""Recover full venue names using title or locator evidence at an existing binding."""

from collections import defaultdict
from dataclasses import dataclass
import re

from .benchmark_edit_closure_venue_history import positive_mention
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_endpoint_alias import EndpointEdits
from .edit_closure_entities import NULLS, TAXI, canonical, matcher
from .edit_closure_open_replan import materialize
from .edit_closure_open_spans import ENTITY_END, spans
from .edit_closure_route_resilience import normalized_route
from .edit_closure_transport_intent import STATION_QUERY


ADDRESS = re.compile(r'\b(?:no|number)\s+(\d+[a-z]?)\s+((?:[a-z0-9]+ ){1,5}'
                     r'(?:street|road|avenue|lane|alley|boulevard))\b')
WORDS = re.compile(r'\baddress\b', re.I)
VENUE_HEADS = ENTITY_END | {'bar', 'bistro', 'grill', 'pub'}


def locator(line):
    choices = set(ADDRESS.findall(canonical(line)))
    return next(iter(choices)) if len(choices) == 1 else None


def visible_names(text, lookup):
    return {m[0] for m in lookup.finditer(text) if m[0] and positive_mention(text, m[0])}


def train_locators(prefixes, vocab):
    """Learn explicit confirmations of street addresses in training text."""
    tables = tuple(matcher(words - NULLS) for words in vocab)
    evidence = defaultdict(lambda: defaultdict(set))
    for dialogue, turns in prefixes:
        for i, (_, user, line) in enumerate(turns):
            if user or (street := locator(line)) is None:
                continue
            before = turns[i-1][2] if i and turns[i-1][1] else ''
            named = {(role, name) for text in (line, before if WORDS.search(before) else '')
                     for role, lookup in enumerate(tables) for name in visible_names(canonical(text), lookup)}
            if len(named) == 1:
                (role, name), = named
                evidence[role, street][name].add(dialogue)
    table, records = {}, []
    for (role, street), alternatives in sorted(evidence.items()):
        records.append({'role': role, 'locator': street, 'names': {n: sorted(d) for n, d in sorted(alternatives.items())}})
        if len(alternatives) == 1:
            table[role, street] = next(iter(alternatives))
    return table, records


def title_prefixes(vocab):
    index = []
    for names in vocab:
        by_title = defaultdict(set)
        for name in names - NULLS:
            tokens = name.split()
            for length in range(2, len(tokens)):
                by_title[' '.join(tokens[:length])].add(name)
        index.append({title: next(iter(targets)) for title, targets in by_title.items()
                      if len(targets) == 1 and title not in names})
    return tuple(index)


def title_evidence(line, index, known):
    sentence = canonical(line)
    visible = visible_names(sentence, known)
    if visible - VENUE_HEADS:
        return ()
    found = {(span.name, index[span.name]) for span in spans(line) if span.name in index
             and span.attributes[0]*span.attributes[1] >= 2 and positive_mention(sentence, span.name)}
    if len({target for _, target in found}) != 1:
        return ()
    # A type word within a longer title is weak lexical evidence. Preserve
    # a separately mentioned type word if it is also a known venue name.
    accepted = []
    for title, target in sorted(found):
        rest = re.sub(rf'(?<!\w){re.escape(title)}(?!\w)', ' ', sentence)
        if not visible_names(rest, known):
            accepted.append((title, target))
    return tuple(accepted)


@dataclass(frozen=True)
class Evidence:
    titles: dict
    locators: dict
    route: tuple
    vocab: tuple

    def apply(self, event, response, plan):
        if not self.titles and not self.locators:
            return plan
        raw = materialize(plan.world, event.field, response)
        before = plan.render(raw)
        bindings = plan.world.plan
        changes = {}
        for role, (address, name) in enumerate(zip(bindings[:3], before[:3], strict=True)):
            if name in NULLS or raw[role] != name or not isinstance(address, tuple):
                continue
            linked = tuple(i for i in range(3, 5) if bindings[i] == address)
            if address != event.field and not linked and (name not in self.vocab[role] or name in VENUE_HEADS):
                targets = {full for title, full in self.titles.get(address, ()) if title.endswith(' '+name)}
                if len(targets) == 1:
                    changes[role] = next(iter(targets))
            target = self.locators.get(address)
            if address != event.field or response != target or len(linked) != 1 or not self.route:
                continue
            endpoint, = linked
            if target == self.route[endpoint-3] and before[endpoint] == raw[endpoint]:
                changes.update({role: target, endpoint: target})
        updates = {i: (i, raw[i], target) for i, target in changes.items() if target != before[i]}
        if not updates:
            return plan
        retained = tuple(item for item in plan.renderings if item[0] not in updates)
        return AliasedWorld(plan.world, (*retained, *updates.values()))


@dataclass(frozen=True)
class Grounding:
    vocab: tuple
    title_index: tuple
    lookups: tuple
    locator_index: dict

    @classmethod
    def build(cls, vocab, locators):
        return cls(vocab, title_prefixes(vocab), tuple(matcher(words - NULLS) for words in vocab), locators)

    def prepare(self, prefix, fields):
        if not prefix:
            return Evidence({}, {}, (), self.vocab)
        lines = {t: (user, line) for t, user, line in prefix[:-1]}
        titles, addresses = {}, {}
        route = normalized_route(prefix, prefix[-1][0])
        if route is not None:
            stamp, names = route
            request = next(line for t, _, line in prefix if t == stamp)
            if not TAXI.search(request) or STATION_QUERY.search(request) or names[0] == names[1]:
                route = None
        for role, turn in fields:
            if not 0 <= role < 3 or turn not in lines:
                continue
            user, line = lines[turn]
            if proof := title_evidence(line, self.title_index[role], self.lookups[role]):
                titles[role, turn] = proof
            if not user and route is not None and turn < route[0] and (street := locator(line)) is not None:
                target = self.locator_index.get((role, street))
                if target in route[1]:
                    addresses[role, turn] = target
        return Evidence(titles, addresses, route[1] if route is not None else (), self.vocab)


@dataclass(frozen=True)
class GroundedCandidate:
    parent: object
    names: Grounding

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, response):
        return self.parent.observed_frame(frame, paid, response)

    def prepare(self, frame, prefix, section, messages, seed, models):
        choice, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        return choice, EndpointEdits(edits, self.names.prepare(prefix, frame.case.fields))
