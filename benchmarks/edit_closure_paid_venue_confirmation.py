"""Repair a noisy paid venue when both speakers explicitly name it."""

from dataclasses import dataclass, replace
from functools import lru_cache
import re

from .benchmark_edit_closure_public_bindings import closed
from .benchmark_edit_closure_venue_history import positive_mention
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_endpoint_alias import EndpointEdits
from .edit_closure_entities import NULLS, canonical, matcher
from .edit_closure_grounded_venue_names import VENUE_HEADS, visible_names
from .edit_closure_open_replan import materialize, opening
from .edit_closure_open_spans import spans
from .edit_closure_paid_spelling import nearby_name
from .edit_closure_route_names import mentions


CLAUSE = re.compile(r'[.!?;]\s+|[!?;]$')
TYPE_WORDS = (frozenset('hotel inn lodge hostel guesthouse resort'.split()),
              frozenset('restaurant restaurants cafe bistro grill pub bar'.split()),
              frozenset('lake museum park temple palace garden gardens gallery zoo library tower shrine theater theatre'.split()))
CONNECTORS = frozenset('the of and at in on'.split())
TITLE_START_BLOCK = CONNECTORS | frozenset().union(*TYPE_WORDS)


def clause_names(line, pattern):
    matches = {name for clause in CLAUSE.split(line) for name in visible_names(canonical(clause), pattern)}
    return {name for name in matches if not any(name != other and mentions(other, name) for other in matches)}


@lru_cache(maxsize=8192)
def title_names(line, role):
    result = set()
    for clause in CLAUSE.split(line):
        text = canonical(clause)
        literals = {}
        for span in spans(clause):
            words = span.name.split()
            count = span.attributes[0] * span.attributes[1]
            # Take the final typed entity head, so a hotel restaurant is still a restaurant.
            heads = [i for word in words for i, types in enumerate(TYPE_WORDS) if word in types]
            if (words[0] not in TITLE_START_BLOCK and count >= 2
                    and count + 1e-10 >= sum(w not in CONNECTORS and not w.isdecimal() for w in words)
                    and positive_mention(text, span.name)):
                literals[span.name] = heads[-1] if heads else -1
        for name, kind in literals.items():
            if kind != role:
                continue
            # A branch, parenthetical qualifier or different final head is
            # evidence that a partial prefix is insufficient for this field.
            if not any(other.startswith(name + ' ') or (other.endswith(' ' + name) and other[0].isdigit())
                       for other in literals):
                result.add(name)
    return frozenset(result)


@dataclass(frozen=True)
class Confirmation:
    name: str
    observed_names: frozenset

    def intervenes(self, response):
        return (response not in NULLS and response != self.name and response not in self.observed_names
                and not mentions(self.name, response) and not mentions(response, self.name)
                and not nearby_name(response, self.name))


def public_confirmations(prefix, fields, catalog):
    by_turn = {stamp: (user, line) for stamp, user, line in prefix}
    result = {}
    by_role = {}
    for role, stamp in fields:
        if not 0 <= role < 3 or stamp not in by_turn or stamp >= prefix[-1][0]:
            continue
        if role not in by_role:
            by_role[role] = {t: clause_names(line, catalog[role]) for t, _, line in prefix}
        names = by_role[role]
        local = names[stamp]
        if len(local) > 1:
            continue
        user, line = by_turn[stamp]
        others = {t: raw for t, (speaker, raw) in by_turn.items() if speaker != user}
        if local:
            name, = local
            if any(name in names[t] for t in others):
                result[role, stamp] = Confirmation(name, frozenset().union(*names.values()))
            continue
        here = title_names(line, role)
        if not here:
            continue
        repeated = here & set().union(*(title_names(raw, role) for raw in others.values()))
        full = {name for name in repeated if not any(name != longer and mentions(longer, name) for longer in repeated)}
        if len(full) == 1:
            name, = full
            if any(not mentions(other, name) and not mentions(name, other) for other in here):
                continue
            witnessed = frozenset().union(*names.values(), *(title_names(raw, role) for _, raw in by_turn.values()))
            result[role, stamp] = Confirmation(name, witnessed)
    return result


@dataclass(frozen=True)
class Edits:
    confirmations: dict

    def apply(self, event, response, plan):
        paid = event.field
        confirmation = self.confirmations.get(paid)
        if confirmation is None or not confirmation.intervenes(response):
            return plan
        world = plan.world
        slot = paid[0]
        if opening(world) != paid or world.plan[slot] != paid or world.plan.count(paid) != 1:
            return plan
        if any(i == slot for i, _, _ in plan.renderings):
            return plan
        raw = materialize(world, paid, response)
        bindings = list(zip(world.plan, raw, strict=True))
        bindings[slot] = paid, confirmation.name
        revised = closed(replace(event, response=response), bindings)
        if revised is None or revised.plan != world.plan or opening(revised) is not None:
            return plan
        return AliasedWorld(revised, plan.renderings)


@dataclass(frozen=True)
class Candidate:
    parent: object
    catalog: tuple

    @classmethod
    def load(cls, parent, venue_names):
        return cls(parent, tuple(matcher(names - VENUE_HEADS - NULLS) for names in venue_names))

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, response):
        return self.parent.observed_frame(frame, paid, response)

    def prepare(self, frame, prefix, section, messages, seed, models):
        selected, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        public = public_confirmations(prefix, frame.case.fields, self.catalog)
        return selected, EndpointEdits(edits, Edits(public))
