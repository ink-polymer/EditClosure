"""Retain a public named choice when a paid branch falls back to a rejected offer."""

from dataclasses import dataclass, replace
import re

from . import edit_closure_paid_venue_read_guard as guard
from .benchmark_edit_closure_public_bindings import closed
from .benchmark_edit_closure_venue_history import positive_mention
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_endpoint_alias import EndpointEdits
from .edit_closure_entities import NULLS, VENUE_REFERENCES, canonical
from .edit_closure_open_replan import materialize, opening
from .edit_closure_open_spans import spans


CHOICE = re.compile(r"\b(?:just go to|i choose|i pick|i will take|i['’]ll take|let['’]s go to|"
                    r"then choose|i will book)\s+([^,.?!;]+)", re.I)
NEGATION = re.compile(r'\b(?:no|not|never|avoid|cancel|dont|don t)\b')


@dataclass(frozen=True)
class Accepted:
    name: str
    offer: str
    following: tuple


def accepted(prefix, fields):
    claims = {}
    legal = set(fields)
    for i in range(2, len(prefix)-1):
        stamp, user, text = prefix[i]
        _, provider, offer = prefix[i-1]
        _, asker, request = prefix[i-2]
        if not user or provider or not asker:
            continue
        types = [role for role, pattern in enumerate(VENUE_REFERENCES) if pattern.search(canonical(request))]
        if len(types) != 1 or (types[0], stamp) not in legal:
            continue
        match = CHOICE.search(text)
        if match is None or NEGATION.search(canonical(text[:match.start()])):
            continue
        name = canonical(match[1])
        if not any(s.name == name and s.attributes[0] >= 2 and s.attributes[1] >= .8 for s in spans(match[1])):
            continue
        line = canonical(offer)
        if not positive_mention(line, name):
            continue
        later_choices = [canonical(match[1]) for _, later_user, raw in prefix[i+1:]
                         if later_user for match in CHOICE.finditer(raw)]
        if any(choice != name for choice in later_choices):
            continue
        following = tuple(canonical(raw) for _, _, raw in prefix[i+1:])
        claims[types[0], stamp] = Accepted(name, line, following)
    return claims


@dataclass(frozen=True)
class Edits:
    claims: dict

    def apply(self, event, response, plan):
        paid = event.field
        proof = self.claims.get(paid)
        if proof is None:
            return plan
        world = plan.world
        role = paid[0]
        if (world.plan[role] != paid or world.plan.count(paid) != 1 or opening(world) not in (None, paid)
                or any(i == role for i, _, _ in plan.renderings)):
            return plan
        raw = materialize(world, paid, response)
        previous = raw[role]
        # The only new case is a fallback to a different member of the prior offer.
        if (previous in NULLS or previous == proof.name or response == previous
                or not positive_mention(proof.offer, previous) or any(positive_mention(s, previous) for s in proof.following)
                or guard.protect(previous, proof.name, role) or guard.protect(response, proof.name, role)):
            return plan
        bindings = list(zip(world.plan, raw, strict=True))
        bindings[role] = paid, proof.name
        repaired = closed(replace(event, response=response), bindings)
        if repaired is None or repaired.plan != world.plan or opening(repaired) not in (None, paid):
            return plan
        return AliasedWorld(repaired, plan.renderings)


@dataclass(frozen=True)
class Candidate:
    parent: object

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, response):
        return self.parent.observed_frame(frame, paid, response)

    def prepare(self, frame, prefix, section, messages, seed, models):
        index, inherited = self.parent.prepare(frame, prefix, section, messages, seed, models)
        return index, EndpointEdits(inherited, Edits(accepted(prefix, frame.case.fields)))
