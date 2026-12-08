"""Use a named attribute question to scope an already confirmed venue."""

from dataclasses import dataclass
import re

from . import edit_closure_paid_venue_read_guard as guarded
from .benchmark_edit_closure_venue_history import positive_mention
from .edit_closure_endpoint_alias import EndpointEdits
from .edit_closure_entities import canonical
from .edit_closure_grounded_venue_names import locator


ATTRIBUTE = re.compile(r'\b(address|(?:phone|telephone|contact) number)\s+(?:of|for)\s+([^,;.!?]+)', re.I)
NEXT_QUESTION = re.compile(r'\s+and\s+(?:what|which|where|how|can|could)\b', re.I)
PHONE = re.compile(r'\b\d(?:[ ()-]*\d){6,}\b')


def training_roles(records):
    return tuple(role for role in range(3)
                 if (rows := [r for r in records if r['address'][0] == role])
                 and all(r['requested'] == r['observed'] and r['target_match'] and not r['overlaps_target'] for r in rows))


def scoped_confirmations(prefix, fields, catalog, roles=range(3)):
    positions = {stamp: i for i, (stamp, _, _) in enumerate(prefix)}
    requests = {}
    for address in fields:
        role, stamp = address
        i = positions.get(stamp, 0)
        if role not in roles or not 0 < i < len(prefix)-1 or not prefix[i][1]:
            continue
        if prefix[i-1][1] or prefix[i+1][1]:
            continue
        raw = prefix[i][2]
        clauses = list(ATTRIBUTE.finditer(raw))
        if len(clauses) != 1 or '?' not in raw:
            continue
        match, = clauses
        name = canonical(NEXT_QUESTION.split(match[2], maxsplit=1)[0])
        before, after = prefix[i-1][2], prefix[i+1][2]
        reply = locator(after) if match[1].casefold() == 'address' else PHONE.search(after)
        if name and reply and positive_mention(canonical(before), name):
            requests[address] = (name, i, (canonical(before), canonical(after)))

    scoped = {}
    confirmed = guarded.confirmation.public_confirmations(prefix, tuple(requests), catalog)
    for address, proof in confirmed.items():
        name, i, neighbors = requests[address]
        if proof.name != name:
            continue
        users = tuple(canonical(text) for _, user, text in prefix[i:] if user)
        decoys = frozenset(other for other in proof.observed_names - {name}
                           if any(positive_mention(text, other) for text in neighbors)
                           and not any(positive_mention(text, other) for text in users))
        if decoys:
            scoped[address] = (guarded.confirmation.Confirmation(name, proof.observed_names - decoys), decoys)
    return scoped


@dataclass(frozen=True)
class Edits:
    scoped: dict

    def apply(self, event, response, plan):
        paid = event.field
        if paid not in self.scoped:
            return plan
        proof, decoys = self.scoped[paid]
        if response not in decoys:
            return plan
        return guarded.Edits({paid: proof}).apply(event, response, plan)


@dataclass(frozen=True)
class Candidate:
    parent: object
    catalog: tuple
    roles: tuple

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, response):
        return self.parent.observed_frame(frame, paid, response)

    def prepare(self, frame, prefix, section, messages, seed, models):
        address, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        proofs = scoped_confirmations(prefix, frame.case.fields, self.catalog, self.roles)
        return address, EndpointEdits(edits, Edits(proofs))
