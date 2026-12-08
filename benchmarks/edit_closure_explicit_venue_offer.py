"""Recover a paid venue from an explicit public single-venue offer."""

from collections import defaultdict
from dataclasses import dataclass
import re

from . import edit_closure_address_grounding as grounding
from . import edit_closure_confirmed_single_offer as single
from . import edit_closure_paid_venue_read_guard as guarded
from .edit_closure_endpoint_alias import EndpointEdits
from .edit_closure_entities import canonical
from .edit_closure_route_names import mentions


RECOMMENDATIONS = (
    re.compile(r'^\s*(.+?)\s+is (?:just )?for you\s*[.!]?\s*$', re.I),
    re.compile(r'^\s*(?:yes[, ]+)?(?:i (?:would )?)?(?:recommend|suggest) (?:you (?:to )?(?:go to|visit|stay at) )?'
               r'(.+?)\s*[.!]?\s*$', re.I),
)
SEARCH = re.compile(r'\b(?:find|looking for|recommend|suggest|pick|one|any|where)\b')
ROLE_WORDS = tuple(re.compile(expr) for expr in (r'\b(?:hotel|accommodation|inn|hostel)\b',
                                                r'\b(?:restaurant|eat|dinner|lunch|meal)\b',
                                                r'\b(?:attraction|scenic spot|sightseeing|place to visit)\b'))
TITLE_PARTICLES = grounding.CONNECTORS | {'s', 'de', 'du', 'la', 'le'}


def supported_roles(records):
    return tuple(role for role in range(3)
                 if (rows := [row for row in records if row['address'][0] == role])
                 and all(row['name'] == row['observed'] and row['terminal_match'] for row in rows))


def offers(prefix, fields, catalog):
    roles = defaultdict(set)
    for role, stamp in fields:
        if 0 <= role < 3:
            roles[stamp].add(role)
    found = {}
    for i, (stamp, user, raw) in enumerate(prefix):
        local_roles = roles.get(stamp, ())
        if user or not i or not prefix[i-1][1] or len(local_roles) != 1:
            continue
        role, = local_roles
        request = canonical(prefix[i-1][2])
        if not SEARCH.search(request) or not ROLE_WORDS[role].search(request):
            continue
        match = next((m for pattern in RECOMMENDATIONS if (m := pattern.fullmatch(raw))), None)
        if match is None:
            continue
        name = grounding.literal(match[1])
        if name is None or any(later_user and single.WITHDRAW.search(canonical(text))
                               for _, later_user, text in prefix[i+1:]):
            continue
        title = grounding.TAIL.sub('', match[1]).strip()
        if any(word[0].islower() and word.casefold() not in TITLE_PARTICLES for word in grounding.TOKENS.findall(title)):
            continue
        local = guarded.confirmation.clause_names(raw, catalog[role])
        if any(not mentions(name, other) for other in local):
            continue
        others = frozenset().union(*(guarded.confirmation.clause_names(text, catalog[role]) for _, _, text in prefix))
        found[role, stamp] = guarded.confirmation.Confirmation(name, others)
    return found


@dataclass(frozen=True)
class Candidate:
    parent: object
    catalog: tuple
    supported: frozenset

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, response):
        return self.parent.observed_frame(frame, paid, response)

    def prepare(self, frame, prefix, section, messages, seed, models):
        index, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        proofs = {q: proof for q, proof in offers(prefix, frame.case.fields, self.catalog).items() if q[0] in self.supported}
        return index, EndpointEdits(edits, guarded.Edits(proofs))
