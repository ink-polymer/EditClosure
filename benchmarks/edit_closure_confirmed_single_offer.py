"""Confirm a single named offer from an explicit public question and answer."""

from dataclasses import dataclass
import re

from . import edit_closure_address_grounding as grounding
from . import edit_closure_paid_venue_read_guard as guarded
from .edit_closure_endpoint_alias import EndpointEdits
from .edit_closure_entities import canonical
from .edit_closure_venue_alias_catalog import related


QUESTION = re.compile(r'\b(?:can you accept(?: it| that)?|would you accept(?: it| that)?|'
                      r'(?:is it|is that) (?:okay|ok|acceptable)|(?:does|would) that work)$')
AGREE = re.compile(r"^(?:yes|ok|okay|it s okay|it s ok|that s okay|that s fine|sounds good|that works)\b")
DISSENT = re.compile(r'\b(?:no|not|never|but|instead|rather|another|different)\b')
WITHDRAW = re.compile(r'\b(?:cancel|changed my mind|do not want|don t want|forget it)\b')


def confirmations(prefix, fields, extractor):
    positions = {t: i for i, (t, _, _) in enumerate(prefix)}
    ground = grounding.evidence(prefix, fields, extractor)
    proofs = {}
    for address, name in ground.items():
        role, stamp = address
        i = positions[stamp]
        _, user, offer = prefix[i]
        if user or i+1 == len(prefix) or not offer.rstrip().endswith('?') or not QUESTION.search(canonical(offer)):
            continue
        _, next_user, answer = prefix[i+1]
        answer = canonical(answer)
        if not next_user or not AGREE.search(answer) or DISSENT.search(answer):
            continue
        if any(user and WITHDRAW.search(canonical(text)) for _, user, text in prefix[i+2:]):
            continue
        offered = {grounding.literal(match[1]) for match in grounding.OFFER.finditer(offer)}
        offered.discard(None)
        if offered != {name} or name.startswith('to '):
            continue
        visible = {other for (domain, t), other in ground.items() if domain == role and t != stamp}
        if any(domain == role and t > stamp and not related(other, name) for (domain, t), other in ground.items()):
            continue
        proofs[address] = guarded.confirmation.Confirmation(name, frozenset(visible))
    return proofs


@dataclass(frozen=True)
class Candidate:
    parent: object

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, response):
        return self.parent.observed_frame(frame, paid, response)

    def prepare(self, frame, prefix, section, messages, seed, models):
        address, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        proofs = confirmations(prefix, frame.case.fields, models.route[0])
        return address, EndpointEdits(edits, guarded.Edits(proofs))
