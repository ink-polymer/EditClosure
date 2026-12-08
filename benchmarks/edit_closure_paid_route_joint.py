"""Resolve the paid route field and all of its references in one closed write."""

from dataclasses import dataclass, replace

from . import edit_closure_route_pair_binding as pair
from .benchmark_edit_closure_public_bindings import closed
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_endpoint_alias import EndpointEdits
from .edit_closure_entities import NULLS, canonical
from .edit_closure_open_replan import materialize, opening
from .edit_closure_paid_venue_read_guard import protect
from .edit_closure_route_names import mentions


@dataclass(frozen=True)
class RouteField:
    name: str
    endpoint: int
    peer: pair.route.Venue


def route_fields(prefix, fields, extractor, blocked=frozenset()):
    lines = {t: canonical(text) for t, _, text in prefix}
    request = pair.evidence(prefix, fields, lines, extractor)
    if request is None:
        return {}, lines
    _, offers = pair.route.proven_venues(prefix, fields, lines, extractor)
    system_turns = {t for t, user, _ in prefix if not user}
    endpoints = (request.origin, request.destination)
    anchors = {}
    for endpoint, venue in enumerate(endpoints, 3):
        peer = endpoints[4-endpoint]
        if pair.witness.same_name(venue.surface, peer.surface):
            continue
        for q in venue.addresses:
            if ((q[0], venue.surface) not in blocked and q[1] in system_turns and offers.get(q) == venue.surface
                    and not mentions(lines[q[1]], peer.surface)):
                anchors[q] = RouteField(venue.surface, endpoint, peer)
    return anchors, lines


@dataclass(frozen=True)
class Edits:
    anchors: dict
    lines: dict

    def apply(self, event, response, plan):
        paid = event.field
        proof = self.anchors.get(paid)
        if proof is None or opening(plan.world) != paid or response in NULLS:
            return plan
        owner, stamp = paid
        target, peer = proof.endpoint, 7-proof.endpoint
        atoms = list(plan.world.plan)
        if atoms[peer] not in proof.peer.addresses:
            return plan
        raw = list(materialize(plan.world, paid, response))
        shown = list(plan.render(raw))
        if not pair.witness.same_name(shown[peer], proof.peer.surface):
            return plan
        if (protect(response, proof.name, owner) or pair.witness.same_name(response, proof.name)
                or mentions(self.lines[stamp], response)):
            return plan
        users = {i for i, atom in enumerate(atoms) if atom == paid}
        if users - {owner, target} or any(i in users | {target} for i, _, _ in plan.renderings):
            return plan
        if atoms[target] != paid and (isinstance(atoms[target], tuple) or shown[target] != proof.name):
            return plan
        atoms[target] = paid
        for i in users | {target}:
            raw[i] = proof.name
        revised = closed(replace(event, response=response), tuple(zip(atoms, raw, strict=True)))
        if revised is None or revised.plan != tuple(atoms) or opening(revised) is not None:
            return plan
        return AliasedWorld(revised, plan.renderings)


@dataclass(frozen=True)
class Candidate:
    parent: object
    blocked: frozenset

    def public_frame(self, frame):
        return self.parent.public_frame(frame)

    def observed_frame(self, frame, paid, response):
        return self.parent.observed_frame(frame, paid, response)

    def prepare(self, frame, prefix, section, messages, seed, models):
        address, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        anchors, lines = route_fields(prefix, frame.case.fields, models.route[0], self.blocked)
        return address, EndpointEdits(edits, Edits(anchors, lines))
