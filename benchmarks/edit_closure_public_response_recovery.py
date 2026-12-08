"""Replay a public name at the paid field and reconcile closed route components."""

from dataclasses import dataclass, field, replace

from . import edit_closure_fresh_english_replay as engine
from . import edit_closure_paid_venue_read_guard as guarded
from . import edit_closure_public_plan as plans
from .edit_closure_alias_bindings import AliasedWorld
from .edit_closure_entities import canonical
from .edit_closure_open_replan import materialize, opening
from .results.edit_closure_blind_intake_20261126.english_pair_selection import context
from .results.edit_closure_blind_intake_20261126.english_joint_route_rank import route_request
from .results.edit_closure_public_plan_20261126.replay import single_scenario


def public_proofs(prefix, fields, catalog):
    lines = {t: raw for t, _, raw in prefix}
    confirm = guarded.confirmation
    return {q: proof for q, proof in confirm.public_confirmations(prefix, fields, catalog).items()
            if not confirm.clause_names(lines[q[1]], catalog[q[0]])}


def contradicted(proof, role, observed):
    return proof.intervenes(observed) and not guarded.protect(observed, proof.name, role)


def snapshot(plan, paid, response):
    raw = materialize(plan.world, paid, response)
    return plans.Plan(plan.world.plan, raw, plan.render(raw))


def reconcile(event, before, alternative, proof, fields, lines, request):
    original = snapshot(before, event.field, event.response)
    role = event.field[0]
    if (event.field not in alternative.atoms or original.shown[role] != proof.name
            or alternative.shown[role] != proof.name):
        return before
    result = plans.apply(event, original, (proof.name, alternative), fields, lines, request, scope='read_or_route')
    if result is original or result.sources != original.sources:
        return before
    closed = plans.public.closed(event, tuple(zip(result.atoms, result.raw, strict=True)))
    if closed is None or closed.plan != result.atoms or opening(closed) not in (None, event.field):
        raise ValueError('Public response recovery requires a closed one-read result')
    aliases = tuple((i, raw, shown) for i, (raw, shown) in enumerate(zip(result.raw, result.shown, strict=True)) if raw != shown)
    revised = AliasedWorld(closed, aliases)
    if revised.render(materialize(closed, event.field, event.response)) != result.shown:
        raise ValueError('Closed response recovery changed the intended rendering')
    return revised


@dataclass
class Edits:
    parent: object
    public: object
    prefix: tuple
    section: str
    messages: tuple
    models: object
    proofs: dict
    lines: dict
    request: object
    hypotheses: dict = field(default_factory=dict)
    covariates: object = None

    def simulate(self, address, name):
        if self.covariates is None:
            self.covariates = context(self.public, self.prefix, self.section, self.models)
        decoder, spans, hints, typed, matrix, _ = self.covariates
        parser, old, _, _, _, _, correction, opened, verifier, _ = self.models.fitted
        join = engine.JOIN
        case = self.public.case
        q = case.fields.index(address)
        update = join.OpenUpdate(join.StateCorrection(self.public, address, parser, old, decoder, join.SUPPORT,
                                                       self.section == 'metadata'), correction, spans, hints)
        joined = single_scenario(self.public, update, name, matrix[q], typed, spans, self.section, opened, verifier)
        view = engine.RAW.bundle(joined, case.sources, self.prefix, {'fields': case.fields, 'controls': {'frozen': q}},
                                 self.models.route)
        (event, versions), = engine.route_worlds(view, (case.dialogue, case.turn), address, self.messages, self.models)
        if event.field != address or event.response != name or event.clean is not None:
            raise ValueError('Public response simulation unexpectedly used a factual read')
        candidate = self.parent.apply(event, name, versions['candidate'])
        return snapshot(candidate, address, name)

    def apply(self, event, response, plan):
        original = self.parent.apply(event, response, plan)
        paid = event.field
        proof = self.proofs.get(paid)
        if proof is None or not contradicted(proof, paid[0], response):
            return original
        if paid not in self.hypotheses:
            self.hypotheses[paid] = self.simulate(paid, proof.name)
        event = replace(event, response=response)
        return reconcile(event, original, self.hypotheses[paid], proof, self.public.case.fields, self.lines, self.request)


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
        index, edits = self.parent.prepare(frame, prefix, section, messages, seed, models)
        proofs = public_proofs(prefix, (q for q in frame.case.fields if q[0] in self.roles), self.catalog)
        if not proofs:
            return index, edits
        lines = {stamp: canonical(line) for stamp, _, line in prefix}
        request = route_request(prefix, messages, frame.case.turn)
        return index, Edits(edits, frame, prefix, section, messages, models, proofs, lines, request)
